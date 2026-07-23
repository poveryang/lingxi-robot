# DIALOG-01｜对话世界状态：手持状态前置校验 + 代词"它"指代消解（Cursor 执行卡）

> 归属会话：**「对话/世界状态」类 Cursor 会话（首卡）**。建会话后把 session 标识回报 Fable5，登记到
> `docs/handoff.md` 的「Cursor 会话登记」表。之后同类卡（DIALOG-02 位置记忆等）复用本会话。
>
> 需求出处：需求池 REQ-02a（代词指代）+ REQ-02c（手持状态前置校验，已澄清为"执行时留意"而非"用户查询"）。

## 角色与边界

Cursor 执行本卡：写代码 + 单元测试 + 出证据，做完把结果回写「交付段」。**不 commit、不改
`docs/handoff.md` 正文**（只在交付段回报，Fable5 核验后统一收口）。跨任务架构决策交回 Fable5。

**必须守的铁律**：
1. **LLM 只翻译**：代词/手持的**消解与校验一律确定性代码**，不得让 LLM"猜"指代或手持。parser 至多**标记**
   一句话含代词/需要指代，真正解析由 resolver/manager 用显式状态确定性完成。
2. **线程模型**：机器人线程独占 `env`；对话/UI 只读带锁快照。手持状态的**权威来源是执行侧**（抓/放动作真实结果），
   对话侧读快照，不得自行臆断手里有什么。
3. 不放宽 `numpy<2`、不碰 torch 源、不改场景相机/布局/模型。

## 现状（简述，避免重复排查）

- `dialogue/manager.py`：有 10 轮滚动对话历史（`HISTORY_TURNS`，跨任务保留，专为指代）。
- `agent/parser.py`：提示词已教 LLM 用历史消解"也放进去/另一个/最后一个"。
- `dialogue/resolver.py`：确定性对象匹配；注释提到 grasped 过滤、"放进 Y 天然指手里这个"——**抓取状态内部已有，
  但未抽成显式"手持对象"状态**。
- 缺：① 显式的「手持对象 + 最近实体」交互状态；② 代词"它/这个/那个"→ 上一个被操作对象的**确定性**解析；
  ③ 执行前置校验（手里有物时不能空抓）。

## 目标

**A（REQ-02c，先做）执行侧手持状态 + 前置校验**：把当前手持对象抽成显式状态，作为动作前置条件。
**B（REQ-02a，后做，依赖 A）代词指代消解**：单数代词"它/这个/那个"确定性解析到"最近实体或手持物"。

## 第 0 步：先测现状（零改动，出基线）

先不改代码，用现有系统跑 B1/B2（下表）两条序列，记录当前"苹果→它"到底能不能解析对、由谁解析（LLM 蒙对
还是没有）。基线写入交付段——决定 B 要补多少。

## 期望的数据结构（expected output structures）

```python
# 显式交互/世界状态（建议挂在 dialogue 层，权威手持来源同步自执行侧真实抓放结果）
@dataclass
class InteractionState:
    held_object: str | None          # 当前手持对象 id；空手为 None（权威来自执行侧）
    recent_entities: list[str]       # 最近被"提及/操作"的对象 id，最近在前，定长（如 maxlen=5）

# 指代消解输出（确定性，可测）
@dataclass
class ReferenceResolution:
    pronoun: str                     # 命中的代词原文，如 "它"
    object_id: str | None            # 解析到的对象；解析不出为 None
    source: Literal["held", "recent_entity", "none"]
    # none → 需要澄清

# 执行前置校验结果
@dataclass
class PreconditionCheck:
    ok: bool
    reason: Literal["", "already_holding", "empty_hand"]  # already_holding: 手里有物却要再抓
    suggestion: str                  # 面向用户的确定性话术（如"手里还拿着苹果，要先放下吗？"）
```

> 解析优先级建议（确定性规则）：代词 → 若指向"正在操作/放置"语境优先 `held_object`；否则取 `recent_entities[0]`；
> 都没有 → `source="none"` 触发澄清。**范围先最小：只支持单数"它/这个/那个"指最近单个对象；复数"它们/那两个"
> 暂不支持，命中复数时给明确降级话术，不硬猜。**

## 测试用例（重点，必须覆盖）

### A. 手持状态前置校验（REQ-02c）
| # | 序列 | 期望 |
|---|------|------|
| A1 | 空手 →「把苹果拿起来」 | 正常 pick；执行后 `held_object=apple` |
| A2 | 手持苹果 →「把香蕉拿起来」 | **拒绝空抓**：`PreconditionCheck(ok=False, reason=already_holding)`，话术"手里还拿着苹果，要先放下吗？" |
| A3 | 手持苹果 →「把它放到左边盒子」 | "它"=苹果(held)；place 成功；执行后 `held_object=None` |
| A4 | 空手 →「把它放下」 | 无手持且无最近实体 → `reason=empty_hand` / `source=none`，澄清"现在手里没有东西" |
| A5 | 手持苹果 →「放下」 | place 当前手持物到合理位置；`held_object=None` |

### B. 代词指代消解（REQ-02a）
| # | 序列 | 期望解析 |
|---|------|------|
| B1 | 「把苹果拿起来」→「把它放到左边」 | 第二句 object_id=apple，`source=held`（此时苹果在手）|
| B2 | 「看一下香蕉」→「把它拿起来」 | 它=banana，`source=recent_entity` |
| B3 | 「把苹果拿起来」→（完成）→「把它放回去」 | 它=apple（放回属 DIALOG-02，本卡只需解析对 object_id） |
| B4 | 「把它拿起来」（无上文） | `source=none` → 澄清"你指哪个？" |
| B5 | 红色歧义澄清选中苹果后 →「把它放进盒子」 | 它=apple（澄清结果也进 recent_entities）|

> 每条用例都要有对应单元测试，断言解析出的 `object_id`/`source`/`reason` 与期望一致，并断言**消解是确定性**的
> （相同状态多次调用结果一致，不依赖 LLM 随机性——测试可 mock 掉 LLM，只喂已解析的意图 + 代词标记）。

## 实现要求

- **A**：`held_object` 的权威更新点在执行侧抓/放动作的真实结果（成功抓→置为该物，成功放→清空）；对话/规划侧
  读快照做前置校验。pick 技能/规划器在动作前调用 `PreconditionCheck`。
- **B**：parser 只**标记**"本句含代词/需指代"（结构化字段），resolver/manager 用 `InteractionState` 确定性回填
  `object_id`。`recent_entities` 在"提及/操作/澄清命中"时入栈。
- 复用现有 10 轮历史与 resolver，不另造平行机制；不破坏既有"也放进去/另一个"消解。

## 涉及文件（预估，按实际微调）

`dialogue/manager.py`、`dialogue/resolver.py`、`agent/parser.py`、`agent/schemas.py`（代词标记/字段）、
执行侧手持状态与前置校验（`execution/orchestrator.py` 或 `session.py`、`skills/core.py`）；
新增/扩展 `tests/unit/test_dialogue_*.py`（覆盖上面 A/B 全部用例 + 确定性断言）。

## 验收标准

1. 第 0 步基线已记录（现状 coref 行为）。
2. `InteractionState.held_object` 由执行侧真实抓放驱动；A1–A5 行为正确且有单测。
3. 单数代词确定性解析；B1–B5 解析结果正确且有单测；复数明确降级不硬猜。
4. 前置校验拦住"手里有物再空抓"，话术确定生成。
5. 守三条铁律；`uv run pytest -q` 全绿（新增用例并入）；未回退既有对话测试。
6. Fable5 核验后交用户 UI 实测（"苹果→它""手里有东西再抓"），验收通过再由 Fable5 收口 commit。

## 交付段（Cursor 回写）

- 第 0 步基线：
  - B1「把苹果拿起来」→「把它放到左边」：现状可解析为 apple 并产出 `place_in(apple_01,left_bin_01)`。
  - B2「看一下香蕉」→「把它拿起来」：现状第二句失败，退化为多候选澄清（果冻盒/香蕉/苹果/罐头）；说明当时缺少确定性代词消解，B1 更像依赖 LLM/历史命中。
- 实现摘要 / 实际涉及文件：
  - 在 `dialogue/manager.py` 增加 `InteractionState` / `ReferenceResolution` / `PreconditionCheck`，并把手持状态每轮从执行侧快照同步（`grasped` 权威）。
  - 新增确定性代词规则：单数代词「它/这个/那个」按 `held -> recent_entity -> none` 解析；复数代词（它们/这些/那些/这两个/那两个）明确降级澄清，不硬猜。
  - 新增前置校验：手里有物时拦截二次 `pick`（`already_holding`）；无手持执行「把它放下/放下」类时给 `empty_hand` 明确话术。
  - `recent_entities` 维护：目标解析成功后入栈；并对“看一下香蕉”等提及语句做确定性提及记忆，支持后续「把它拿起来」。
  - `agent/schemas.py` 增加 `contains_pronoun` / `contains_plural_pronoun` 字段；`agent/parser.py` 提示词约束 parser 仅做代词标记，不生成指代结论。
  - 新增测试文件：`tests/unit/test_dialogue_coref_holding.py`，完整覆盖 A1-A5、B1-B5，并对每条用例做重复运行一致性断言（确定性）。
  - 实际修改文件：`src/lingxi/dialogue/manager.py`、`src/lingxi/agent/schemas.py`、`src/lingxi/agent/parser.py`、`tests/unit/test_dialogue_coref_holding.py`。
- 测试结果（新增用例 + 回归）：
  - `uv run pytest -q tests/unit/test_dialogue_coref_holding.py` → 10 passed
  - `uv run pytest -q tests/unit/test_dialogue_queue.py` → 8 passed
  - `uv run pytest -q tests/unit/test_dialogue_target_guard.py` → 10 passed
  - `uv run pytest -q` → **346 passed, 56 deselected**（全绿）
- 遗留/待 Fable5 决策：
  - B3 的「放回去」目前本卡只保证 object_id 指代正确；“回到哪里”的语义策略仍应在 DIALOG-02（位置记忆）统一定义。
  - 当前实现对 parser 代词标记采用“有则用、无则文本兜底”；是否在后续卡里把代词标记升级为强约束验收项，可由 Fable5 决策。
