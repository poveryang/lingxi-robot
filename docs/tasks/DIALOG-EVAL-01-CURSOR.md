# DIALOG-EVAL-01｜对话评测框架 + 首轮报告（Cursor 执行卡）

> 归属会话：**「对话/世界状态」类 Cursor 会话**（`--resume` 复用 DIALOG-01/02 的会话）。
> 设计文档：[`docs/dialogue-eval-design.md`](../dialogue-eval-design.md)
> 用例（**单一真源，Fable5 已写好，不得擅改预期**）：[`tests/fixtures/dialogue_eval_cases.yaml`](../../tests/fixtures/dialogue_eval_cases.yaml)

## 角色与边界

**本卡只建评测设施 + 跑首轮报告，不改对话系统的任何行为。**
发现的问题写进报告与交付段，**修复留作后续卡**——先看清问题再动手。

不 commit、不改 `docs/handoff.md` 正文、不放宽 `numpy<2`、不碰 torch 源、不改模型/场景。
**不得为了让用例通过而改用例预期或改对话逻辑**；预期有疑问就记录到交付段交回 Fable5。

## 要建的东西

### 1. outcome 分类器（唯一、可文档化的映射）

把一轮对话结果确定性地映射到四类之一，**必须是单一函数并写清规则**：

- 产生了可执行 goals → `act`
- 处于等待澄清 / 反问用户 → `ask`
- 明确拒绝并给出理由（前置校验失败、超出能力、找不到对象）→ `refuse`
- 其余（仅回话）→ `chat`

四类互斥穷尽；若遇到无法归类的情况，**不要硬塞**，报告里标 `unclassified` 并记录原始结果交回 Fable5。

### 2. 断言器

按用例里的字段判定：
- `goals`：动作/对象/目标**逐项精确**匹配（顺序敏感）。
- `goals_unordered`：按集合匹配，不看顺序。
- `ask_about`：断言反问的维度。
- `reason`：断言拒绝理由 slug。
- `reason_record: true`：**只断言 outcome**，把**实际 reason slug 记进报告**供 Fable5 回填固化。
- `reply_contains`：断言回复文本含这些关键词（少量用例才有）。
- `held_after`：断言该轮结束后的手持对象（`null` 表示空手）。
- 未写的字段一律不断言。

### 3. 运行器（两种模式，同一套用例与断言代码）

- **live**：`LINGXI_LLM_MODE=live`，真实 LLM 跑全部对话并**落缓存**；**算通过率、出报告，不硬失败**。
- **cached**：`LINGXI_LLM_MODE=cached` 重放缓存；**硬断言**，用于确定性回归。

每个用例**独立起一份干净对话状态**（新 DialogueManager + 场景 reset），
用例之间**绝不能串场**——C14 专门验这个，串场会让它失去意义。

pytest 用仓库已有的 **`llm` 标记**，默认不跑。

### 4. 报告

输出到 `artifacts/logs/dialogue-eval/`：
- `report-<时间戳>.md`：总体通过率；**逐用例逐轮的 期望 vs 实际**；失败项高亮；
  **附全部实际回复原文**（自然度人工评用）；`reason_record` 的实际 slug 单独汇总一节。
- `report-<时间戳>.json`：同内容结构化版。

## 涉及文件

新增评测模块（如 `scripts/dialogue_eval.py` 或 `tests/dialogue_eval/`，位置你定但要合理）+
`tests/unit/` 或 `tests/integration/` 下的 pytest 入口（带 `llm` 标记）。
**不改** `src/lingxi/` 下任何业务代码。

## 验收标准

1. 14 个用例全部被加载并执行（报告里逐个可见，数量对得上）。
2. outcome 分类器是单一函数且规则文档化；无法归类的标 `unclassified` 而非硬塞。
3. live 模式跑通并产出 md + json 报告；报告含通过率、逐轮期望/实际、**全部回复原文**。
4. cached 重放模式可用（同一套断言代码）。
5. `uv run pytest -q` 全绿（新增的 `llm` 标记用例默认不跑，不得拖慢默认套件）。
6. **未修改 `src/lingxi/` 任何业务代码。**

## 交付段（Cursor 回写）

- 实现摘要 / 实际涉及文件：
  - 新增评测核心模块 `tests/dialogue_eval_runner.py`：
    - 单一 outcome 分类器 `classify_outcome()`（`act/ask/refuse/chat`，无法落类标 `unclassified`）。
    - 单一断言器 `_assert_turn()`，支持 `goals`（顺序敏感）、`goals_unordered`（集合匹配）、`ask_about`、`reason`、`reason_record`（仅记录不硬断言 reason）、`reply_contains`、`held_after`。
    - 同一运行器 `run_dialogue_eval(mode, strict)` 支持 live/cached 两模式，复用同一断言代码：
      - live：出报告，不硬失败；
      - cached：硬断言失败即抛错。
    - 用例隔离：每个 case 新建 `DialogueManager(scene=SCENES["desk"])` + 新建 `DeskCaseSandbox`，用例间不共享状态；同 case 内按每轮实际可执行 goals 更新沙箱状态（含手持）。
    - 报告落盘：`artifacts/logs/dialogue-eval/report-<ts>-<mode>.md/.json`，包含通过率、逐用例逐轮期望/实际、全部实际回复原文、`reason_record` slug 汇总。
  - 新增 llm 入口 `tests/llm/test_dialogue_eval.py`（带 `pytest.mark.llm`，默认测试不跑）。
  - 本卡未修改 `src/lingxi/` 业务代码。
- **首轮 live 报告路径 + 总体通过率**：
  - `artifacts/logs/dialogue-eval/report-20260724-220841-live.md`
  - `artifacts/logs/dialogue-eval/report-20260724-220841-live.json`
  - 已执行规模：`14` 个用例、`27` 轮（全部加载并执行）。
  - 用例通过率：`13/14 = 92.86%`
  - 轮次通过率：`26/27 = 96.30%`
- **失败/可疑用例清单**（逐条：用例 id、哪一轮、期望什么、实际什么）：
  - 失败：
    - `C07-CHANGE-MIND` T2  
      - 期望：`outcome=act`，`goals=[{action:place_in, object:banana_01, target:right_bin_01}]`  
      - 实际：`outcome=ask`，`goals=[]`，仍复读上一轮歧义追问（未切换到新指令）。
  - 可疑（结构通过但语义/话术值得复核）：
    - `C08-NOT-FOUND` T1（`reason_record`）  
      - 期望：仅记录 reason（不固化）  
      - 实际：`reason=unsupported`，回复走“能力边界”口径（“无法搬运大象”），不是“场景找不到”口径。
    - `C10-TEACH` T1（结构按 `chat` 通过）  
      - 期望：教属性（chat，无动作）  
      - 实际：回复“你说的是哪个物体？可以说颜色和形状。”，像澄清失败而非“记住属性”的确认话术。
- `reason_record` 实际 slug 汇总（供 Fable5 固化）：
  - `C08-NOT-FOUND#T1 -> unsupported`
  - `C09-FRAGILE-GUARD#T1 -> plan_guard`
- **自然度观察**（读回复原文后，哪些话术别扭/啰嗦/答非所问）：
  - 多处澄清句尾出现“`？。`”双标点（如 C03/C07/C14），口语观感生硬。
  - C07 第二轮“算了，把香蕉放进右边的盒子”被原问题复读，用户体感像“没听见改主意”。
  - C08 “大象”回复语气偏模板化，直接引导“拿苹果或香蕉”略跳跃；若目标是“找不到”语义可更贴近用户原意。
  - C13 能力介绍较长（两句并列），信息完整但略啰嗦，可考虑更短句式。
- 遗留/待 Fable5 决策：
  - 是否将 `C08` 的拒绝语义固化为 `unsupported`（能力边界）还是改成 `not_found`（场景缺失）后再回填 `reason` 预期。
  - `C10` 是否要把“教属性”从“chat-only”细分为可追踪子类（如 `chat_teach`），便于后续自然度与成功率分开看。
  - 当前 cached 严格回放可用且按预期硬失败（同一失败点 C07）；报告路径：`report-20260724-220806-cached.*`，是否将其纳入后续 CI 阶段门禁由 Fable5 决定。
