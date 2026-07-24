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
- **首轮 live 报告路径 + 总体通过率**：
- **失败/可疑用例清单**（逐条：用例 id、哪一轮、期望什么、实际什么）：
- `reason_record` 实际 slug 汇总（供 Fable5 固化）：
- **自然度观察**（读回复原文后，哪些话术别扭/啰嗦/答非所问）：
- 遗留/待 Fable5 决策：
