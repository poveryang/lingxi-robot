# DIALOG-EVAL-03｜用户四项决策落地（Cursor 执行卡）

> 归属会话：「对话/世界状态」类会话（`--resume` 复用）。
> 用户 2026-07-25 对评测报告的四项决策。**用例与框架已由 Fable5 更新，不得修改。**

## 边界

允许改 `src/lingxi/`。**严禁为通过断言而加按类别/按字符串的特例**——上一轮已因此被打回一次。
若认为某断言不合理，写进交付段交回 Fable5，不要自行迁就。
不 commit、不改 `docs/handoff.md` 正文、不放宽 `numpy<2`、不碰 torch 源、不改模型/场景/相机。

## 四项决策

### 1）`plate_01` 对话称呼改为「盘子」

`src/lingxi/scene/catalog.py` 的 `CN_NAMES["plate_01"]` 现为 `"易碎盘"` → 改为 **`"盘子"`**。

> 注：`UI_BASE_CN["plate_01"]` 与检测类名映射**本来就是「盘子」**，只有对话层不一致；本次改动是**消除不一致**。
> 「易碎」是属性，不该编进名字。

同步检查并更新受影响处（保持全仓一致、测试全绿）：
- `src/lingxi/voice/asr.py` 的 `HOTWORDS` 里的「易碎盘」
- `src/lingxi/scene/registry.py` 的桌面场景描述
- `tests/scenarios/test_stage_c.py` 中相关断言/话术（**注意**：其中
  `dm.handle("把罐头放到易碎盘上", ...)` 是**用户输入文本**，改名后仍必须能解析到 `plate_01`——
  用户口语里说「易碎盘」「盘子」都要认，别把识别面改窄了）

### 2）「搬不动大象」与「场景里没有大象」一并说明

当前回复只走能力边界口径。用户要求**两者都说**：既说明场景里没有这个东西，也说明能力限制。
用例已加断言 `reply_contains: ["大象", "没有"]`。

### 3）`teach` 从 `chat` 中细分为独立 outcome

框架已从四类扩为五类：`act / ask / refuse / teach / chat`
（判据：`act` 改物理状态、`teach` 改知识状态、其余三类都不改）。

- 更新 `tests/dialogue_eval_runner.py` 的 `classify_outcome()`：识别"记住了属性"这类结果为 `teach`。
- 判据必须**确定性且可文档化**（建议依据"本轮是否发生属性写入"，而不是靠回复文本猜）。
- C10 用例的期望已改为 `outcome: teach`。

### 4）cached 重放纳入默认回归

把 cached 重放挂进**默认 pytest 套件**（不带 `llm` 标记），使任何人改对话相关代码后
`uv run pytest -q` 都会自动过一遍这 14 个对话。

要求：
- **缓存缺失/失效时必须给出清晰结果**——要么明确 skip 并提示"需先跑一次 live 刷新缓存"，
  要么明确失败并说明原因；**不得静默通过**（静默通过等于门禁失效）。
- 不得显著拖慢默认套件（重放不调网络/GPU）。
- 在 `docs/dialogue-eval-design.md` 里补一句：改提示词/换模型后需重跑 live 刷新缓存。

## 完成后必须做

1. 重跑 **live** 评测（刷新缓存 + 出新报告到 `artifacts/logs/dialogue-eval/`）。
2. `uv run pytest -q` 全绿（此时应已包含 cached 重放）。

## 交付段（Cursor 回写）

- 四项各自的改法与实际修改文件：
- `classify_outcome()` 判定 `teach` 的确定性依据：
- cached 缓存缺失时的行为（skip 还是 fail，提示语是什么）：
- **新报告路径 + 通过率**；C08 与 C10 的实际回复原文：
- `uv run pytest -q` 结果（含用例总数变化）：
- 遗留/待 Fable5 决策：
