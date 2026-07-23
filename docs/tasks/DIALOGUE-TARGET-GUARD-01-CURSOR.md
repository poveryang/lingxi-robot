# DIALOGUE-TARGET-GUARD-01｜未指定容器时的确定性澄清（Cursor 执行卡）

## 已知问题

本地 Qwen2.5 实测中，用户说“把罐头放到盒子里”时输出含重复 `position_hint` 键（left/right），Python
JSON 解析后悄然保留了 right，机器人未澄清就放进右盒。**模型不能决定这类动作歧义。**

## 目标

当用户未明确指定左右/实例容器，而场景里存在多个可用盒子时，系统必须在规划前确定性澄清；绝不因
LLM 的重复 JSON 键、默认值或任意位置提示自行选盒。明确“左边/右边/灰色/黄色/对象 ID”的指令
保持原行为。

## 边界

- 只改语言 JSON 解码/normalization、dialogue target resolution 及直接测试；不改模型、场景、UI 布局、
  运动规划、训练或本地 LLM worker。
- LLM 继续仅负责语言→结构化翻译；不能靠新增 prompt 猜测来修复。
- 必须兼容 DeepSeek/local/cache 三种后端；不改变远端回退次数。
- 不 commit/push；不碰项目依赖、端口、GPU。

## 必须实现/验证

1. 找到 JSON 解码点，保留/检测对象内重复键（至少 `target_query.position_hint`）而不是静默 last-wins。
   对重复或冲突位置提示，将 target 语义降为未指定，交 resolver 澄清；不要把正常未知字段当错误。
2. 对“容器/盒子”这类无唯一 target 的语言，哪怕 LLM 错带了一个未经用户表达支持的位置 hint，也要
   使用可解释的确定性规则要求澄清。规则应基于规范化 query/场景候选，不能做脆弱中文字符串硬编码。
3. 明确目标仍按原逻辑直接执行；只有多目标时问一句自然中文问题，候选应显示左右/颜色。
4. 记录一条结构化日志：原始 target 语义（脱敏）、duplicate/conflict 标记、候选数、澄清决定；不记录
   prompt 或 key。
5. 单元测试至少覆盖：
   - duplicate left/right → 澄清，无动作计划；
   - 无 target hint + 两个盒 → 澄清；
   - left/right/颜色明确 → 正确 resolve；
   - 只有一个候选容器 → 可直接 resolve；
   - remote/local/cache 返回同一语义时结果一致。
6. 用既有本地 UI/LLM 日志的原始 JSON 作为一个回归 fixture（不含任何 secret），运行相关快测和
   `git diff --check`。

## 交付

写 `artifacts/logs/dialogue-target-guard-01/summary.json`：状态、根因、改动、测试、关键前后行为。
最终回复给 Codex：涉及文件、原始测试结果、是否可在 7861 用两句指令验收。不得提交。
