# INTERRUPT-01｜自然打断：TTS 立即停播 + 机器人安全取消（Cursor 执行卡）

## 目标

让用户在机器人执行或播报时，通过文本“停/停止/等一下/取消”或检测到新语音开始，快速获得可见响应：

1. 浏览器当前 TTS 播放立即停止；
2. 当前机器人计划在既有安全 checkpoint 取消，env 仍只由机器人线程操作；
3. UI 明确显示“已暂停，等待你的下一句”；
4. 新指令可立即进入解析，不被旧 TTS/旧任务阻塞。

这是“接近自然语音交互”的第一阶段；**不做 streaming ASR、WebRTC、React/Tauri 或任意前端大重构。**

## 必读与硬约束

阅读 `AGENTS.md`、`docs/handoff.md`、`voice/`、`dialogue/manager.py`、`execution/orchestrator.py`、
`execution/session.py`、`ui/app.py`。机器人线程独占 env.step/render，UI 不得直接取消/触碰 env。
端口只用 7861；不改 cu126/numpy/依赖；不提交。

## 必须实现

### A. 统一取消意图与入口

- 文本“停/停止/等一下/取消/先别动”等已有或新增同义表达必须映射到确定性 control=cancel；
  在已有澄清/执行/播报状态均生效，优先级高于普通任务。
- 新一段有效语音开始（现有 VAD 已确认语音而非任意噪声）时，触发同一 cancel 请求；无法可靠接入
  VAD 的部分明确记录为后续项，不伪造已支持。
- 取消请求只发给已有 orchestrator 控制接口/队列；不得从 UI 调 env。

### B. 播报停止与前端状态

- 取消时清除当前待播音频、使浏览器已开始播放的 `reply_audio` 立即 pause/reset；不得靠等待下一轮
  Gradio Timer 才停。
- 采用最小 JS/Gradio 事件桥接，不能再引入覆盖文字输入或造成预览高度抖动。
- 回应文案简短：“已暂停，等你下一句。”；不要在取消后继续播旧任务句。

### C. 可观测性与测量

为一次取消记录单调时间戳：`cancel_received`、`tts_stop_dispatched`、`plan_cancel_requested`、
`plan_cancelled`（若有执行计划）、`ui_ack_published`。日志不含 prompt/key。

新增可重复的测量脚本/测试（不需要真实麦克风）：

- fake TTS + fake orchestrator：验证顺序、幂等、旧音频不复活；
- 真实 UI 最小浏览器验证（可用文本 cancel）：播放状态被清空/暂停、文字输入仍可用；
- 执行中的安全取消：复用仿真公开控制入口或 fake runner，验证 cancel 在 checkpoint 生效；
- 输出可测的 `cancel_received → ui_ack`、`cancel_received → plan_cancelled` 延迟；无法测的浏览器
  音频硬件项标 unknown，不能编数字。

## 验收与交付

- 跑新增测试与直接受影响快速回归；`git diff --check`。
- 在 7861 真实 UI 做一次：发一个可见执行指令，随后文本输入“停”，确认音频/动作停止且可立刻发送新句。
- 写 `artifacts/logs/interrupt-01/summary.json`：状态、改动、测试、实际测量、unknown、用户验收步骤。
- 最终回复给 Codex：不要提交；报告未覆盖的 streaming ASR/语音 barge-in 部分。
