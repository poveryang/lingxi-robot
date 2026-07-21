# 灵犀机器人 — Agent 协作指南

> 任何 AI 编码助手（Claude Code / Cursor / 其他）接手本项目前必读。
> **当前任务状态和进度看 [docs/handoff.md](docs/handoff.md)**（易变信息都在那里，本文件只放稳定约定）。

## 项目一句话

自然语言 + 语音驱动的具身智能机器人（ManiSkill 3 仿真 Franka Panda）：桌面协作 +
工业流水线持续分拣，RGBD 感知，公司黑客松参赛项目（2026-07-20~27）。
背景/计划：docs/planning.md、docs/roadmap-v2.md；完整历史：docs/development-log.md。

## 分工（2026-07-21 重组，此前历史见 git）

冲刺周的最终拓扑：**Fable5 规划 / Codex 执行 / Cursor 退出**。

- **Fable5（Claude，reasoning high，大上下文）— 统揽全局与规划。** 出方案、拆任务卡、
  做架构判断、核验 Codex 产出、直接与用户对话。维护 docs/handoff.md。这是"最强大脑"位。
- **Codex（gpt-5.6-sol，reasoning medium）— 具体执行。** 接收 Fable5 拆好的任务卡，
  写代码、跑测试、出证据，做完回写状态。跨任务的架构决策交回 Fable5，不自作主张。
  （模型/档位调研见 docs/planner-onboarding.md；medium 是性价比甜点，Sol/high 曾一天烧
  259 万 token 触顶。）
- **Cursor — 已退役。** 之前的四个 cursor chatId 作废，不再派发。IDE 里用 Cursor 看代码
  无妨，但自动化执行一律走 Codex。

模型默认值已写进 `~/.codex/config.toml`（Sol/medium），无需命令行带 `-m`。

### 会话复用（重要）

**同一类型的任务必须在同一执行会话里做完，不要每次新开。** 新开会话＝上下文归零，
既浪费 token 重述背景，也容易做出与前一轮不一致的决定。

- **Fable5 规划会话**：就是用户开的 Claude 对话本身，天然连续，无需 resume 机制。
- **Codex 执行会话**（按任务类型分组，一类一个）：Fable5 用
  `codex exec resume <session-id> -c sandbox_mode="danger-full-access" "<任务卡>"` 派发。
  首次派某类任务时先跑一次 `codex exec` 建会话、记下 session id，之后同类卡一律 resume 同一个。
  裸 `codex exec` 每次新开、`--last` 会被别处抢走，都别用来续接。
  **必须在仓库目录下执行**，否则报 `Not inside a trusted directory`。
- Fable5 把各执行会话的 session id 记在 docs/handoff.md 顶部，派卡时标明归属哪个会话。

## 铁律（违反会炸）

1. **numpy<2**：mplib 0.1.1 与 numpy 2.x 二进制不兼容（Planner 段错误）。勿解除。
2. **torch/torchvision 必须 cu126 构建**：服务器驱动 535（CUDA 12.2），cu13x 需 580+。
   pyproject `[tool.uv.sources]` 已钉，勿改回 PyPI 源。
3. **只有用户验收通过才能 commit**——测试全绿≠可提交，先请用户实测。
   提交后：里程碑打 tag + `git push origin main --tags`（远端 github.com/poveryang/lingxi-robot）。
4. **线程模型**：机器人线程独占 env.step/渲染；主线程只碰控制接口与带锁快照。
   流水线场景监控线程常开（orchestrator continuous）。UI 重建场景期间 `_switching` 防线。
5. **LLM 只做语言→结构化翻译**；匹配/规划/触发全部确定性代码。

## 常用命令

```bash
# uv 在 ~/.local/bin（登录 shell PATH 已修复；非登录注意）
uv run pytest -q                       # 快速单元测试
uv run pytest -q --override-ini addopts=   # 全量（含 slow 仿真 + llm 实测）
uv run python scripts/run_ui.py --port 7861   # UI（用户经 ssh -L 7861 访问 localhost）
uv run python scripts/perception_report.py    # 感知/真值误差报告
```

## 架构地图（src/lingxi/）

- `agent/`：LLM 解析（parser 提示词+few-shot）、schemas（意图/任务/规则）、planner（确定性计划模板+合法性校验）
- `dialogue/`：manager（对话状态机+任务队列+澄清）、resolver（确定性对象匹配）
- `execution/`：orchestrator（机器人线程、常驻规则集、失败恢复）、session（可步进执行器）
- `skills/`：pick/place_in/place_on/place_next_to/verify（步间控制点可打断）
- `perception/`：rgbd（HSV+深度反投影）、world（PerceivedWorldModel，真值兜底）
- `voice/`：asr（faster-whisper 本地）、tts（edge-tts）
- `simulation/`：desk_scene、conveyor_scene；`scene/`：catalog（对象目录）、registry（场景注册）、world_model（真值场景图）
- `ui/app.py`：Gradio（常听语音 VAD+听说解耦、画面优先布局）

## 环境

服务器 [redacted-host]4×RTX 3090，驱动 535。仓库
/data/yjunj/lingxi-robot（/home/yjunj 是 /data/yjunj 的绑定挂载，同一份）。
DeepSeek key 在 .env（勿入库）。LLM=deepseek-v4-flash（实测 pro 无精度增益且慢 50%）。
