# 灵犀机器人 — Agent 协作指南

> 任何 AI 编码助手（Claude Code / Cursor / 其他）接手本项目前必读。
> **当前任务状态和进度看 [docs/handoff.md](docs/handoff.md)**（易变信息都在那里，本文件只放稳定约定）。
>
> **2026-08-12 起项目已归档**：默认只读参考，不要再派新开发卡或主动改代码，
> 除非用户明确要求重启某条线。

## 项目一句话

自然语言 + 语音驱动的具身智能机器人（ManiSkill 3 仿真 Franka Panda）：桌面协作 +
工业流水线持续分拣，RGBD 感知，公司黑客松参赛项目（2026-07-20~27；决赛材料在
docs/finals/）。历史计划与完整开发日志已归档：docs/archive/2026-07-28/
（planning、roadmap-v2、development-log 等）。

## 分工（2026-07-25 重组）

当前拓扑：**IDE Terra 规划 / Cursor CLI Grok 执行**（Claude/Fable5、Codex 统筹均已退出）。

```
用户  ⇄  Cursor IDE（GPT-5.6 Terra medium：规划/拆卡/核验/对话）
              └─ nohup agent --model cursor-grok-4.5-* --resume <chatId>
                 （Cursor CLI：按任务卡改代码、跑测、回写交付段）
```

- **规划者（IDE Terra）**— 对用户、查日志定根因、写 `docs/tasks/<卡>-CURSOR.md`、
  维护 `docs/handoff.md`、派 CLI、核验产出。跨任务架构决策留在规划侧，执行者不自作主张。
- **执行者（CLI Grok）**— 严格按任务卡实现；跑验收命令；回写卡片「交付段」与 handoff 状态。
  **不得在用户验收前 commit**。

### 会话复用（重要）

**同一类型的任务必须复用同一个 Cursor CLI chatId，不要每次 create-chat。**
新开会话＝上下文归零，既浪费 token，也容易与前一轮不一致。

- 规划会话：用户开的 Cursor IDE 对话（Terra），按任务线尽量复用同一聊天。
- 执行会话：按任务类型分组，一类一个 CLI chatId；登记在 `docs/handoff.md` 顶部表。
- 2026-07-25 起旧 Fable5 时代 CLI 会话已整批归档到
  `~/.cursor/chats-archive/lingxi-robot-cli-*`，**勿再 `--resume` 旧 id**；新任务线重新
  `agent create-chat` 后回填手off。

### 派工模板（规划者照此派）

```bash
cd /data/yjunj/lingxi-robot
mkdir -p artifacts/logs/agent-runs
# 首卡：CHAT_ID=$(agent create-chat)
# 续卡：CHAT_ID=<handoff 表中该类 id>
pgrep -af 'cursor-agent|/.local/share/cursor-agent' || true   # 同 id 禁止并发
nohup agent --print --force --trust --sandbox disabled \
  --workspace /data/yjunj/lingxi-robot \
  --model cursor-grok-4.5-medium \
  --resume "$CHAT_ID" \
  "执行 docs/tasks/<卡>-CURSOR.md：严格按卡实现、跑验收、回写交付段与 docs/handoff.md。不要 commit。" \
  > "artifacts/logs/agent-runs/<卡>-$(date +%Y%m%d_%H%M%S).log" 2>&1 &
```

- **必须 nohup 落盘**，禁止把派卡输出接管道（会丢报告）。
- 吃力再升 `--model cursor-grok-4.5-high`。
- 备选（非默认）：同会话手切 picker 为 Grok 后直接 Build；或 IDE Task subagent 钉模型。

## 铁律（违反会炸）

1. **numpy<2**：mplib 0.1.1 与 numpy 2.x 二进制不兼容（Planner 段错误）。勿解除。
2. **torch/torchvision 必须 cu126 构建**：服务器驱动 535（CUDA 12.2），cu13x 需 580+。
   pyproject `[tool.uv.sources]` 已钉，勿改回 PyPI 源。
3. **只有用户验收通过才能 commit**——测试全绿≠可提交，先请用户实测。
   提交后：里程碑打 tag + `git push origin main --tags`（远端 github.com/poveryang/lingxi-robot）。
4. **线程模型**：机器人线程独占 env.step/渲染；主线程只碰控制接口与带锁快照。
   流水线场景监控线程常开（orchestrator continuous）。UI 重建场景期间 `_switching` 防线。
5. **LLM 只做语言→结构化翻译**；匹配/规划/触发全部确定性代码。
6. **架构判据**：指令只能分解到既有原语；要新增的只能是「原语」，不能是「模式」
   （专用流程字典 / 关键词旁路表 / 场景专用编排分支）。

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
- `skills/`：pick/place_in/place_on/place_next_to/inspect/verify（步间控制点可打断）
- `perception/`：rgbd（HSV+深度反投影）、world（PerceivedWorldModel，真值兜底）
- `voice/`：asr（faster-whisper 本地）、tts（edge-tts）
- `simulation/`：desk_scene、conveyor_scene、package_scene；`scene/`：catalog、registry、world_model
- `ui/app.py`：Gradio（常听语音 VAD+听说解耦、画面优先布局）

## 环境

服务器 [redacted-host]4×RTX 3090，驱动 535。仓库
/data/yjunj/lingxi-robot（/home/yjunj 是 /data/yjunj 的绑定挂载，同一份）。
DeepSeek key 在 .env（勿入库）。LLM=deepseek-v4-flash（实测 pro 无精度增益且慢 50%）。
