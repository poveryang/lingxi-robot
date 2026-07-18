# 灵犀机器人 — Agent 协作指南

> 任何 AI 编码助手（Claude Code / Cursor / 其他）接手本项目前必读。
> **当前任务状态和进度看 [docs/handoff.md](docs/handoff.md)**（易变信息都在那里，本文件只放稳定约定）。

## 项目一句话

自然语言 + 语音驱动的具身智能机器人（ManiSkill 3 仿真 Franka Panda）：桌面协作 +
工业流水线持续分拣，RGBD 感知，公司黑客松参赛项目（2026-07-20~27）。
背景/计划：docs/planning.md、docs/roadmap-v2.md；完整历史：docs/development-log.md。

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
uv run python scripts/run_ui.py --port 7860   # UI（用户经 ssh -L 7860 访问 localhost）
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
