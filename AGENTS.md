# 灵犀机器人 — Agent 协作指南

> 任何 AI 编码助手接手本项目前必读。
>
> **2026-08-12 起项目已归档**：默认只读参考，不要再派新开发卡或主动改代码，
> 除非用户明确要求重启某条线。

## 项目一句话

自然语言 + 语音驱动的具身智能机器人（ManiSkill 3 仿真 Franka Panda）：桌面协作 +
工业流水线持续分拣 + 成品包装质检，RGBD 感知。

## 铁律（违反会炸）

1. **numpy<2**：mplib 0.1.1 与 numpy 2.x 二进制不兼容（Planner 段错误）。勿解除。
2. **torch/torchvision 必须 cu126 构建**：cu13x 需更新驱动；`pyproject` `[tool.uv.sources]`
   已钉，勿改回 PyPI 源。
3. **只有用户验收通过才能 commit**——测试全绿≠可提交，先请用户实测。
4. **线程模型**：机器人线程独占 env.step/渲染；主线程只碰控制接口与带锁快照。
   流水线场景监控线程常开（orchestrator continuous）。UI 重建场景期间 `_switching` 防线。
5. **LLM 只做语言→结构化翻译**；匹配/规划/触发全部确定性代码。
6. **架构判据**：指令只能分解到既有原语；要新增的只能是「原语」，不能是「模式」
   （专用流程字典 / 关键词旁路表 / 场景专用编排分支）。

## 常用命令

```bash
uv run pytest -q
uv run pytest -q --override-ini addopts=
uv run python scripts/run_ui.py --port 7861
uv run python scripts/perception_report.py
```

## 架构地图（src/lingxi/）

- `agent/`：LLM 解析（parser 提示词+few-shot）、schemas（意图/任务/规则）、planner（确定性计划模板+合法性校验）
- `dialogue/`：manager（对话状态机+任务队列+澄清）、resolver（确定性对象匹配）
- `execution/`：orchestrator（机器人线程、常驻规则集、失败恢复）、session（可步进执行器）
- `skills/`：pick/place_in/place_on/place_next_to/inspect/verify（步间控制点可打断）
- `perception/`：rgbd（HSV+深度反投影）、world（PerceivedWorldModel，真值兜底）
- `voice/`：asr（faster-whisper）、tts（edge-tts）
- `simulation/`：desk_scene、conveyor_scene、package_scene；`scene/`：catalog、registry、world_model
- `ui/app.py`：Gradio（常听语音 VAD+听说解耦、画面优先布局）

## 配置

LLM key 放在 `.env`（勿入库）；示例见 `.env.example`。
