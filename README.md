# 灵犀机器人 (Lingxi Desktop Robot)

> 队名：Submarine ｜ 单人参赛 ｜ 2026 公司黑客松
>
> **一个听得懂、问得清、做得到的机器人搭档。**

灵犀机器人是一套自然语言驱动的具身智能系统。它观察桌面环境、理解用户意图，
在存在歧义时主动询问，并控制仿真 Franka Panda 机械臂完成抓取、放置和分类。
执行过程中用户可以随时打断、修改或取消任务，系统通过显式状态机安全地
暂停、调整计划、重新规划并验证结果。

完整规划见 [docs/planning.md](docs/planning.md)；当前交接与文档索引见
[docs/handoff.md](docs/handoff.md)、[docs/README.md](docs/README.md)。

## 技术栈

| 模块 | 选型 |
|---|---|
| 仿真平台 | ManiSkill 3 (SAPIEN 3) |
| 机器人 | Franka Panda |
| 运动规划 | mplib / ManiSkill motion planning 示例 |
| 任务理解 | 商用 LLM API（结构化输出，Pydantic Schema） |
| 感知 | 仿真真值场景图起步，可选 VLM |
| 前端 | Gradio |
| 部署 | Headless Linux GPU 服务器（Vulkan 渲染） |

## 快速开始

```bash
# 依赖 uv (https://docs.astral.sh/uv/)
uv sync

# 环境自检：CUDA / Vulkan / SAPIEN 渲染 / ManiSkill
uv run python scripts/check_environment.py

# headless 跑通官方 PickCube 并保存视频到 artifacts/videos/
uv run python scripts/run_pick_cube.py
```

LLM 相关配置复制 `.env.example` 为 `.env` 后填写。

## 仓库结构

```text
configs/                      # 应用与场景配置
src/lingxi/                   # 主包：dialogue / agent / scene / skills / simulation / execution / ui
tests/                        # unit / integration / scenarios
scripts/                      # 环境检查、示例运行、演示入口
artifacts/
  models/                     # 场景闭集 / 增量权重（desk_v4、conveyor_hw_v2、desk_v4_rubiks…）
  runtime-assets/             # 根级预训练权重（YOLOE / MobileCLIP / yolo11s-seg…）
  incremental/ dataset/ logs/ videos/ submission/
docs/                         # 见 docs/README.md 索引；历史归档 docs/archive/
```

## 开发阶段

- [x] 阶段 A：环境和动作基线（headless 运行 + PickCube + 视频保存）
- [x] 阶段 B：确定性技能闭环（pick / place_in / verify，不接 LLM）
- [x] 阶段 C：自然语言与主动询问（DeepSeek，歧义检测、澄清）
- [x] 阶段 D：规划、反馈、失败恢复、中断处理、复合任务队列
- [x] 阶段 E：Gradio 界面 + 技能五件套收 P0（**P0 十六项全部完成**）
- [ ] 阶段 F：多场景框架 + 工业流水线（常驻指令模式）
- [ ] 阶段 G：RGBD 感知（颜色分割 + 深度反投影，真值兜底）
- [ ] 阶段 H：语音交互（fun-asr-realtime + cosyvoice-v3-flash）

后续计划详见 [docs/roadmap-v2.md](docs/roadmap-v2.md)。

主要入口：`scripts/run_ui.py`（Web 演示）｜ `scripts/run_demo.py`（终端全链路）｜
`scripts/run_dialogue_demo.py`（纯语言层）｜ 测试：`uv run pytest`（单元）、
`-m llm`（语言场景）、`-m slow`（仿真执行）
