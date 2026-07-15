# 灵犀桌面机器人 (Lingxi Desktop Robot)

> 队名：Submarine ｜ 单人参赛 ｜ 2026 公司黑客松
>
> **一个听得懂、问得清、做得到的机器人搭档。**

灵犀桌面机器人是一套自然语言驱动的具身智能系统。它观察桌面环境、理解用户意图，
在存在歧义时主动询问，并控制仿真 Franka Panda 机械臂完成抓取、放置和分类。
执行过程中用户可以随时打断、修改或取消任务，系统通过显式状态机安全地
暂停、调整计划、重新规划并验证结果。

完整规划见 [docs/planning.md](docs/planning.md)。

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
configs/            # 应用与场景配置
src/lingxi/         # 主包：dialogue / agent / scene / skills / simulation / execution / ui
tests/              # unit / integration / scenarios
scripts/            # 环境检查、示例运行、演示入口
artifacts/          # 视频、图像、结构化日志（不入库）
docs/               # 规划书、架构、交互设计、开发日志
```

## 开发阶段

- [x] 阶段 A：环境和动作基线（headless 运行 + PickCube + 视频保存）
- [ ] 阶段 B：确定性技能闭环（pick / place_in / verify，不接 LLM）
- [ ] 阶段 C：自然语言与主动询问（歧义检测、澄清）
- [ ] 阶段 D：规划、反馈和失败恢复
- [ ] 阶段 E：Gradio 界面和演示增强
