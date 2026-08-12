# 灵犀万象 (Lingxi Robot)

> 队名：Submarine ｜ 单人参赛 ｜ 2026 公司黑客松（已提交，tag `submission-rc1`）
>
> **状态：2026-08-12 起仓库已归档，仅作只读参考。**
>
> **心有灵犀，一语万象——一个听得懂、问得清、做得到、还能当场学会的机器人搭档。**

灵犀是一套自然语言 + 语音驱动的具身智能系统：ManiSkill 3 物理仿真中的 Franka Panda
单臂，覆盖**桌面协作 / 工业流水线分拣 / 成品包装质检**三个场景。它用自训检测模型感知
环境、理解用户意图，歧义时主动追问、危险指令给理由拒绝；执行中可随时语音打断；
一句话建立常驻规则持续作业、一句话换型；没见过的物体经确认后由机械臂自主采集、
增量训练、当场学会。

**两条核心设计原则**：

1. **LLM 只做翻译**——语言到结构化意图/任务/规则的翻译；选哪个物体、怎么规划、
   何时动手、是否拒绝，全部由确定性代码决定，可解释、可测试。
2. **只增原语、不加模式**——新能力只能以技能原语加入，任意指令都走同一条
   「理解 → 匹配 → 规划 → 执行」通路。

项目导览与答辩要点见 [docs/showcase.md](docs/showcase.md)；技术手册见
[docs/tech-handbook.md](docs/tech-handbook.md)；当前交接与文档索引见
[docs/handoff.md](docs/handoff.md)、[docs/README.md](docs/README.md)；
提交材料见 [docs/submission/](docs/submission/)。

## 技术栈

| 模块 | 选型 |
|---|---|
| 仿真平台 | ManiSkill 3（SAPIEN 3 / PhysX），headless Vulkan 渲染 |
| 机器人 | Franka Panda + 前置/腕部 RGB-D 相机 |
| 闭集感知 | 自训 YOLO11 实例分割（桌面 mAP50 0.994 / 流水线 0.987）+ 深度反投影 + 跟踪绑定 |
| 开放词汇 | YOLOE（未知物首次定位，经用户确认后绑定） |
| 在线学习 | 腕相机环拍 + 抓取翻面自主采集 → 几何重建自动反标 → 旧类回放增量微调 → 热载入（实测全程约 3 分 41 秒） |
| 意图理解 | 本地 Qwen2.5-7B 优先 / DeepSeek API 单次回退；Pydantic Schema 强校验 |
| 语音 | faster-whisper 本地 ASR（常听 VAD，支持执行中打断）+ edge-tts；备选浏览器 ASR（`?browser_asr=1`） |
| 运动规划 | mplib 实时求解（非录制轨迹），可打断技能状态机 |
| 前端 | Gradio（线程安全帧发布，25fps 服务端录像） |

## 快速开始

```bash
# 依赖 uv (https://docs.astral.sh/uv/)
uv sync

# 环境自检：CUDA / Vulkan / SAPIEN 渲染 / ManiSkill
uv run python scripts/check_environment.py

# Web 演示（经 ssh -L 7861:localhost:7861 访问 http://localhost:7861）
uv run python scripts/run_ui.py --port 7861
```

LLM 相关配置复制 `.env.example` 为 `.env` 后填写（勿将 `.env` 入库）。

**注意**：`numpy<2`（mplib 二进制兼容）与 torch cu126 源均已在 `pyproject.toml`
钉死，请勿改动。

## 仓库结构

```text
configs/                      # 应用与场景配置
src/lingxi/
  agent/                      # LLM 解析（提示词 + few-shot）、schemas、确定性 planner
  dialogue/                   # 对话状态机、任务队列、澄清；resolver 三态对象匹配
  execution/                  # orchestrator（机器人线程、常驻规则、失败恢复）、session
  skills/                     # pick / place_in / place_on / place_next_to / inspect / verify
  perception/                 # rgbd、world 世界模型、ovd、enrollment、增量训练
  voice/                      # asr（faster-whisper）、tts（edge-tts）
  simulation/  scene/         # 三场景装配；catalog / registry / world_model / pose_journal
  ui/app.py                   # Gradio 演示界面（右栏按场景自适应）
tests/                        # unit / integration / scenarios / llm（含 dialogue_eval 缓存回归）
scripts/                      # 环境检查、UI、演示、感知报告、demo 预检
artifacts/                    # models / runtime-assets / dataset / logs / videos / submission（均不入库）
docs/                         # 见 docs/README.md 索引；历史归档 docs/archive/
```

## 状态（2026-08-12 归档）

黑客松提交已完成：演示视频（≤7 分钟）+ 项目说明 PDF（`docs/submission/` 渲染）。
开发阶段 A–H 及后续质检场景、开放词汇 + 在线增量学习、本地 LLM、浏览器 ASR 均已收口。
决赛 PPT 文稿见 [docs/finals/](docs/finals/)；概念演示见 `scripts/run_concept_demo.py`。

**本仓库已归档，不再主动开发。** 未做需求仍记在
[docs/requirements-pool.md](docs/requirements-pool.md)，仅供日后重启参考。

## 常用命令

```bash
uv run pytest -q                            # 快速单元测试
uv run pytest -q --override-ini addopts=    # 全量（含 slow 仿真 + llm 实测）
uv run python scripts/demo_preflight.py     # 演示预检
uv run python scripts/perception_report.py  # 感知/真值误差报告
```

主要入口：`scripts/run_ui.py`（Web 演示）｜ `scripts/run_demo.py`（终端全链路）｜
`scripts/run_dialogue_demo.py`（纯语言层）
