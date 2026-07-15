# 开发日志

## 2026-07-15 — 阶段 A：环境搭建

**服务器环境确认：**

- GPU：4 × NVIDIA GeForce RTX 3090 (24GB)，驱动 580.159.03，CUDA 13.0
- CPU：64 核；内存 125GB；/home 可用约 52GB
- OS：Linux 6.8.0-124-generic（headless，无显示器）
- Vulkan：NVIDIA ICD 就位（`/usr/share/vulkan/icd.d/nvidia_icd.json`，API 1.4.312），
  `libvulkan.so.1` 与 `libEGL_nvidia.so.0` 均存在 → 满足 SAPIEN headless 渲染条件
- Python：系统 3.10.12；项目使用 uv 管理的 Python 3.11 虚拟环境

**完成事项：**

1. 创建仓库 `lingxi-robot`（按规划书第 9 节结构；仓库名统一为 lingxi-robot，包名 lingxi）
2. 安装 uv 0.11.28，`uv venv --python 3.11`
3. `pyproject.toml` 声明依赖：mani-skill(3.x beta)、torch、pydantic、gradio、anthropic、imageio[ffmpeg] 等；
   注意：**mani-skill 强制依赖 mplib==0.1.1**，不能自行声明更高版本的 mplib
4. 编写 `scripts/check_environment.py`（6 项自检：Python/驱动/CUDA/Vulkan/SAPIEN 渲染/ManiSkill 环境创建）
5. 编写 `scripts/run_pick_cube.py`（官方 Panda 运动规划方案跑 PickCube-v1，RecordEpisode 保存视频）

**阶段 A 退出条件验证（全部达成 ✅）：**

- 环境自检 6/6 通过（Python 3.11.15 / 驱动 580 / torch 2.13.0+cu130 4 GPUs / Vulkan ICD /
  SAPIEN 3.0.3 离屏渲染 / mani_skill 3.0.1 环境创建）
- PickCube-v1 官方运动规划方案 headless 连续 3/3 成功（seed 42/43/44）
- 视频保存到 `artifacts/videos/`（RecordEpisode，512×512@30fps），抽帧人工确认画面正常

**踩坑记录：**

- 系统无 ffmpeg 二进制 → 使用 `imageio[ffmpeg]`（自带 ffmpeg 轮子）保存视频
- mplib 版本冲突：mani-skill pin 死 mplib==0.1.1，pyproject 中移除显式 mplib 依赖
- **mplib 0.1.1 与 numpy 2.x 二进制不兼容**：`mplib.Planner.__init__` 直接段错误 (exit 139)，
  已在 pyproject 中锁定 `numpy<2`（实际解析为 1.26.4）后正常

**待办（明天 07-16 正式开发日）：**

- 阶段 B：自定义 DeskCollaboration 场景（红方块/红圆柱/蓝方块/双容器/RGB-D 相机）
- 包装 pick / place_in / verify 技能与技能状态机

## 2026-07-15（续）— 阶段 B 开工前全盘审查

按"每阶段开工前重新审视计划"的原则，审查结论及计划修正：

1. **中断的并发模型必须在阶段 B 定型（最重要的修正）**。P0 #14-16 的"执行中打断"
   要求执行器不能是阻塞式函数调用：技能状态机按小步推进（每个运动段/若干 env.step
   为一步），步间检查控制标志（pause/cancel/patch）。若阶段 B 写成阻塞调用，
   阶段 D 将被迫重写执行器。→ 技能基类直接设计成可步进 + 步间控制点。
2. **持久会话与 episodic env 的矛盾**：ManiSkill 任务默认有 time limit 且按 episode
   reset；灵犀的对话是长会话、任务间不允许 reset。→ 自定义 env 关闭超时截断，
   reset 仅用于"一键重置演示"。
3. **视频录制自建**：RecordEpisode 在 reset/close 时落盘，不适合长会话交互。
   → 执行器每步抓相机帧进环形缓冲，任务结束时用 imageio 写 mp4。
4. **verify 时机**：place 后物体可能仍在下落/弹跳，需先跑若干 settle 步再做几何判定。
5. **P0 #9 与阶段 B 范围的差口**：P0 要求 5 技能，阶段 B 计划只有 3 个。place_on /
   place_next_to 与 place_in 共享框架，在 place_in 稳定后补上（B 末或 D 初），不改架构。
6. **仿真后端固定 physx_cpu**：mplib 运动规划按单场景 CPU 仿真工作，显式固定后端，
   避免 auto 在其他机器上选到 GPU 后端导致行为不一致。
7. **LLM API 连通性提前验证**：原计划阶段 C 才碰 API；若这台服务器出网受限，
   18 号才发现就晚了。→ 提前为独立冒烟测试（5 分钟），排进明天第一批。

时间预算复核：B(07-16~17) C(18~19) D(20~22) E(23~25)，26 缓冲，27 演示彩排——可行，
其中阶段 B 的 place_in 容器碰撞是最大技术风险，对策为调场景（浅容器、拉开间距）而非调算法。

## 2026-07-15（续）— 阶段 B 完成（提前于计划）

**交付物：**

- `src/lingxi/simulation/desk_scene.py`：DeskCollaboration-v1 自定义环境
  （3 可抓物 + 双容器 + 640×480 前置 RGB-D 相机；physx_cpu；确定性布局，spawn_noise 可选）。
  命名约定经截图验证：**画面左 = -y**，left_bin（灰）在左、right_bin（黄）在右
- `src/lingxi/scene/world_model.py`：真值场景图；几何判定为纯函数，可脱离仿真单测
- `src/lingxi/skills/base.py`：SkillResult + 枚举化错误码 + ControlHandle
  （步间控制点，pause/cancel 语义已具备并有单测，阶段 D 直接挂接）
- `src/lingxi/execution/session.py`：RobotSession 可步进执行器——规划一律 dry_run
  取轨迹逐步执行，每步之间是控制点；自建帧缓冲替代 RecordEpisode
- `src/lingxi/skills/core.py`：pick（含 GRASP_MISSED 内部重试一次）/ place_in
  （含 settle 后真值后验）/ verify；SKILL_REGISTRY 供阶段 C 生成 LLM Schema

**验收结果（scripts/run_scripted_demo.py）：**

- 固定种子 42 连跑 10/10 通过；变种子 5/5；红圆柱→右容器 3/3；蓝方块→右容器 3/3
- 单元测试 14 通过（场景图 9 + ControlHandle 5）；集成测试 5 通过（含 4 项前置条件拒绝路径）
- 单次任务约 168 仿真步，视频落盘正常

**遗留（按审查结论排期）：**

- place_on / place_next_to 两个技能变体：place_in 框架已稳，排阶段 B 末补齐或 D 初顺带
- LLM API 连通性冒烟测试：明天第一批
- 阶段 C 起点：歧义解析器（纯逻辑可先行）+ LLM Schema

## 2026-07-15（续）— 阶段 C：自然语言与主动询问（DeepSeek）

**LLM 选型（用户决策）**：DeepSeek `deepseek-v4-flash` 起步（能力不够再切 `deepseek-v4-pro`），
OpenAI 兼容接口；未来可能换 qwen3.7-plus/qwen3.6-flash + fun-asr-realtime + cosyvoice-v3-flash
语音栈（qwen3.7-max 只用于复杂规划/关键演示场景）。阶段 C 不含 ASR/TTS。

**完成事项：**

1. 连通性冒烟：key 有效，v4-flash/v4-pro 可用，JSON 模式正常，主演示句子一次解析正确
2. `agent/llm_client.py`：live（写穿缓存）/ cached（纯离线）双模式 → 降级 Level 2 就绪
3. `agent/schemas.py`：UserIntent Pydantic Schema（task/clarify_answer/control/chitchat/unsupported），
   LLM 只输出查询条件，不允许挑选对象
4. `dialogue/resolver.py`：确定性歧义解析（0=未找到/1=唯一/N=询问）+ 9 个单元测试
5. `agent/parser.py`：场景图注入 prompt + few-shot + 校验失败回喂重试一次
6. `dialogue/manager.py`：对话状态机 IDLE/WAITING_CLARIFICATION/READY_TO_EXECUTE，
   输出 TaskGoal 供阶段 D 消费；控制指令（pause/resume/cancel/modify）识别透传
7. `scripts/run_dialogue_demo.py`：文本对话 demo，主演示对话与规划书台词一致

**阶段 C 退出条件验收（tests/scenarios/test_stage_c.py，6/6 通过）：**

- 多对象匹配不随机执行（红色歧义 → 主动询问 → 澄清后唯一解析）✅
- 指令不明确主动询问（缺目标容器时反问）✅
- 超能力范围拒绝（"把桌子搬走"→ 解释边界 + 替代建议）✅
- 附加：pause/cancel 控制指令识别、唯一对象免澄清直达 ✅
- cached 模式离线复跑 6/6 通过（现场断网保底可用）

**成本观察**：全部开发 + 验收调用消耗 tokens 极少（v4-flash 输出 $0.28/M），
缓存命中后复跑零成本。
