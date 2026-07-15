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
