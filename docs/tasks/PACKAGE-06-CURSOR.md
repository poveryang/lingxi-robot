# PACKAGE-06｜成品包装质检 UI 修复（Cursor 执行卡）

> 归属会话：**「UI 界面」类会话**（`--resume` 复用 PACKAGE-03 的会话 `7d588ffa`）。
> 来源：用户 2026-07-25 实测反馈的 4 个 UI 问题。**只在 package 场景生效，desk/conveyor 不得回退。**

## ⛔ 不可回退清单（优先于本卡任何目标）

1. 不改渲染线程归属（机器人线程独占 env，UI 只读带锁快照）。
2. 不动帧率链路（25fps / JPEG / `gr.Timer` 间隔）。
3. **不动只读 Timer 的 `queue=False`**。
4. 不动 Gradio `delete_cache` 补丁、不动三列布局骨架。
5. 1920 / 1280 宽度**无横向溢出**。
6. **desk / conveyor 面板与预览行为逐字不回退**。
7. 不放宽 `numpy<2`、不碰 torch 源、不改场景/模型/相机配置。

## 四个问题（用户实测）

### 1. 右栏整列改造（package 场景）
- **删掉「在线学习」那一段**——package 场景用不到，整列都给质检。
- **删掉「场景对象」大标题**（不需要保留）。
- 该列自上而下只有三块：**质检统计** / **逐件追溯** / **实时预览**。
- **desk 场景保持原样**（在线学习、场景对象标题都留着）。

### 2. 前置相机预览缺失
用户报：package 场景**前置相机的预览视频没有**。
- 已核实：`package_scene.py` 的 `_default_sensor_configs` **确实配了 `front_camera`**，
  所以不是场景缺相机，而是 **UI 侧取帧/绑定**的问题。
- **排查提示（假设，需你验证）**：package 场景 `perception="groundtruth"`，
  可能因此没有产出感知可视化帧（`PerceivedWorldModel` 的 viz 只在模型后端下生成），
  导致辅助预览为空。若属实，让 package 场景的预览退回**直接读 `front_camera` 原始帧**，
  而不是依赖感知可视化产物。
- **根因写进交付段**，别只改表象。

### 3. 「腕拍照片（2列×3行）」改名 + 图片不显示
- **改名为「实时预览」**。
- **图片不显示的根因（我已定位，照此修）**：面板生成的是
  `/gradio_api/file=<artifacts 下的绝对路径>`（`app.py:812`），但 `demo.launch()`
  （`scripts/run_ui.py:27`、`app.py:2721`）**没有传 `allowed_paths`**——
  Gradio 默认不放行工作目录之外的文件，所以图片被拦。
  **修法**：给 launch 传 `allowed_paths`，把腕拍照片所在目录（`artifacts/images/` 或更精确的
  package 运行目录）加进去。**只加必要目录，别把仓库根整个放行。**
- 修完要能真的显示出图（交付段附验证方式）。

### 4. 排版
- 保持 **2 列 × 3 行**（侧栏窄高）。列宽用百分比、不引入硬 `min-width`（防横向溢出）。

## 测试

- 单测：package 分支输出**不含**在线学习片段与「场景对象」标题；**含**「实时预览」；
  desk 分支**仍含**在线学习与原标题（防回退）。
- `allowed_paths` 配置有断言或至少有明确说明（launch 参数不易单测时，在交付段贴配置）。
- `uv run pytest -q` 全绿，不回退 `test_ui_*` / `test_package_panel.py`。

## 交付段（Cursor 回写）

- 右栏改造：改了哪里、desk 如何保持不变（贴关键断言）：
  - 改动点：
    - `src/lingxi/ui/app.py`：
      - `LingxiApp._status_from_orch`：package 分支文案改为三块固定结构（`质检统计` / `逐件追溯（系统分配编号）` / `实时预览`），并保留 2 列 × 3 行百分比表格。
      - 新增 `LingxiApp._status_panel_visibility()`：仅在 `spec.key == "package"` 时隐藏右栏「场景对象」标题与整段在线学习。
      - `build_app()`：`status-card-title` 与 `learning-panel` 绑定场景可见性；`scene_dd.change` 与主 Timer tick 同步刷新可见性（package 隐藏、desk/conveyor 保持原样）。
  - desk 保持不变的关键断言：
    - `tests/unit/test_package_panel.py::test_status_panel_visibility_keeps_desk_and_hides_package_learning` 断言 desk 返回 `(True, True)`（标题和在线学习仍显示）。
    - `tests/unit/test_ui_layout.py` 仍断言存在 `status-card-title`、`learning-status`、`"### 场景对象"`、`"### 在线学习"`（默认 desk 构建不回退）。

- **前置相机缺失的真实根因** + 修法：
  - 根因已验证属实：`_read_view_bundle()` 原先只读 `session.world.viz_frame()` 生成辅助预览；但 package 场景在 `scene.registry` 中固定 `perception="groundtruth"`，对应 `WorldModel` 无 `viz_frame`，导致 `percep=None`，UI 最终落到空占位帧。
  - 修法：
    - `src/lingxi/execution/session.py` 在机器人所有者线程 `capture_frame()` 同代缓存前置 `front_camera` 的原始 RGB-D 竖向预览（新增 `last_front_rgbd_preview` + `get_front_rgbd_preview_view()` 只读接口）。
    - `src/lingxi/ui/app.py::_read_view_bundle()` 中，当 package 场景 `viz_frame` 不可用时，回退读取上述前置相机缓存（仍为只读，不触发 UI 线程取流/渲染）。

- `allowed_paths` 最终配置（放行了哪些目录、为什么不是仓库根）：
  - `src/lingxi/ui/app.py::launch_kwargs()` 新增：
    - `allowed_paths=[str((REPO_ROOT / "artifacts" / "images" / "package").resolve())]`
  - 放行范围仅为 package 腕拍图片目录；不放开仓库根，避免把无关文件暴露给 `/gradio_api/file=...`。
  - `tests/unit/test_ui_layout.py` 已断言 `launch_kwargs()["allowed_paths"]` 精确等于该目录。

- 图片确实能显示的验证方式：
  - 复现步骤（实机 UI）：
    1. `uv run python scripts/run_ui.py --port 7861`
    2. 切到「成品包装质检」，执行至少 1 件带 `photo_path` 的质检留档。
    3. 右栏「实时预览」应显示缩略图（2 列 × 3 行网格，不再仅占位）。
    4. 浏览器 Network 查看对应 `/gradio_api/file=<.../artifacts/images/package/...png>` 请求应返回 200（此前无 `allowed_paths` 会被拦截）。

- 逐条对照不可回退清单：
  1. **线程归属未改**：UI 仍只读 `snapshot`/缓存；前置预览采集放在 `RobotSession.capture_frame()`（所有者线程）完成。
  2. **帧率链路未改**：未修改 25fps/JPEG/`TIMER_INTERVAL_S`。
  3. **`queue=False` 未改**：主 Timer 和学习 Timer 的 `queue=False` 保持。
  4. **delete_cache/三列骨架未改**：未动 patch 与主布局网格结构；仅调整右栏组件可见性与文案。
  5. **无横向溢出**：实时预览仍为 `table width:100%` + `td width:50%`，未引入硬 `min-width`。
  6. **desk/conveyor 不回退**：显隐逻辑只对 package 生效；desk/conveyor 仍显示原「场景对象」与在线学习结构。
  7. **环境与场景配置未动**：未改 numpy/torch 源、未改场景/模型/相机配置。

- 单测 + `uv run pytest -q`：
  - 新增/更新：
    - `tests/unit/test_package_panel.py`
      - package 文案含「实时预览」，不含「在线学习/场景对象」
      - desk/package 右栏显隐策略断言（防 desk 回退）
      - package 在无 `viz_frame` 时前置缓存回退断言
    - `tests/unit/test_ui_layout.py`
      - `launch_kwargs()["allowed_paths"]` 断言
  - 相关子集：
    - `uv run pytest -q tests/unit/test_package_panel.py tests/unit/test_ui_layout.py tests/unit/test_wrist_frame_cache.py tests/unit/test_ui_semantics.py tests/unit/test_ui_thread_safety.py`
    - 结果：`51 passed`
  - 全量：
    - `uv run pytest -q`
    - 结果：`397 passed, 58 deselected, 6 warnings`
