# PACKAGE-03｜右侧面板按场景自适应：成品包装质检面板（Cursor 执行卡）

> 归属会话：**「UI 界面」类 Cursor 会话（首卡）**。需求出处：**REQ-13**（选 A：分配式追溯 id）+ REQ-01 收尾。
> 这是本条线唯一碰 `ui/app.py` 的卡——**UI 铁律优先于本卡任何目标**。

## ⛔ 不可回退清单（违反即判失败，优先于功能）

1. **不改渲染线程归属**：机器人线程独占 `env`/渲染；UI 只读带锁快照。
2. **不动帧率链路**：主画面 25fps / JPEG 编码 / `gr.Timer` 间隔一律不改。
3. **不动 `queue=False`**：只读 Timer 的 `queue=False` 绝不能去掉或改成排队（`app.py:2536-2540` 等）。
4. **不动 Gradio `delete_cache` 补丁**、不动布局骨架（三列等高结构）。
5. **1920 / 1280 浏览器宽度下不得出现横向溢出**。
6. **桌面(desk)与流水线(conveyor)面板行为不回退**——desk 必须与现在**逐字一致**。
7. 不放宽 `numpy<2`、不碰 torch 源、不改场景/模型/相机。

## 接入点（已定位，照用；勿另造）

- 右栏内容由 `LingxiApp._status_from_orch(orch)`（`src/lingxi/ui/app.py:713` 起）产出——
  **纯只读、返回 markdown 文本、不涉线程/Timer/布局**。**本卡的改动应集中在这里按场景分支**，
  这是风险最低的做法。
- 场景键：`self.spec.key`（`build_scene` 返回的 `SceneSpec`，见 `app.py:598`）。值为 `desk` / `conveyor` / `package`。
- 数据源（已就绪，无需新建）：`src/lingxi/scene/package_trace.py`
  - `PACKAGE_TRACE_ID_BY_OBJECT`：`package_01 → "PKG-001"` …（系统分配追溯号）
  - 逐件记录/汇总构造函数 + `ok_count / ng_count`（读该模块现有 API，别重写）
  - 照片路径由处理循环写入记录（`photo_path`）。
- 判 ng：`lingxi.scene.catalog.is_ng(object_id)`。

## 目标

`_status_from_orch` 按场景分支产出右栏内容：

- **`desk`（桌面协作）**：**保持现状，一字不改**（场景对象 + 在线学习）。
- **`package`（成品包装质检）**：新面板——
  1. **OK / NG 计数**（两个数，来自 trace 汇总；无数据时显示 0）；
  2. **逐件清单**：每件一行/一格，含**追溯 id（PKG-00X）** + **OK/NG 状态**；
  3. **腕拍照片画廊**：若该件已有 `photo_path` 且文件存在则展示缩略图。
     **排版：2 列 × 3 行**（侧栏是窄高的，2×3 比 3×2 更贴列形；6 件正好）。
     Gradio 右栏若只能吃 markdown 字符串，**用 markdown 图片语法或 HTML 表格实现 2 列布局**即可；
     **不得为此改动布局骨架或新增 Timer**。
  4. 无数据（还没开始处理）时给一句友好占位，不要报错、不要空白。
- **`conveyor`（流水线）**：**本卡不做**（留后续卡），保持现状。

**诚实口径**：追溯 id 是**系统分配**的编号，**不是 OCR/读码读出**——面板文案不得写"识别到编号/读取条码"之类。

## 测试（纯单测，必须）

新增 `tests/unit/test_package_panel.py`（或就近扩展 UI 测试）：
- `desk` 场景下 `_status_from_orch` 输出与改动前**等价**（可对关键片段断言，确保未回退）。
- `package` 场景下输出含：OK/NG 计数、至少一个 `PKG-0` 追溯 id、ng 件标为 NG。
- 无 trace 数据时不抛异常且有占位文案。
- 可用假 orch/snapshot 构造（参考 `tests/unit/test_ui_semantics.py` / `test_ui_layout.py` 的既有做法）。
- `uv run pytest -q` 全绿，不回退既有 UI 测试（`test_ui_layout.py`/`test_ui_semantics.py`/`test_ui_thread_safety.py`）。

## 验收标准

1. 三场景分支正确；**desk 输出未回退**（有单测证明）。
2. package 面板含 OK/NG 计数 + PKG 追溯 id + 状态 + 2×3 画廊（有照片时）。
3. **不可回退清单全部遵守**（尤其 `queue=False`、Timer、线程、无横向溢出）。
4. `uv run pytest -q` 全绿。
5. 交付段说明改了 `app.py` 的哪几处、为什么不影响线程/帧率。

## 交付段（Cursor 回写）

- `app.py` 实际改动位置与范围（行号/函数）：
  - 仅修改 `src/lingxi/ui/app.py` 的 `LingxiApp._status_from_orch`（`app.py:713` 起）。
  - 改动内容：按 `self.spec.key` 增加 `package` 分支输出（OK/NG 计数、逐件追溯、2×3 照片画廊）；`desk/conveyor` 走原有对象列表逻辑，保持原行为。
  - 未修改任何 UI 构建代码（`build_app`）、CSS、Timer、线程调度、渲染链路、场景/模型/相机配置。

- 为什么不影响渲染线程/帧率/queue=False（逐条对照不可回退清单）：
  1. **不改渲染线程归属**：改动仅在只读函数 `_status_from_orch` 内，继续只读 `orch.snapshot()` 缓存，不触发 `env.step/render/world.snapshot`。
  2. **不动帧率链路**：未改 `TIMER_INTERVAL_S`、25fps/JPEG 相关常量与会话编码路径。
  3. **不动 `queue=False`**：未触及任何 `gr.Timer(...).tick(..., queue=False)` 绑定代码。
  4. **不动 `delete_cache` 补丁和三列布局骨架**：未修改 Gradio patch 逻辑、`build_app` 结构、主网格列定义。
  5. **1920/1280 无横向溢出**：仅返回右栏 markdown/HTML 文本；画廊固定 `table width:100%` + 两列 `width:50%`，不引入硬 min-width。
  6. **desk/conveyor 行为不回退**：`desk` 与 `conveyor` 分支保持原对象列表输出路径；新增单测覆盖 desk 关键片段。
  7. **不放宽 numpy<2 / 不改场景模型相机**：本卡无依赖/环境变更，仅 UI 只读文本拼装与单测新增。

- package 面板输出样例（贴一段实际生成的文本/HTML）：
  - 运行 `LingxiApp._status_from_orch`（`spec.key='package'`，两条 trace 记录，其中 1 条带有效 `photo_path`）得到：
  ```text
  **质检统计**
  - OK：1
  - NG：1
  
  **逐件追溯（系统分配编号）**
  - PKG-001：OK
  - PKG-005：NG
  
  **腕拍照片（2列×3行）**
  <table style="width:100%;table-layout:fixed;border-collapse:separate;border-spacing:6px 4px;">
  <tr>
  <td style="width:50%;vertical-align:top;"><div><strong>PKG-001</strong>｜OK<br><img src="/gradio_api/file=/tmp/package_panel_sample.png" alt="PKG-001" style="width:100%;max-height:120px;object-fit:cover;border-radius:6px;"/></div></td>
  <td style="width:50%;vertical-align:top;"><div style="color:#666;">暂无照片</div></td>
  </tr>
  ...
  </table>
  ```

- 单测结果 + `uv run pytest -q`：
  - 新增：`tests/unit/test_package_panel.py`
    - `test_status_panel_desk_path_keeps_existing_output_semantics`
    - `test_status_panel_package_includes_counts_trace_id_and_ng`
    - `test_status_panel_package_without_trace_data_shows_placeholder`
  - UI 回归子集：`uv run pytest -q tests/unit/test_package_panel.py tests/unit/test_ui_semantics.py tests/unit/test_ui_layout.py tests/unit/test_ui_thread_safety.py`
    - 结果：`41 passed`
  - 全量：`uv run pytest -q`
    - 结果：`388 passed, 58 deselected, 6 warnings`

- 遗留/待 Fable5 决策：
  - 暂无阻塞项；若后续需要“处理中/待处理”状态展示规则（当前无 trace 时按友好占位）可在后续卡定义口径。
