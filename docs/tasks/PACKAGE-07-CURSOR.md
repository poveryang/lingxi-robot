# PACKAGE-07｜成品包装质检：右栏占位 / 实时预览 / 逐个质检语义（Cursor 执行卡）

> 归属会话：**「UI 界面」类 CLI 会话**（新工作流首卡：`agent create-chat`，回填 handoff）。
> 来源：用户 2026-07-25 对 PACKAGE-06 收口后的三条实测反馈。
> **只在 package 相关路径改；desk / conveyor 不得回退。**
> 架构判据：只加/用原语，不加模式（禁止复活 `process` / `mode=package_qc` / 关键词旁路表）。

## ⛔ 不可回退清单

1. 不改渲染线程归属（机器人线程独占 env，UI 只读带锁快照）。
2. 不动帧率链路（25fps / JPEG / `gr.Timer` 间隔）。
3. **不动只读 Timer 的 `queue=False`**。
4. 不动 Gradio `delete_cache` 补丁、不动三列布局骨架。
5. 1920 / 1280 宽度**无横向溢出**。
6. **desk / conveyor 面板与预览行为逐字不回退**。
7. 不放宽 `numpy<2`、不碰 torch 源、不改场景/模型/相机配置。
8. `allowed_paths` 只放行 package 图片目录（已有），勿放开仓库根。

## 根因（已核实，照此修）

### 1. 在线学习标题没了但仍占位
PACKAGE-06 对 package 只做 `visible=False`，`learning-panel` 仍在组件树里占 flex 空间。
**修法**：`spec.key == "package"` 时**不创建**在线学习列（或不占布局空间），不仅隐藏。

### 2. 「实时预览」与统计在「逐个质检」时不刷新
图廊/统计过滤 `routed_bin ∈ {ok_bin_01, ng_bin_01}`，而纯 `inspect` 写入
`routed_bin="inspect_only"`，记录被丢掉。
**修法**：接受 `inspect_only`（或凡有 `photo_path` 的质检记录）进入预览网格与计数。

### 3. 「逐个质检」像在追问名字 / 复合句卡死
日志 `artifacts/logs/sessions/ui_20260725_202919_fcce5e.jsonl`：
- idle 下裸「逐个质检」其实已正确展开 6×inspect（勿误判为未理解）。
- 「把包装盒放到中间平台,逐个质检」里 `place_on` 无 `all_matching` → object 澄清；
  随后独立「逐个质检」被当成 clarify_answer 吞掉。
**修法**（第一性原理，无专用模式）：
- parser/few-shot：确保「逐个质检」→ `inspect + all_matching=true`（可 `category=box`）。
- 复合句里 `place_on` 对包装盒也应 `all_matching`；reference 解析到检视平台。
- 用户发出完整新任务时，应覆盖/取消 pending clarify，而不是当 clarify_answer。

## 涉及文件（预期）

- `src/lingxi/ui/app.py`（右栏构建、`_status_from_orch` 过滤）
- `src/lingxi/agent/parser.py`（提示词/few-shot，若需）
- `src/lingxi/dialogue/manager.py`（澄清态覆盖，若需）
- `tests/unit/test_package_panel.py`、`tests/unit/test_package_qc_trigger.py`（及必要对话单测）

## 测试

```bash
uv run pytest -q tests/unit/test_package_panel.py tests/unit/test_package_qc_trigger.py tests/unit/test_ui_layout.py
uv run pytest -q   # 全绿
# 若改了解析提示词并刷新 dialogue_eval_cache：必须证明 cached strict 仍满配通过，且只新增不篡改旧条目
```

## 交付段（Cursor 回写）

- 右栏占位：改了哪里；desk 如何保持（贴断言）：
  - `LingxiApp._status_panel_visibility`：package 返回 `(False, "hidden")`（Gradio 6：
    `visible=False` 仍占 flex；`"hidden"` 不占布局）。desk/conveyor 仍 `(True, True)`。
  - CSS：去掉 `#learning-panel { display:flex !important }` 对隐藏态的覆盖；对
    `.hide` / `display:none` / `aria-hidden` 强制 `height:0; flex:0`。
  - 断言：`test_status_panel_visibility_keeps_desk_and_hides_package_learning` →
    desk `(True, True)`，package `(False, "hidden")`。
- 预览/统计：`inspect_only` 如何纳入：
  - `_status_from_orch` 接受 `routed_bin ∈ {ok_bin_01, ng_bin_01, inspect_only}`，
    或任意带非空 `photo_path` 的成品盒记录；仍用 `is_ng` 汇总 OK/NG。
  - 断言：`test_status_panel_package_includes_inspect_only_in_stats_and_preview`。
- 对话：复合句与澄清覆盖如何修；旁路是否仍 grep 为空：
  - Schema 增加 `platform`；parser 提示词/few-shot 补「逐个质检」「包装盒→平台+质检」；
    `normalize_intent_json` 把非法 `position_hint=center`→`category=platform`，
    「逐个/包装盒」确定性补 `all_matching`。
  - `all_matching`/`select_all` 展开保留 `reference_query`；`inspect` 不吃 `claimed` 排他。
  - `_coerce_clarification`：完整新任务（尤其「逐个质检」）在澄清态下重解析覆盖旧队列。
  - 旁路：`process` ∉ TaskSpec；无 `_handle_package_process_intent` / `_PACKAGE_QC_*` /
    orchestrator `package_qc`（`test_package_qc_side_route_removed_*` 仍绿）。
- 单测 + `uv run pytest -q` 原文结果：
  - 卡内：`tests/unit/test_package_panel.py tests/unit/test_package_qc_trigger.py
    tests/unit/test_ui_layout.py` + 相关对话/归一化单测全绿。
  - 全量：`401 passed, 58 deselected, 6 warnings in 102.38s (0:01:42)`。
- dialogue_eval（若触发）：
  - 提示词变更使 cache key 变化；live 刷新只**新增** 25 条
    `tests/fixtures/dialogue_eval_cache/*.json`（旧 52 条未改，`git status` 无 `M`）。
  - `uv run pytest -q tests/test_dialogue_eval_cached.py` → 1 passed；
    cached strict 满配随全量 pytest 通过。
- 逐条对照不可回退清单：
  1. 渲染线程归属：未改。
  2. 帧率链路：未改。
  3. Timer `queue=False`：未改。
  4. `delete_cache` / 三列骨架：未改（仍创建 learning-panel 节点，仅 package 用
     `visible="hidden"` + CSS 清零占位；desk 行为不变）。
  5. 宽度溢出：未加硬 min-width。
  6. desk/conveyor 面板断言保持。
  7. numpy/torch/场景相机：未碰。
  8. `allowed_paths` 仍仅 package 图片目录。
