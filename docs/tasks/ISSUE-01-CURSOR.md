# ISSUE-01｜日志语义：区分"整体回退真值"与"个别对象未绑定"（Cursor 执行卡）

> 归属会话：**「基础设施/chore」类 Cursor 会话**（`--resume` 复用 LOG-ORG-01 的会话）。
> 出处：需求池 ISSUE-01（2026-07-24 分析 61 个会话 / 1468 条日志得出）。

## 角色与边界

写代码 + 单元测试 + 出证据，回写「交付段」。**不 commit、不改 `docs/handoff.md` 正文。**
**本卡只改日志语义，不得改变任何感知/执行行为**。不放宽 `numpy<2`、不碰 torch 源、不改模型/场景。

## 问题（已实测）

会话日志里有 **116 条 `source="perception", kind="fallback"`**，但这些记录的
**`backend` 字段全是 `"YOLO model"`**——它们**并不是**"整体感知退回真值后端"，
实际语义是「**个别对象未被检测绑定 → 该对象改用真值位置**」（记录里还带
`objects` / `out_of_fov_skipped` / `n_raw` / `n_tracker_input` / `n_tracks` / `n_bound`）。

**危害**：做日志分析时，116 条 "fallback" 会被误读成"感知大面积失效"，掩盖真正的整体回退事件。
这直接妨碍「从日志中发现问题」这个目标。

## 目标

把两种语义**在 `kind` 上分开**：

| 语义 | `kind` | `backend` |
|------|--------|-----------|
| **整体**感知后端回退到真值 | 保持 `"fallback"` | `"groundtruth"` |
| **个别对象**未绑定、该对象用真值位 | 改为 **`"object_unbound"`** | 保留实际后端（如 `"YOLO model"`）|

- 两类记录**原有字段一律保留**（诊断计数器 `n_raw`/`n_tracks`/`n_bound`、`objects`、`out_of_fov_skipped` 等）。
- **无未绑定对象时不产生记录**（别刷屏）。
- 历史日志里已写入的 `"fallback"` 不用迁移（历史数据，照旧即可）。

## 定位提示（省排查）

- 整体回退的记录点在 `src/lingxi/perception/world.py` 约 147 行附近：
  `self.logger.log("perception", reason, backend="groundtruth", **extra)`。
- 个别对象未绑定的记录点是另一处（发出 `kind="fallback"` 且 `backend="YOLO model"` 的那个调用）——
  按上面列的字段组合定位。

## 测试用例（新增 `tests/unit/test_perception_log_semantics.py`）

| # | 场景 | 断言 |
|---|------|------|
| T1 | 整体回退真值后端 | 记录 `kind=="fallback"` 且 `backend=="groundtruth"` |
| T2 | 模型在跑，但个别对象未绑定 | 记录 `kind=="object_unbound"` 且 `backend` 为实际后端（非 groundtruth）；`objects` 含该对象 |
| T3 | T2 的记录字段完整 | `n_raw` / `n_tracks` / `n_bound` / `out_of_fov_skipped` 等原有字段仍在 |
| T4 | 模型在跑且**所有对象都绑定成功** | **不产生** `object_unbound` 记录 |

> 用假 logger 采集记录（参考 `tests/unit/test_pose_journal.py` 里的 `_CaptureLogger` 写法）断言 kind/字段。

## 验收标准

1. 两种语义的 `kind` 已分开，字段无丢失。
2. T1–T4 有单测且通过。
3. **感知/执行行为零变化**（只改日志文案与 kind）。
4. `uv run pytest -q` 全绿，不回退既有感知测试。

## 交付段（Cursor 回写）

- 实现摘要 / 实际涉及文件（含两个记录点的具体位置）：
- `src/lingxi/perception/world.py`：仅修改日志语义，不改感知/执行流程。
- 记录点 1（整体回退真值）：`PerceivedWorldModel._degrade_to_truth()` 内 `self.logger.log(...)` 改为固定 `kind="fallback"` 且 `backend="groundtruth"`，并新增 `reason` 字段承载原先原因（如 `model_capture_failed` / `model_load_failed`）。
- 记录点 2（个别对象未绑定）：`PerceivedWorldModel.positions()` 中 `if misses and self.logger and self._should_log_fallback(miss_set):` 分支的日志 `kind` 从 `"fallback"` 改为 `"object_unbound"`，`backend=self._source_label()` 与 `objects`、`n_raw`、`n_tracker_input`、`n_tracks`、`n_bound`、`out_of_fov_skipped`、`off_scene_skipped` 等原字段全部保留；`misses` 为空时仍不产生日志。
- `tests/unit/test_perception_log_semantics.py`（新增）：按卡补齐 T1-T4，使用假 logger 采集并断言日志语义与字段。
- `tests/unit/test_fallback_evidence.py`：同步旧断言中的个别未绑定日志 `kind`（`fallback` → `object_unbound`），保持既有感知回归测试意图不变。
- 测试结果（新增 T1–T4 + 回归）：
- `uv run pytest -q tests/unit/test_perception_log_semantics.py tests/unit/test_fallback_evidence.py`：`15 passed`。
- `uv run pytest -q`：`361 passed, 56 deselected`（全绿）。
- 遗留/待 Fable5 决策：
- 无。当前改动仅限日志 kind 语义与分类，感知/执行行为未变。
