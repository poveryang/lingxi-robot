# ISSUE-04-LOG｜把"同类保序欠定"从"未绑定"里分出来（Cursor 执行卡）

> 归属会话：「基础设施/chore」类会话（`--resume` 复用 LOG-ORG-01/ISSUE-01 的会话）。
> 依据：需求池 ISSUE-04 根因定位（2026-07-25）。

## 角色与边界

**本卡只改日志语义，感知/执行/绑定行为零变化。** 不 commit、不改 `docs/handoff.md` 正文、
不放宽 `numpy<2`、不碰 torch 源、不改绑定/跟踪算法本身。

## 背景（已定位，勿重复排查）

`perception/world.py` 的 `positions()` 里，一个"在视野内、可感知、非手持、却没绑定到 track"的对象
会进 `misses` 并记 `kind="object_unbound"`（ISSUE-01 已把它和整体真值回退分开）。但 `object_unbound`
里其实混了**两种性质不同**的情况：

- **A｜同类保序身份欠定**（流水线为主，约 95%）：`n_bound` 已经等于 `n_tracks`（track 都绑上了），
  只是**具体哪个 id 分到哪个 track 在同类多件下欠定**——这是 CONV-01 的**已知设计取舍**，抓取不依赖它
  （检测门控 + 位姿精化，PID 绑定仅遥测）。**属预期内，不是错误。**
- **B｜真·未被绑定**：`n_bound < n_tracks` 或 `n_raw` 明显多于对象数（检测重影/分裂把真 track 挤掉，
  如桌面 banana_01 的 `n_raw=6~7`）。**这才是值得注意的信号。**

现在两者都记成 `object_unbound`，日志分析分不开。

## 目标：加一个确定性的子类字段，不改任何行为

在**已经要记 `object_unbound` 的那条日志**上，**新增一个字段**区分 A/B。**不新增/不减少日志条数，
不改 kind，不改绑定逻辑。**

判据（确定性，基于该条已有的计数器，勿引入新状态）：
- 记 `unbound_kind="identity_underdetermined"`（对应 A）当 `n_bound == n_tracks`
  （track 全绑上了，缺的是"具体 id ↔ track"的分派）；
- 记 `unbound_kind="detection_gap"`（对应 B）当 `n_bound < n_tracks` 或 `n_raw > n_tracks`
  （有 track 没绑上，或原始框多于 track，提示重影/漏配）。
- 两者边界若同时命中，以 `detection_gap` 优先（更值得注意的那类不被掩盖）。

> 具体阈值/判据以"能把现有 116 条正确分流"为准；实现前可读 `artifacts/logs/sessions/*.jsonl`
> 里的真实计数器分布自检，但**不得为凑数而引入按对象名/场景名的特例**。

## 测试用例（tests/unit/test_unbound_kind.py，新增）

用假 logger 采集 + 构造世界快照，覆盖：
| # | 场景 | 断言 |
|---|------|------|
| T1 | `n_bound == n_tracks` 但有对象没分到 id | 该条 `object_unbound` 带 `unbound_kind="identity_underdetermined"` |
| T2 | `n_bound < n_tracks`（有 track 未绑） | `unbound_kind="detection_gap"` |
| T3 | `n_raw > n_tracks`（原始框多于 track，重影） | `unbound_kind="detection_gap"` |
| T4 | 无 miss | 不产生 `object_unbound` 记录（行为不变） |
| T5 | 整体真值回退 | 仍 `kind="fallback"`、`backend="groundtruth"`，不带 `unbound_kind` |

> 可参考 `tests/unit/test_perception_log_semantics.py` 的假 logger 写法。

## 验收标准

1. `object_unbound` 记录新增 `unbound_kind` 字段，正确分流 A/B；**日志条数与既有行为不变**。
2. T1–T5 有单测且通过；未回退 `test_perception_log_semantics.py` / `test_fallback_evidence.py`。
3. `uv run pytest -q` 全绿。
4. 无按对象名/场景名的硬编码特例。

## 交付段（Cursor 回写）

- 判据实现与实际修改文件（记录点位置）：
- `src/lingxi/perception/world.py`：
  - 新增纯计数器判据函数 `classify_unbound_kind(n_raw, n_tracks, n_bound)`，规则为：
    - `n_raw > n_tracks` **或** `n_bound < n_tracks` => `"detection_gap"`（优先）；
    - 否则 `n_bound == n_tracks` => `"identity_underdetermined"`；
    - 防御性兜底仍归 `"detection_gap"`（不引入第三类）。
  - 记录点位置：`PerceivedWorldModel.positions()` 中原有 `self.logger.log("perception", "object_unbound", ...)` 调用处，仅新增字段 `unbound_kind=classify_unbound_kind(...)`；其余 `kind`、字段、日志条数与触发条件不变。
- 本卡未改绑定/跟踪/感知/执行算法，无对象名或场景名硬编码分支。
- 用现有 116 条日志自检的分流结果（identity_underdetermined vs detection_gap 各多少）：
- 实现前按任务卡判据离线扫描 `artifacts/logs/sessions/*.jsonl` 中历史 `source="perception" & kind="fallback" & backend="YOLO model"` 共 **116** 条（即 ISSUE-01 前的同语义历史记录），分流结果：
  - `identity_underdetermined`: **84**
  - `detection_gap`: **32**
- 计数器完整性：`missing_counters=0`，`bad_json_lines=0`。
- 测试结果（新增 T1–T5 + 回归）：
- 新增 `tests/unit/test_unbound_kind.py`，覆盖 T1-T5：
  - T1 `n_bound == n_tracks` 且有 miss => `unbound_kind="identity_underdetermined"`
  - T2 `n_bound < n_tracks` => `unbound_kind="detection_gap"`
  - T3 `n_raw > n_tracks`（且 `n_bound == n_tracks`）=> `unbound_kind="detection_gap"`（优先级验证）
  - T4 无 miss => 不产出 `object_unbound`
  - T5 整体真值回退 => `kind="fallback"` + `backend="groundtruth"` 且不带 `unbound_kind`
- `uv run pytest -q tests/unit/test_unbound_kind.py tests/unit/test_perception_log_semantics.py tests/unit/test_fallback_evidence.py`：`20 passed`
- `uv run pytest -q`：`373 passed, 58 deselected`（全绿）
- 遗留/待 Fable5 决策：
- 无。
