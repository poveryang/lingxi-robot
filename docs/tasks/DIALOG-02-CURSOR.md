# DIALOG-02｜位置记忆基础：PoseJournal（Cursor 执行卡）

> 归属会话：**「对话/世界状态」类 Cursor 会话**（`--resume` 复用 DIALOG-01 的会话）。
> 需求出处：REQ-02b（位置记忆/返回原处的**数据基础**）+ REQ-04b 缺口①（臂/物位姿轨迹记录）。

## 范围说明（重要）

本卡**只做可纯单测的数据层**：记录每个对象的**起始/当前位姿 + 有界轨迹**，并可写入 session 日志。
**不做**"返回原处"的**执行**（放回绝对位姿要动 sim 独占的技能层、需真机/仿真验证，留作后续 DIALOG-03，
待用户在场时做）。这样本卡的正确性能被单元测试完全覆盖。

## 角色与边界

写代码 + 单元测试 + 出证据，回写「交付段」。**不 commit、不改 `docs/handoff.md` 正文。**
不放宽 `numpy<2`、不碰 torch 源、**不改技能/规划/执行层**（本卡是只读消费世界快照的数据层）。

## 现状

- 世界快照 `scene/world_model.build_snapshot(positions, grasped_id=...)` 提供各对象**当前**位置（np 数组 xyz）。
- 仅建场 `set_initial_pose`（静态初始化），**无运行时原始位姿日志、无轨迹**。
- `obs.py` 已有会话 JSONL 观测器（LOG-ORG-01 后写入 `artifacts/logs/sessions/`）。

## 目标

新增 **PoseJournal**：每轮/每步从**世界快照**更新，记录每个对象的
- `initial`：reset 后**首次见到**该对象的位置（= "原处"）；
- `current`：最新位置；
- `trajectory`：**有界** deque（`maxlen`，如 64）的 `(ts, pos)`，防无界增长（守两次 128GB OOM 教训）。

并提供只读查询与可选的 session 日志写入（喂 REQ-04b 离线分析）。

## 期望的数据结构

```python
@dataclass
class PoseRecord:
    initial: np.ndarray                       # 首见位姿(xyz)，即"原处"
    current: np.ndarray                       # 最新位姿
    trajectory: deque[tuple[float, np.ndarray]]  # 有界 (ts, xyz)

class PoseJournal:
    def __init__(self, maxlen: int = 64): ...
    def update(self, snapshot: list[dict]) -> None:  # 从世界快照刷新（首见→initial，之后→current+轨迹）
    def original_pose(self, object_id: str) -> np.ndarray | None:
    def current_pose(self, object_id: str) -> np.ndarray | None:
    def reset(self) -> None:                  # env.reset 后清空，下一次 update 重新捕获 initial
    def log_to(self, logger, *, moved_eps: float = 1e-3) -> None:  # 可选：把有移动的对象写 session JSONL
```

- 位姿先用**位置 xyz**（快照即提供）；朝向留待需要时扩展，本卡不做。
- 日志记录格式沿用 `{ts, source, kind, ...}`，`source="pose"`；仅当位移 > `moved_eps` 才写，避免刷屏/无界。

## 测试用例（tests/unit/test_pose_journal.py，新增）

| # | 用例 | 断言 |
|---|------|------|
| T1 | 空 journal，update 一次含 apple@P0 | `original_pose(apple)==P0`、`current_pose(apple)==P0` |
| T2 | 依次 update P0、P1 | `original_pose==P0`（不变）、`current_pose==P1` |
| T3 | update N 次（N>maxlen） | `trajectory` 长度 == maxlen，且保留最近的（末位==最后一次）|
| T4 | reset() 后 update 新的 P2 | `original_pose` 重新捕获为 P2（reset 清了旧 initial）|
| T5 | 中途新出现 banana | banana 的 initial = 其首见位置，不影响 apple 的 initial |
| T6 | log_to：apple 从 P0 移到 P1 后调用 | 产生 1 条 `source="pose"` 记录含 object_id 与新旧位置；未移动的对象不产生记录（moved_eps 生效）|

> 每条断言用具体坐标；trajectory 有界性（T3）必须覆盖。

## 涉及文件

新增 `src/lingxi/scene/pose_journal.py`（或就近合适位置）；新增 `tests/unit/test_pose_journal.py`。
**不改** 技能/规划/执行/UI（本卡纯数据层；接入 UI/执行留作后续卡）。

## 验收标准

1. `PoseJournal` 按快照正确维护 initial/current/有界 trajectory；reset 语义正确。
2. `log_to` 仅在位移超阈时写 `source="pose"` 记录，格式与 obs 兼容，**有界不刷屏**。
3. `uv run pytest -q` 全绿（新增 T1–T6 并入，不回退既有）。
4. 不触碰技能/执行层，无 sim 依赖（纯单测可验）。

## 交付段（Cursor 回写）

- 实现摘要 / 实际涉及文件：
  - 新增纯数据层 `PoseJournal`：`src/lingxi/scene/pose_journal.py`。
  - 新增 `PoseRecord`（`initial/current/trajectory`），`trajectory` 使用有界 `deque(maxlen)`，默认 64，防止无界增长。
  - `update(snapshot)`：从快照读取 `state.position`，首见对象捕获 `initial`，后续仅更新 `current` 并追加轨迹采样。
  - `original_pose/current_pose/reset`：提供只读查询与 reset 后重捕获 initial 的语义。
  - `log_to(logger, moved_eps)`：兼容 `obs.JsonlLogger.log(source, kind, **fields)`，仅当位移超过阈值写 `source="pose"`,`kind="moved"`，字段含 `object_id/old_position/new_position/distance`；未移动对象不刷日志。
  - 新增单测 `tests/unit/test_pose_journal.py` 覆盖 T1-T6（含 trajectory 有界性 T3、moved_eps 行为 T6）。
  - 本卡未修改技能/规划/执行/UI。
- 测试结果（新增 + 回归）：
  - `uv run pytest -q tests/unit/test_pose_journal.py`：6 passed（T1-T6 全过）。
  - `uv run pytest -q`：**357 passed, 56 deselected**（全绿）。
- 遗留/待 Fable5 决策：
  - `log_to` 目前采用“相对上次已记录位姿”判定并增量写日志，能抑制重复刷屏；若后续离线分析更偏好“相对 initial 的累计位移”口径，建议在 DIALOG-03 前统一日志语义。
  - 本卡只提供数据基础，未接入“返回原处”执行链路（按卡片范围留给 DIALOG-03）。
