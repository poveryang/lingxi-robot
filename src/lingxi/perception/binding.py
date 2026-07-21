"""Track → 目录对象 ID 绑定策略（集中于此，不散落感知管线）。

桌面：每类 (color, shape) 唯一 → 直接映射 catalog ID。
流水线：同类多件 → 入料顺序绑定（spawn_events = 上游 PLC 入料信号语义，
非上帝视角位置关联）；零件 recycled 时解绑。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lingxi.perception.tracker import TrackOutput
from lingxi.scene.catalog import OBJECT_META
from lingxi.scene.world_model import PICKABLE_IDS

def class_key(color: str | None, shape: str) -> tuple[str | None, str]:
    return (color, shape)


def _desk_class_map(meta: dict[str, dict]) -> dict[tuple, str]:
    out: dict[tuple, str] = {}
    for oid, m in meta.items():
        affordances = m.get("affordances", [])
        if "pickable" not in affordances and "perceptible" not in affordances:
            continue
        key = class_key(m.get("color"), m["shape"])
        out[key] = oid
    return out


def bind_desk_tracks(tracks: list[TrackOutput],
                     meta: dict[str, dict] | None = None) -> dict[str, TrackOutput]:
    """桌面：每类唯一，track 按 (color,shape) 直接绑定对象 ID。"""
    meta = meta or OBJECT_META
    cmap = _desk_class_map(meta)
    by_key: dict[tuple, list[TrackOutput]] = {}
    for tr in tracks:
        key = class_key(tr.color, tr.shape)
        if key in cmap:
            by_key.setdefault(key, []).append(tr)
    result: dict[str, TrackOutput] = {}
    for key, oid in cmap.items():
        cands = by_key.get(key, [])
        if not cands:
            continue
        cands.sort(key=lambda t: (t.coasting, t.position[2]))
        result[oid] = cands[0]
    return result


@dataclass
class ConveyorBindingState:
    """流水线无状态绑定器：每帧从 PLC 队列与可见轨迹完整重建。"""

    last_evidence: dict = field(default_factory=dict)

    def reset(self):
        self.last_evidence = {}

    def bind_conveyor_tracks(
        self,
        tracks: list[TrackOutput],
        spawn_events: list[tuple[int, str]],
        meta: dict[str, dict] | None = None,
        *,
        recycled: set[str] | None = None,
        grasped: str | None = None,
        placed_at: dict[str, int] | None = None,
        current_tick: int = 1_000_000,
        spawn_y: float = -1.35,
        belt_step: float = 0.0009,
        queue_gap: float = 0.16,
    ) -> dict[str, TrackOutput]:
        """当前带队列与可见轨迹求类别相等、满足运动学的保序最大匹配。

        物理皮带严格单列且不允许超车，因此 track 的 y 降序等于入场 tick 升序。
        队列可跳过不可见洞；匹配数相同时选队列位字典序最靠前的组合。
        """
        meta = meta or OBJECT_META
        recycled = set(recycled or ())
        placed_at = dict(placed_at or {})
        latest_spawn: dict[str, int] = {}
        for tick, pid in spawn_events:
            latest_spawn[pid] = int(tick)
        queue = sorted(
            ((tick, pid) for pid, tick in latest_spawn.items()
             if pid not in recycled
             and pid != grasped
             and placed_at.get(pid, -1) < tick),
            key=lambda item: (item[0], item[1]),
        )
        visible = sorted(
            (tr for tr in tracks if not tr.coasting),
            key=lambda tr: (-float(tr.position[1]), tr.track_id),
        )
        tolerance = 2.0 * float(queue_gap)
        candidates: list[list[bool]] = []
        reasons: list[list[str]] = []
        for tr in visible:
            candidate_row: list[bool] = []
            reason_row: list[str] = []
            for tick, pid in queue:
                part = meta.get(pid, {})
                if class_key(tr.color, tr.shape) != class_key(
                        part.get("color"), part.get("shape", "")):
                    candidate_row.append(False)
                    reason_row.append("class_mismatch")
                    continue
                elapsed = max(0, int(current_tick) - int(tick))
                max_y = float(spawn_y) + float(belt_step) * elapsed + tolerance
                if float(tr.position[1]) > max_y:
                    candidate_row.append(False)
                    reason_row.append("kinematic_upper_bound")
                    continue
                candidate_row.append(True)
                reason_row.append("ok")
            candidates.append(candidate_row)
            reasons.append(reason_row)

        # 规模至多 10×10；DP 求保序最大匹配。tie-break：先覆盖更靠下游
        # （track 序更前）的可见轨迹，再取队列位组合最靠前。
        from functools import lru_cache

        def solution_key(pairs: tuple[tuple[int, int], ...]):
            return (-len(pairs), tuple(t for t, _q in pairs),
                    tuple(q for _t, q in pairs))

        @lru_cache(maxsize=None)
        def solve(track_i: int, queue_i: int) -> tuple[tuple[int, int], ...]:
            if track_i >= len(visible) or queue_i >= len(queue):
                return ()
            choices = [
                solve(track_i, queue_i + 1),
                solve(track_i + 1, queue_i),
            ]
            if candidates[track_i][queue_i]:
                choices.append(
                    ((track_i, queue_i),) + solve(track_i + 1, queue_i + 1))
            return min(choices, key=solution_key)

        pairs = solve(0, 0)
        out: dict[str, TrackOutput] = {}
        for track_i, queue_i in pairs:
            tr = visible[track_i]
            _tick, pid = queue[queue_i]
            out[pid] = tr
        matched_tracks = {track_i for track_i, _queue_i in pairs}
        self.last_evidence = {
            "queue": [
                {"index": i, "tick": tick, "pid": pid,
                 "shape": meta.get(pid, {}).get("shape")}
                for i, (tick, pid) in enumerate(queue)
            ],
            "tracks": [
                {"index": i, "track_id": tr.track_id, "shape": tr.shape,
                 "y": float(tr.position[1])}
                for i, tr in enumerate(visible)
            ],
            "candidate_reasons": reasons,
            "matches": [
                {"track_index": ti, "queue_index": qi,
                 "track_id": visible[ti].track_id, "pid": queue[qi][1]}
                for ti, qi in pairs
            ],
            "unmatched_track_indices": [
                i for i in range(len(visible)) if i not in matched_tracks],
            "kinematics": {
                "current_tick": int(current_tick), "spawn_y": float(spawn_y),
                "belt_step": float(belt_step), "queue_gap": float(queue_gap),
                "tolerance": tolerance,
            },
        }
        return out


@dataclass
class TrackBinding:
    """场景级绑定门面。"""

    scene_key: str
    conveyor: ConveyorBindingState = field(default_factory=ConveyorBindingState)

    def reset(self):
        self.conveyor.reset()

    def apply(
        self,
        tracks: list[TrackOutput],
        *,
        spawn_events: list[tuple[int, str]] | None = None,
        recycled: set[str] | None = None,
        grasped: str | None = None,
        meta: dict[str, dict] | None = None,
        placed_at: dict[str, int] | None = None,
        current_tick: int = 1_000_000,
        spawn_y: float = -1.35,
        belt_step: float = 0.0009,
        queue_gap: float = 0.16,
    ) -> dict[str, TrackOutput]:
        meta = meta or OBJECT_META
        if self.scene_key == "conveyor":
            return self.conveyor.bind_conveyor_tracks(
                tracks, spawn_events or [], meta=meta, recycled=recycled,
                grasped=grasped, placed_at=placed_at,
                current_tick=current_tick, spawn_y=spawn_y,
                belt_step=belt_step, queue_gap=queue_gap)
        return bind_desk_tracks(tracks, meta=meta)


def pickable_ids_for_scene(scene_key: str, meta: dict[str, dict] | None = None) -> list[str]:
    """当前场景可抓对象 ID（过滤目录里存在但 env 可能没有的项由调用方处理）。"""
    meta = meta or OBJECT_META
    if scene_key == "desk":
        from lingxi.scene.catalog import DESK_OBJECTS
        return [oid for oid in DESK_OBJECTS if "pickable" in DESK_OBJECTS[oid]["affordances"]]
    if scene_key == "conveyor":
        from lingxi.scene.catalog import CONVEYOR_OBJECTS
        return [oid for oid in CONVEYOR_OBJECTS if "pickable" in CONVEYOR_OBJECTS[oid]["affordances"]]
    return list(PICKABLE_IDS)


def perceptible_ids_for_scene(scene_key: str, meta: dict[str, dict] | None = None) -> list[str]:
    """模型应定位的对象；与机械可抓 affordance 明确解耦。"""
    meta = meta or OBJECT_META
    if scene_key == "desk":
        from lingxi.scene.catalog import DESK_OBJECTS
        return [
            oid for oid, item in DESK_OBJECTS.items()
            if ("pickable" in item.get("affordances", [])
                or "perceptible" in item.get("affordances", []))
            and not item.get("guest")
        ]
    return pickable_ids_for_scene(scene_key, meta=meta)
