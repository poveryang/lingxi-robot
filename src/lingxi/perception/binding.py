"""Track → 目录对象 ID 绑定策略（集中于此，不散落感知管线）。

桌面：每类 (color, shape) 唯一 → 直接映射 catalog ID。
流水线：同类多件 → 入料顺序绑定（spawn_events = 上游 PLC 入料信号语义，
非上帝视角位置关联）；零件 recycled 时解绑。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lingxi.perception.tracker import TrackOutput
from lingxi.scene.catalog import OBJECT_META
from lingxi.scene.world_model import PICKABLE_IDS

SPAWN_ZONE_Y = -1.35 + 0.15   # SPAWN_Y + 0.15，与 conveyor_scene 入场区一致


def class_key(color: str | None, shape: str) -> tuple[str | None, str]:
    return (color, shape)


def _desk_class_map(meta: dict[str, dict]) -> dict[tuple, str]:
    out: dict[tuple, str] = {}
    for oid, m in meta.items():
        if "pickable" not in m.get("affordances", []):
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
    """流水线绑定状态：track_id ↔ part pid，跨帧保持。"""

    _track_to_obj: dict[int, str] = field(default_factory=dict)
    _obj_to_track: dict[str, int] = field(default_factory=dict)
    _suspended: set[str] = field(default_factory=set)

    def reset(self):
        self._track_to_obj.clear()
        self._obj_to_track.clear()
        self._suspended.clear()

    def suspend(self, object_id: str):
        self._suspended.add(object_id)

    def resume_all_except(self, grasped: str | None):
        self._suspended = {grasped} if grasped else set()

    def unbind_recycled(self, recycled: set[str]):
        for pid in recycled:
            tid = self._obj_to_track.pop(pid, None)
            if tid is not None:
                self._track_to_obj.pop(tid, None)

    def bind_conveyor_tracks(
        self,
        tracks: list[TrackOutput],
        spawn_events: list[tuple[int, str]],
        meta: dict[str, dict] | None = None,
    ) -> dict[str, TrackOutput]:
        """流水线：已绑定 track 保持；入场区新 track 按同类最早未绑定入料 pid 绑定。"""
        meta = meta or OBJECT_META
        out: dict[str, TrackOutput] = {}

        for tr in tracks:
            oid = self._track_to_obj.get(tr.track_id)
            if oid:
                out[oid] = tr
                continue
            if tr.position[1] >= SPAWN_ZONE_Y:
                continue
            key = class_key(tr.color, tr.shape)
            for _tick, pid in spawn_events:
                if pid in self._obj_to_track:
                    continue
                m = meta.get(pid, {})
                if class_key(m.get("color"), m.get("shape", "")) != key:
                    continue
                self._track_to_obj[tr.track_id] = pid
                self._obj_to_track[pid] = tr.track_id
                out[pid] = tr
                break

        for oid, tid in list(self._obj_to_track.items()):
            if oid in self._suspended:
                continue
            if oid not in out:
                tr = next((t for t in tracks if t.track_id == tid), None)
                if tr is not None:
                    out[oid] = tr
        return out


@dataclass
class TrackBinding:
    """场景级绑定门面。"""

    scene_key: str
    conveyor: ConveyorBindingState = field(default_factory=ConveyorBindingState)

    def reset(self):
        self.conveyor.reset()

    def suspend(self, object_id: str):
        if self.scene_key == "conveyor":
            self.conveyor.suspend(object_id)

    def apply(
        self,
        tracks: list[TrackOutput],
        *,
        spawn_events: list[tuple[int, str]] | None = None,
        recycled: set[str] | None = None,
        grasped: str | None = None,
        meta: dict[str, dict] | None = None,
    ) -> dict[str, TrackOutput]:
        meta = meta or OBJECT_META
        if self.scene_key == "conveyor":
            self.conveyor.resume_all_except(grasped)
            if recycled:
                self.conveyor.unbind_recycled(recycled)
            return self.conveyor.bind_conveyor_tracks(
                tracks, spawn_events or [], meta=meta)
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
