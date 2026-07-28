"""PoseJournal：对象位姿记忆（场景首见 + 抓取起点/放置终点）。

- update(snapshot)：维护 initial/current/有界轨迹（DIALOG-02）
- mark_pick_start：机械臂抓起**之前**记下起点（供返回原处）
- mark_place_end：放置成功后记下终点（无终点的纯 pick 可不记）
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


def _xyz(pos) -> np.ndarray:
    return np.asarray(pos, dtype=np.float64).reshape(-1)[:3].copy()


def _xyz_list(pos: np.ndarray) -> list[float]:
    return [round(float(v), 6) for v in _xyz(pos)]


@dataclass
class PoseRecord:
    """单对象位姿记录。"""

    initial: np.ndarray
    current: np.ndarray
    trajectory: deque[tuple[float, np.ndarray]]
    # 最近一次抓取前的桌面起点（覆盖写；返回原处优先用这个）
    pick_origin: np.ndarray | None = None
    pick_origin_ts: float | None = None
    # 最近一次放置后的终点（纯 pick 无放置则为 None）
    place_end: np.ndarray | None = None
    place_end_ts: float | None = None
    place_target_id: str | None = None


@dataclass
class TransferRecord:
    """一次抓取→放置（或仅抓取）的起终点摘要。"""

    object_id: str
    start: np.ndarray
    start_ts: float
    end: np.ndarray | None = None
    end_ts: float | None = None
    target_id: str | None = None


class PoseJournal:
    """运行时位姿日志（纯数据层，无仿真依赖）。"""

    def __init__(self, maxlen: int = 64, *, transfer_maxlen: int = 32):
        if maxlen <= 0:
            raise ValueError("maxlen must be positive")
        if transfer_maxlen <= 0:
            raise ValueError("transfer_maxlen must be positive")
        self.maxlen = int(maxlen)
        self._records: dict[str, PoseRecord] = {}
        self._last_logged_pose: dict[str, np.ndarray] = {}
        self._transfers: deque[TransferRecord] = deque(maxlen=int(transfer_maxlen))
        self._open_transfer: dict[str, TransferRecord] = {}

    def update(self, snapshot: list[dict]) -> None:
        """从世界快照刷新位姿。首见对象捕获 initial，后续更新 current+trajectory。"""
        ts = float(time.time())
        for entry in snapshot:
            oid = entry.get("id")
            state = entry.get("state") or {}
            pos = state.get("position")
            if oid is None or pos is None:
                continue
            xyz = _xyz(pos)
            rec = self._records.get(oid)
            if rec is None:
                traj = deque(maxlen=self.maxlen)
                traj.append((ts, xyz.copy()))
                self._records[oid] = PoseRecord(
                    initial=xyz.copy(),
                    current=xyz.copy(),
                    trajectory=traj,
                )
                self._last_logged_pose[oid] = xyz.copy()
                continue
            rec.current = xyz.copy()
            rec.trajectory.append((ts, xyz.copy()))

    def mark_pick_start(
        self,
        object_id: str,
        position,
        *,
        logger=None,
        ts: float | None = None,
    ) -> np.ndarray:
        """抓起前记录起点。返回记下的 xyz。"""
        xyz = _xyz(position)
        now = float(time.time() if ts is None else ts)
        rec = self._ensure_record(object_id, xyz, now)
        rec.pick_origin = xyz.copy()
        rec.pick_origin_ts = now
        # 新抓取开启：清掉上一趟未闭合的终点，避免串台
        rec.place_end = None
        rec.place_end_ts = None
        rec.place_target_id = None
        transfer = TransferRecord(
            object_id=object_id, start=xyz.copy(), start_ts=now,
        )
        self._open_transfer[object_id] = transfer
        self._transfers.append(transfer)
        if logger is not None:
            logger.log(
                "pose",
                "pick_start",
                object_id=object_id,
                position=_xyz_list(xyz),
            )
        return xyz.copy()

    def mark_place_end(
        self,
        object_id: str,
        position,
        *,
        target_id: str | None = None,
        logger=None,
        ts: float | None = None,
    ) -> np.ndarray:
        """放置成功后记录终点。"""
        xyz = _xyz(position)
        now = float(time.time() if ts is None else ts)
        rec = self._ensure_record(object_id, xyz, now)
        rec.current = xyz.copy()
        rec.place_end = xyz.copy()
        rec.place_end_ts = now
        rec.place_target_id = target_id
        transfer = self._open_transfer.pop(object_id, None)
        if transfer is None:
            transfer = TransferRecord(
                object_id=object_id,
                start=(rec.pick_origin.copy() if rec.pick_origin is not None
                       else xyz.copy()),
                start_ts=float(rec.pick_origin_ts or now),
            )
            self._transfers.append(transfer)
        transfer.end = xyz.copy()
        transfer.end_ts = now
        transfer.target_id = target_id
        if logger is not None:
            logger.log(
                "pose",
                "place_end",
                object_id=object_id,
                position=_xyz_list(xyz),
                target_id=target_id,
                start_position=(
                    None if rec.pick_origin is None
                    else _xyz_list(rec.pick_origin)
                ),
            )
        return xyz.copy()

    def pick_origin(self, object_id: str) -> Optional[np.ndarray]:
        rec = self._records.get(object_id)
        if rec is None or rec.pick_origin is None:
            return None
        return rec.pick_origin.copy()

    def place_end(self, object_id: str) -> Optional[np.ndarray]:
        rec = self._records.get(object_id)
        if rec is None or rec.place_end is None:
            return None
        return rec.place_end.copy()

    def last_transfer(self, object_id: str) -> Optional[TransferRecord]:
        for tr in reversed(self._transfers):
            if tr.object_id == object_id:
                return tr
        return None

    def original_pose(self, object_id: str) -> Optional[np.ndarray]:
        rec = self._records.get(object_id)
        return None if rec is None else rec.initial.copy()

    def current_pose(self, object_id: str) -> Optional[np.ndarray]:
        rec = self._records.get(object_id)
        return None if rec is None else rec.current.copy()

    def reset(self) -> None:
        """reset 后清空记录，下一次 update 会重新捕获 initial。"""
        self._records.clear()
        self._last_logged_pose.clear()
        self._transfers.clear()
        self._open_transfer.clear()

    def log_to(self, logger, *, moved_eps: float = 1e-3) -> None:
        """把有实际位移的对象写入 session JSONL（source='pose'）。"""
        if logger is None:
            return
        eps = float(moved_eps)
        for oid, rec in self._records.items():
            old = self._last_logged_pose.get(oid)
            if old is None:
                old = rec.initial.copy()
            dist = float(np.linalg.norm(rec.current - old))
            if dist <= eps:
                continue
            logger.log(
                "pose",
                "moved",
                object_id=oid,
                old_position=_xyz_list(old),
                new_position=_xyz_list(rec.current),
                distance=float(round(dist, 6)),
            )
            self._last_logged_pose[oid] = rec.current.copy()

    def _ensure_record(
        self, object_id: str, xyz: np.ndarray, ts: float,
    ) -> PoseRecord:
        rec = self._records.get(object_id)
        if rec is not None:
            rec.current = xyz.copy()
            return rec
        traj = deque(maxlen=self.maxlen)
        traj.append((ts, xyz.copy()))
        rec = PoseRecord(
            initial=xyz.copy(),
            current=xyz.copy(),
            trajectory=traj,
        )
        self._records[object_id] = rec
        self._last_logged_pose[object_id] = xyz.copy()
        return rec
