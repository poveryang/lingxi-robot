"""PoseJournal：从世界快照维护对象起始/当前位姿与有界轨迹。"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class PoseRecord:
    """单对象位姿记录。"""

    initial: np.ndarray
    current: np.ndarray
    trajectory: deque[tuple[float, np.ndarray]]


class PoseJournal:
    """运行时位姿日志（纯数据层，无仿真依赖）。"""

    def __init__(self, maxlen: int = 64):
        if maxlen <= 0:
            raise ValueError("maxlen must be positive")
        self.maxlen = int(maxlen)
        self._records: dict[str, PoseRecord] = {}
        self._last_logged_pose: dict[str, np.ndarray] = {}

    def update(self, snapshot: list[dict]) -> None:
        """从世界快照刷新位姿。首见对象捕获 initial，后续更新 current+trajectory。"""
        ts = float(time.time())
        for entry in snapshot:
            oid = entry.get("id")
            state = entry.get("state") or {}
            pos = state.get("position")
            if oid is None or pos is None:
                continue
            xyz = np.asarray(pos, dtype=np.float64).copy()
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
                old_position=[round(float(v), 6) for v in old],
                new_position=[round(float(v), 6) for v in rec.current],
                distance=float(round(dist, 6)),
            )
            self._last_logged_pose[oid] = rec.current.copy()
