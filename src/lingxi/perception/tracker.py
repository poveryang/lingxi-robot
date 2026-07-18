"""多目标跟踪：按 (color, shape) 分组 + 匀速卡尔曼 + 数据关联。

状态 x,y,vx,vy 用卡尔曼滤波；z 直接对检测值做指数低通。
逐类匈牙利关联（门限 8cm）；丢失检测时 coast（按速度外推，≤10 感知周期）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from lingxi.perception.rgbd import Detection

GATE_M = 0.08
MAX_COAST = 10
Z_ALPHA = 0.35
BIG_COST = 1e6

# 匀速模型 F、观测 H（dt=1 感知周期）
_F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
_H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
_Q = np.diag([1e-4, 1e-4, 5e-3, 5e-3])
_R = np.diag([2e-3, 2e-3])


def _category(det: Detection) -> tuple[str | None, str]:
    return (det.color, det.shape)


@dataclass
class TrackOutput:
    track_id: int
    color: str | None
    shape: str
    position: np.ndarray       # (3,) 世界系
    velocity: np.ndarray       # (2,) vx, vy — 供未来运动抓取提前量
    coasting: bool = False
    detection: Detection | None = None


@dataclass
class _Track:
    track_id: int
    color: str | None
    shape: str
    x: np.ndarray              # [x, y, vx, vy]
    P: np.ndarray
    z: float
    coast: int = 0
    suspended: bool = False
    last_det: Detection | None = None

    def predict(self):
        self.x = _F @ self.x
        self.P = _F @ self.P @ _F.T + _Q

    def update_xy(self, mx: float, my: float):
        z = np.array([mx, my])
        S = _H @ self.P @ _H.T + _R
        K = self.P @ _H.T @ np.linalg.inv(S)
        y = z - _H @ self.x
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ _H) @ self.P
        self.coast = 0

    def update_z(self, mz: float):
        if abs(mz - self.z) > 0.05:
            self.z = mz
        else:
            self.z = Z_ALPHA * mz + (1 - Z_ALPHA) * self.z

    def reinit_from_detection(self, d: Detection):
        self.x = np.array([d.position[0], d.position[1], 0.0, 0.0], dtype=np.float64)
        self.z = float(d.position[2])
        self.P = np.diag([0.01, 0.01, 0.1, 0.1]).astype(np.float64)
        self.coast = 0
        self.last_det = d

    def absorb_detection(self, d: Detection):
        jump = float(np.linalg.norm(self.position - d.position))
        if jump > 0.06:
            self.reinit_from_detection(d)
            return
        self.update_xy(float(d.position[0]), float(d.position[1]))
        self.update_z(float(d.position[2]))
        self.last_det = d

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x[0], self.x[1], self.z])

    @property
    def velocity(self) -> np.ndarray:
        return np.array([self.x[2], self.x[3]])

    def to_output(self) -> TrackOutput:
        return TrackOutput(
            track_id=self.track_id,
            color=self.color,
            shape=self.shape,
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            coasting=self.coast > 0,
            detection=self.last_det,
        )


class MultiObjectTracker:
    """按类别分组的多目标跟踪器。"""

    def __init__(self, allow_multi: bool = True):
        self.allow_multi = allow_multi
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def reset(self):
        self._tracks.clear()
        self._next_id = 1

    def drop_category(self, color: str | None, shape: str) -> None:
        dead = [tid for tid, tr in self._tracks.items()
                if (tr.color, tr.shape) == (color, shape)]
        for tid in dead:
            del self._tracks[tid]

    def drop_track(self, track_id: int) -> None:
        self._tracks.pop(track_id, None)

    def track_ids(self) -> list[int]:
        return list(self._tracks.keys())

    def update(self, detections: list[Detection]) -> list[TrackOutput]:
        by_cat: dict[tuple, list[Detection]] = {}
        for d in detections:
            by_cat.setdefault(_category(d), []).append(d)

        active = {tid: tr for tid, tr in self._tracks.items() if not tr.suspended}
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        for cat, dets in by_cat.items():
            cat_tracks = [(tid, tr) for tid, tr in active.items()
                          if (tr.color, tr.shape) == cat]
            if not dets:
                for tid, tr in cat_tracks:
                    tr.predict()
                    tr.coast += 1
                continue
            if not cat_tracks:
                for d in dets:
                    self._spawn(d)
                continue
            for tid, tr in cat_tracks:
                tr.predict()

            n_t, n_d = len(cat_tracks), len(dets)
            cost = np.full((n_t, n_d), BIG_COST)
            for i, (_, tr) in enumerate(cat_tracks):
                for j, d in enumerate(dets):
                    dist = float(np.linalg.norm(tr.position[:2] - d.position[:2]))
                    if dist <= GATE_M:
                        cost[i, j] = dist
            row, col = linear_sum_assignment(cost)
            used_t, used_d = set(), set()
            for i, j in zip(row, col):
                if cost[i, j] >= BIG_COST:
                    continue
                tid, tr = cat_tracks[i]
                d = dets[j]
                tr.absorb_detection(d)
                matched_tracks.add(tid)
                matched_dets.add(id(d))
                used_t.add(i)
                used_d.add(j)
            for i, (tid, tr) in enumerate(cat_tracks):
                if i not in used_t:
                    tr.coast += 1
            for j, d in enumerate(dets):
                if j not in used_d:
                    self._spawn(d)

        # 无检测的类别 track 也要 predict+coast
        for tid, tr in list(self._tracks.items()):
            if tr.suspended:
                continue
            cat = (tr.color, tr.shape)
            if cat not in by_cat:
                tr.predict()
                tr.coast += 1

        dead = [tid for tid, tr in self._tracks.items()
                if not tr.suspended and tr.coast > MAX_COAST]
        for tid in dead:
            del self._tracks[tid]

        return [tr.to_output() for tr in self._tracks.values() if not tr.suspended]

    def _spawn(self, d: Detection):
        cat = _category(d)
        if not self.allow_multi:
            for tr in self._tracks.values():
                if (tr.color, tr.shape) == cat:
                    tr.absorb_detection(d)
                    return
        tid = self._next_id
        self._next_id += 1
        x = np.array([d.position[0], d.position[1], 0.0, 0.0])
        P = np.diag([0.01, 0.01, 0.1, 0.1]).astype(np.float64)
        self._tracks[tid] = _Track(
            track_id=tid, color=d.color, shape=d.shape,
            x=x, P=P, z=float(d.position[2]), last_det=d,
        )
