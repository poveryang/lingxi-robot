"""desk / conveyor 共用的随机摆位：旋转 OBB 最小间距 + 交叠检测。"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def ycb_xy_half_extents(bbox: dict, scale: float = 1.0) -> tuple[float, float]:
    """YCB info_pick bbox → xy 半轴（局部系，未旋转）。"""
    mn = bbox["min"]
    mx = bbox["max"]
    hx = 0.5 * (mx[0] - mn[0]) * scale
    hy = 0.5 * (mx[1] - mn[1]) * scale
    return float(hx), float(hy)


def obb_corners_xy(center: np.ndarray, hx: float, hy: float, yaw: float) -> np.ndarray:
    """旋转矩形四角 (4,2)。"""
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.array([
        [-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy],
    ], dtype=np.float64)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + center[:2]


def _project(corners: np.ndarray, axis: np.ndarray) -> tuple[float, float]:
    dots = corners @ axis
    return float(dots.min()), float(dots.max())


def _interval_gap(a: tuple[float, float], b: tuple[float, float]) -> float:
    if a[1] < b[0]:
        return b[0] - a[1]
    if b[1] < a[0]:
        return a[0] - b[1]
    return 0.0


def obbs_separated(
    corners_a: np.ndarray,
    corners_b: np.ndarray,
    min_gap: float = 0.0,
) -> bool:
    """SAT：两 OBB 在 xy 上是否留够 min_gap。"""
    for corners in (corners_a, corners_b):
        for i in range(4):
            edge = corners[(i + 1) % 4] - corners[i]
            axis = np.array([-edge[1], edge[0]], dtype=np.float64)
            norm = np.linalg.norm(axis)
            if norm < 1e-9:
                continue
            axis /= norm
            ga = _project(corners_a, axis)
            gb = _project(corners_b, axis)
            if _interval_gap(ga, gb) < min_gap - 1e-9:
                return False
    return True


def sample_non_overlapping_xy(
    n: int,
    rng: np.random.Generator,
    xy_range: tuple[tuple[float, float], tuple[float, float]],
    half_extents: Sequence[tuple[float, float]],
    yaws: Sequence[float] | None = None,
    min_sep: float = 0.02,
    max_tries: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """按旋转 OBB 间距采样 n 个 (x,y)；返回 xy (n,2) 与 yaw (n,)."""
    if len(half_extents) != n:
        raise ValueError(f"half_extents 长度 {len(half_extents)} != n={n}")
    (x0, x1), (y0, y1) = xy_range
    yaws_arr = np.zeros(n, dtype=np.float64) if yaws is None else np.asarray(yaws, dtype=np.float64)
    pts = np.zeros((n, 2), dtype=np.float64)
    corners_list: list[np.ndarray] = []

    for i in range(n):
        hx, hy = half_extents[i]
        yaw = float(yaws_arr[i])
        placed = False
        for _ in range(max_tries):
            p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)], dtype=np.float64)
            if yaws is None:
                yaw = float(rng.uniform(0, 2 * math.pi))
                yaws_arr[i] = yaw
            c = obb_corners_xy(p, hx, hy, yaw)
            if all(obbs_separated(c, prev, min_sep) for prev in corners_list):
                pts[i] = p
                corners_list.append(c)
                placed = True
                break
        if not placed:
            grid_x = np.linspace(x0, x1, max(n * 8, 12))
            grid_y = np.linspace(y0, y1, max(n * 8, 12))
            grid_pts = [(float(gx), float(gy)) for gx in grid_x for gy in grid_y]
            rng.shuffle(grid_pts)
            for gx, gy in grid_pts:
                for _ in range(12):
                    p = np.array([gx, gy], dtype=np.float64)
                    yaw = float(rng.uniform(0, 2 * math.pi))
                    yaws_arr[i] = yaw
                    c = obb_corners_xy(p, hx, hy, yaw)
                    if all(obbs_separated(c, prev, min_sep) for prev in corners_list):
                        pts[i] = p
                        corners_list.append(c)
                        placed = True
                        break
                if placed:
                    break
        if not placed:
            raise RuntimeError(f"无法在 {max_tries} 次内为第 {i} 个物体找到无交叠摆位")
    return pts, yaws_arr


def poses_overlap(
    centers: Sequence[np.ndarray],
    half_extents: Sequence[tuple[float, float]],
    yaws: Sequence[float],
    min_gap: float = 0.0,
) -> bool:
    """摆位 / settle 后交叠检测（True=有交叠）。"""
    corners = [
        obb_corners_xy(np.asarray(c, dtype=np.float64), hx, hy, float(yaw))
        for c, (hx, hy), yaw in zip(centers, half_extents, yaws)
    ]
    for i in range(len(corners)):
        for j in range(i + 1, len(corners)):
            if not obbs_separated(corners[i], corners[j], min_gap):
                return True
    return False
