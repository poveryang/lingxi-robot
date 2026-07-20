"""YOLO-seg 转换与布局采样单测（无仿真）。"""

from __future__ import annotations

import numpy as np

from lingxi.perception.dataset import (
    CLASS_NAMES,
    build_actor_seg_lookup,
    count_instances,
    mask_to_yolo_polygons,
    overlay_masks,
)
from lingxi.simulation.desk_scene import (
    SPAWN_MIN_SEP,
    SPAWN_XY_RANGE,
    _quat_mul_wxyz,
    _yaw_quat,
)
from lingxi.simulation.layout_sampling import obb_corners_xy, obbs_separated, sample_non_overlapping_xy


class _FakeActor:
    def __init__(self, name: str):
        self.name = name


def test_build_actor_seg_lookup_filters_bins_and_links():
    id_map = {
        1: _FakeActor("gelatin_box_01"),
        2: _FakeActor("left_bin_01"),
        3: _FakeActor("banana_01"),
        4: _FakeActor("panda_link7"),
    }
    lookup = build_actor_seg_lookup(id_map)
    assert lookup == {1: 0, 3: 1}


def test_mask_to_yolo_polygons_square():
    h, w = 100, 200
    seg = np.zeros((h, w), dtype=np.int32)
    seg[20:60, 40:120] = 7  # 40x80 矩形
    lines = mask_to_yolo_polygons(seg, {7: 0}, min_pixels=10)
    assert len(lines) == 1
    parts = lines[0].split()
    assert int(parts[0]) == 0
    coords = list(map(float, parts[1:]))
    assert len(coords) >= 6 and len(coords) % 2 == 0
    xs, ys = coords[0::2], coords[1::2]
    assert min(xs) >= 0 and max(xs) <= 1
    assert min(ys) >= 0 and max(ys) <= 1
    # 矩形应覆盖大约 x∈[0.2,0.6], y∈[0.2,0.6]
    assert min(xs) < 0.25 and max(xs) > 0.55
    assert min(ys) < 0.25 and max(ys) > 0.55


def test_mask_to_yolo_skips_tiny():
    seg = np.zeros((50, 50), dtype=np.int32)
    seg[10, 10] = 1
    assert mask_to_yolo_polygons(seg, {1: 2}, min_pixels=30) == []


def test_count_instances_and_overlay():
    lines = ["0 0.1 0.1 0.2 0.1 0.2 0.2", "1 0.5 0.5 0.6 0.5 0.6 0.6"]
    c = count_instances(lines)
    assert c["gelatin_box"] == 1 and c["banana"] == 1
    rgb = np.zeros((40, 40, 3), dtype=np.uint8)
    seg = np.zeros((40, 40), dtype=np.int32)
    seg[5:15, 5:15] = 1
    out = overlay_masks(rgb, seg, {1: 0})
    assert out.shape == rgb.shape
    assert out.sum() > 0
    assert len(CLASS_NAMES) == 5


def test_sample_non_overlapping_xy():
    rng = np.random.default_rng(0)
    half_ext = [(0.04, 0.04)] * 3
    pts, yaws = sample_non_overlapping_xy(
        3, rng, SPAWN_XY_RANGE, half_ext, min_sep=0.03)
    assert pts.shape == (3, 2)
    assert yaws.shape == (3,)
    corners = [
        obb_corners_xy(pts[i], half_ext[i][0], half_ext[i][1], float(yaws[i]))
        for i in range(3)
    ]
    for i in range(3):
        for j in range(i + 1, 3):
            assert obbs_separated(corners[i], corners[j], 0.03)


def test_yaw_quat_unit():
    q = _yaw_quat(np.pi / 2)
    assert abs(np.linalg.norm(q) - 1.0) < 1e-6
    q2 = _quat_mul_wxyz(q, _yaw_quat(np.pi / 2))
    assert abs(np.linalg.norm(q2) - 1.0) < 1e-6
