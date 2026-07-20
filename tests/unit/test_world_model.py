"""场景图纯函数的单元测试（不启动仿真）。"""

import numpy as np

from lingxi.scene.world_model import (
    BIN_TOP_Z,
    build_snapshot,
    containment_of,
    is_point_in_bin,
)
from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT


def _default_positions():
    pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
    pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
    return pos


class TestIsPointInBin:
    def test_center_inside(self):
        assert is_point_in_bin(np.array([0.0, 0.0, 0.02]), np.array([0.0, 0.0, 0.0]))

    def test_outside_xy(self):
        assert not is_point_in_bin(np.array([0.2, 0.0, 0.02]), np.array([0.0, 0.0, 0.0]))

    def test_hovering_above_is_not_inside(self):
        assert not is_point_in_bin(
            np.array([0.0, 0.0, BIN_TOP_Z + 0.1]), np.array([0.0, 0.0, 0.0]))


class TestContainment:
    def test_object_on_table_in_no_bin(self):
        pos = _default_positions()
        bins = {b: pos[b] for b in BIN_LAYOUT}
        assert containment_of(pos["apple_01"], bins) is None

    def test_object_in_left_bin(self):
        pos = _default_positions()
        bins = {b: pos[b] for b in BIN_LAYOUT}
        in_bin = pos["left_bin_01"] + np.array([0.01, -0.01, 0.03])
        assert containment_of(in_bin, bins) == "left_bin_01"


class TestSnapshot:
    def test_snapshot_shape_and_ids(self):
        snap = build_snapshot(_default_positions())
        ids = {e["id"] for e in snap}
        assert ids == set(OBJECT_LAYOUT) | set(BIN_LAYOUT)
        apple = next(e for e in snap if e["id"] == "apple_01")
        assert apple["attributes"]["color"] == "red"
        assert apple["state"]["inside"] is None

    def test_grasped_object_not_inside(self):
        pos = _default_positions()
        pos["apple_01"] = pos["left_bin_01"] + np.array([0, 0, 0.02])
        snap = build_snapshot(pos, grasped_id="apple_01")
        apple = next(e for e in snap if e["id"] == "apple_01")
        assert apple["state"]["grasped"] and apple["state"]["inside"] is None

    def test_object_placed_in_bin(self):
        pos = _default_positions()
        pos["banana_01"] = pos["right_bin_01"] + np.array([0.01, 0.0, 0.03])
        snap = build_snapshot(pos)
        banana = next(e for e in snap if e["id"] == "banana_01")
        assert banana["state"]["inside"] == "right_bin_01"

    def test_red_pair_objects(self):
        snap = build_snapshot(_default_positions())
        reds = {e["id"] for e in snap if e["attributes"]["color"] == "red"
                and "pickable" in e["affordances"]}
        assert reds == {"apple_01", "gelatin_box_01"}


class TestStackGeometry:
    def test_is_on_top(self):
        from lingxi.scene.world_model import is_on_top
        from lingxi.simulation.desk_scene import CUBE_HALF
        tgt = np.array([0.0, 0.0, CUBE_HALF])
        obj = np.array([0.005, -0.005, CUBE_HALF * 3])
        assert is_on_top(obj, tgt, CUBE_HALF, CUBE_HALF)

    def test_is_next_to(self):
        from lingxi.scene.world_model import is_next_to
        ref = np.array([0.0, 0.0, 0.02])
        assert is_next_to(np.array([0.0, 0.07, 0.02]), ref)
        assert not is_next_to(np.array([0.0, 0.30, 0.02]), ref)
