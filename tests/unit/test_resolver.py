"""歧义解析器单元测试：纯逻辑，不依赖 LLM 和仿真。"""

import numpy as np

from lingxi.agent.schemas import ObjectQuery, TargetQuery
from lingxi.dialogue.resolver import ResolutionStatus, resolve_object, resolve_target
from lingxi.scene.world_model import build_snapshot
from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT


def _snapshot(grasped_id=None):
    pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
    pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
    return build_snapshot(pos, grasped_id=grasped_id)


class TestResolveObject:
    def test_red_is_ambiguous(self):
        # 主演示核心：两个红色物体必须触发询问
        res = resolve_object(ObjectQuery(color="red"), _snapshot())
        assert res.status == ResolutionStatus.AMBIGUOUS
        assert {c["id"] for c in res.candidates} == {"red_cube_01", "red_cylinder_01"}

    def test_red_cube_is_unique(self):
        res = resolve_object(ObjectQuery(color="red", shape="cube"), _snapshot())
        assert res.status == ResolutionStatus.RESOLVED
        assert res.matched_id == "red_cube_01"

    def test_green_not_found(self):
        # Schema 层就限制了枚举，这里用形状测 NOT_FOUND 路径
        res = resolve_object(ObjectQuery(color="blue", shape="cylinder"), _snapshot())
        assert res.status == ResolutionStatus.NOT_FOUND

    def test_no_conditions_matches_all(self):
        res = resolve_object(ObjectQuery(), _snapshot())
        assert res.status == ResolutionStatus.AMBIGUOUS
        from lingxi.scene.catalog import DESK_OBJECTS
        n = sum(1 for m in DESK_OBJECTS.values() if "pickable" in m["affordances"])
        assert len(res.candidates) == n

    def test_grasped_object_excluded(self):
        res = resolve_object(ObjectQuery(color="red"), _snapshot(grasped_id="red_cylinder_01"))
        assert res.status == ResolutionStatus.RESOLVED
        assert res.matched_id == "red_cube_01"

    def test_by_explicit_id(self):
        res = resolve_object(ObjectQuery(object_id="blue_cube_01"), _snapshot())
        assert res.status == ResolutionStatus.RESOLVED


class TestResolveTarget:
    def test_left_bin(self):
        res = resolve_target(TargetQuery(position_hint="left"), _snapshot())
        assert res.status == ResolutionStatus.RESOLVED
        assert res.matched_id == "left_bin_01"

    def test_by_color(self):
        res = resolve_target(TargetQuery(color="yellow"), _snapshot())
        assert res.matched_id == "right_bin_01"

    def test_unspecified_is_ambiguous(self):
        res = resolve_target(TargetQuery(), _snapshot())
        assert res.status == ResolutionStatus.AMBIGUOUS


class TestOnTableFilter:
    """状态条件：'桌上剩下的/最后一个' vs '盒子里的'。"""

    def _late_game_snapshot(self):
        # 用户实测场景：红方块在左盒、蓝方块在右盒、圆柱还在桌上
        import numpy as np
        from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT
        from lingxi.scene.world_model import build_snapshot
        pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
        pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
        pos["red_cube_01"] = pos["left_bin_01"] + np.array([0, 0, 0.03])
        pos["blue_cube_01"] = pos["right_bin_01"] + np.array([0, 0, 0.03])
        return build_snapshot(pos)

    def test_on_table_true_matches_only_remaining(self):
        # 桌面新增玻璃杯后，"桌上剩下的"= 圆柱 + 杯子（歧义 → 应询问）
        res = resolve_object(ObjectQuery(on_table=True), self._late_game_snapshot())
        assert res.status == ResolutionStatus.AMBIGUOUS
        assert {"red_cylinder_01", "cup_01"} <= {c["id"] for c in res.candidates}

    def test_on_table_false_matches_binned(self):
        res = resolve_object(ObjectQuery(on_table=False), self._late_game_snapshot())
        assert res.status == ResolutionStatus.AMBIGUOUS
        assert {c["id"] for c in res.candidates} == {"red_cube_01", "blue_cube_01"}

    def test_grasped_object_resolves_first(self):
        """拿起蓝方块后说"放到左边盒子"：夹爪中的匹配对象应直接命中
        （2026-07-17 用户实测：曾被 grasped 过滤判为找不到）。"""
        import numpy as np
        from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT
        from lingxi.scene.world_model import build_snapshot
        pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
        pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
        snap = build_snapshot(pos, grasped_id="blue_cube_01")
        res = resolve_object(ObjectQuery(color="blue", shape="cube"), snap,
                             prefer_grasped=True)
        assert res.status == ResolutionStatus.RESOLVED
        assert res.matched_id == "blue_cube_01"
