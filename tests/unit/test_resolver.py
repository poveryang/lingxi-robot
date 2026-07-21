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
    def test_red_is_ambiguous_pair(self):
        # 红色歧义对 = 苹果 + 果冻盒（主演示："把红色的东西…"→ 主动询问）
        res = resolve_object(ObjectQuery(color="red"), _snapshot())
        assert res.status == ResolutionStatus.AMBIGUOUS
        assert {c["id"] for c in res.candidates} == {"apple_01", "gelatin_box_01"}

    def test_yellow_banana_is_unique(self):
        res = resolve_object(ObjectQuery(color="yellow"), _snapshot())
        assert res.status == ResolutionStatus.RESOLVED
        assert res.matched_id == "banana_01"

    def test_blue_not_found(self):
        res = resolve_object(ObjectQuery(color="blue"), _snapshot())
        assert res.status == ResolutionStatus.NOT_FOUND

    def test_no_conditions_matches_all(self):
        res = resolve_object(ObjectQuery(), _snapshot())
        assert res.status == ResolutionStatus.AMBIGUOUS
        assert len(res.candidates) == 4  # plate 不可抓，不属于 object query

    def test_grasped_object_excluded(self):
        # 苹果在夹爪中 → 红色查询（pick 语义）唯一命中果冻盒
        res = resolve_object(ObjectQuery(color="red"), _snapshot(grasped_id="apple_01"))
        assert res.status == ResolutionStatus.RESOLVED
        assert res.matched_id == "gelatin_box_01"

    def test_by_explicit_id(self):
        res = resolve_object(ObjectQuery(object_id="banana_01"), _snapshot())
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
    def _late_game_snapshot(self):
        pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
        pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
        pos["apple_01"] = pos["left_bin_01"] + np.array([0, 0, 0.03])
        pos["banana_01"] = pos["right_bin_01"] + np.array([0, 0, 0.03])
        return build_snapshot(pos)

    def test_on_table_true_matches_only_remaining(self):
        res = resolve_object(ObjectQuery(on_table=True), self._late_game_snapshot())
        assert res.status == ResolutionStatus.AMBIGUOUS
        ids = {c["id"] for c in res.candidates}
        assert "apple_01" not in ids and "banana_01" not in ids
        assert {"gelatin_box_01", "safe_can_01"} <= ids
        assert "plate_01" not in ids

    def test_on_table_false_matches_binned(self):
        res = resolve_object(ObjectQuery(on_table=False), self._late_game_snapshot())
        assert res.status == ResolutionStatus.AMBIGUOUS
        assert {c["id"] for c in res.candidates} == {"apple_01", "banana_01"}

    def test_grasped_object_resolves_first(self):
        pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
        pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
        snap = build_snapshot(pos, grasped_id="banana_01")
        res = resolve_object(ObjectQuery(color="yellow"), snap, prefer_grasped=True)
        assert res.status == ResolutionStatus.RESOLVED
        assert res.matched_id == "banana_01"
