"""计划器单元测试：模板展开 + 校验，不依赖 LLM 和仿真。"""

import numpy as np
import pytest

from lingxi.agent.planner import PlanError, PlanStep, make_plan, patch_plan_target, validate_plan
from lingxi.agent.schemas import ActionType
from lingxi.dialogue.manager import TaskGoal
from lingxi.scene.world_model import build_snapshot
from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT


def _snapshot(**kwargs):
    pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
    pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
    return build_snapshot(pos, **kwargs)


class TestMakePlan:
    def test_place_in_expands_to_three_steps(self):
        goal = TaskGoal(ActionType.PLACE_IN, "apple_01", "left_bin_01")
        plan = make_plan(goal, _snapshot())
        assert [s.skill for s in plan.steps] == ["pick", "place_in", "verify"]
        assert "苹果" in plan.explanation and "灰色盒子" in plan.explanation
        assert plan.pickup_xy == tuple(OBJECT_LAYOUT["apple_01"])

    def test_pick_only(self):
        plan = make_plan(TaskGoal(ActionType.PICK, "banana_01"), _snapshot())
        assert [s.skill for s in plan.steps] == ["pick"]

    def test_inspect_only_without_place(self):
        plan = make_plan(TaskGoal(ActionType.INSPECT, "banana_01"), _snapshot())
        assert [s.skill for s in plan.steps] == ["inspect"]
        assert all("place" not in s.skill for s in plan.steps)

    def test_unknown_object_rejected(self):
        with pytest.raises(PlanError):
            make_plan(TaskGoal(ActionType.PLACE_IN, "green_ball_01", "left_bin_01"), _snapshot())

    def test_already_inside_rejected(self):
        pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
        pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
        pos["apple_01"] = pos["left_bin_01"] + np.array([0, 0, 0.03])
        snap = build_snapshot(pos)
        with pytest.raises(PlanError, match="已经在"):
            make_plan(TaskGoal(ActionType.PLACE_IN, "apple_01", "left_bin_01"), snap)

    def test_grasped_object_rejected(self):
        with pytest.raises(PlanError, match="夹爪"):
            make_plan(TaskGoal(ActionType.PICK, "apple_01"),
                      _snapshot(grasped_id="apple_01"))


class TestValidate:
    def test_unregistered_skill(self):
        with pytest.raises(PlanError, match="未注册"):
            validate_plan([PlanStep("fly", {})], _snapshot())

    def test_nonexistent_reference(self):
        with pytest.raises(PlanError, match="不存在"):
            validate_plan([PlanStep("pick", {"object_id": "ghost_01"})], _snapshot())


class TestPatch:
    def test_patch_remaining_target(self):
        goal = TaskGoal(ActionType.PLACE_IN, "apple_01", "left_bin_01")
        plan = make_plan(goal, _snapshot())
        remaining = plan.steps[1:]
        patched = patch_plan_target(plan, remaining, "right_bin_01", _snapshot())
        assert patched[0].args["target_id"] == "right_bin_01"


class TestPlaceOnNextToPlans:
    def test_place_on_expands(self):
        goal = TaskGoal(ActionType.PLACE_ON, "banana_01", "apple_01")
        plan = make_plan(goal, _snapshot())
        assert [s.skill for s in plan.steps] == ["pick", "place_on", "verify"]
        assert "上面" in plan.explanation

    def test_place_on_unstackable_rejected(self):
        goal = TaskGoal(ActionType.PLACE_ON, "banana_01", "safe_can_01")
        with pytest.raises(PlanError):
            make_plan(goal, _snapshot())

    def test_place_on_self_rejected(self):
        goal = TaskGoal(ActionType.PLACE_ON, "banana_01", "banana_01")
        with pytest.raises(PlanError, match="同一个"):
            make_plan(goal, _snapshot())

    def test_place_next_to_expands(self):
        goal = TaskGoal(ActionType.PLACE_NEXT_TO, "gelatin_box_01", "banana_01")
        plan = make_plan(goal, _snapshot())
        assert [s.skill for s in plan.steps] == ["pick", "place_next_to", "verify"]


class TestGraspedObject:
    def test_place_in_grasped_object_allowed(self):
        goal = TaskGoal(ActionType.PLACE_IN, "banana_01", "left_bin_01")
        plan = make_plan(goal, _snapshot(grasped_id="banana_01"))
        assert [s.skill for s in plan.steps] == ["pick", "place_in", "verify"]

    def test_pick_grasped_object_rejected(self):
        with pytest.raises(PlanError, match="夹爪中"):
            make_plan(TaskGoal(ActionType.PICK, "banana_01"),
                      _snapshot(grasped_id="banana_01"))


class TestAttributeRules:
    def test_place_on_fragile_allows_light_object(self):
        """UI-SEM-01-R4：易碎/易破目标不再一律禁放，轻物可叠。"""
        goal = TaskGoal(ActionType.PLACE_ON, "apple_01", "plate_01")
        plan = make_plan(goal, _snapshot())
        assert [s.skill for s in plan.steps] == ["pick", "place_on", "verify"]

    def test_place_on_breakable_rejects_heavy(self):
        with pytest.raises(PlanError, match="易破"):
            make_plan(TaskGoal(ActionType.PLACE_ON, "safe_can_01", "gelatin_box_01"),
                      _snapshot())

    def test_real_mass_exceeds_plate_capacity_rejected_with_numbers(self):
        goal = TaskGoal(ActionType.PLACE_ON, "safe_can_01", "plate_01")
        with pytest.raises(
                PlanError, match=r"0\.408528kg.*0\.30kg.*旁边或盒子"):
            make_plan(goal, _snapshot())

    def test_taught_fragile_rejects_heavy_only(self):
        from lingxi.scene.catalog import clear_taught_attributes, teach_attributes
        try:
            teach_attributes("apple_01", {"fragile": True})
            with pytest.raises(PlanError, match="易碎"):
                make_plan(TaskGoal(ActionType.PLACE_ON, "safe_can_01", "apple_01"),
                          _snapshot())
            plan = make_plan(
                TaskGoal(ActionType.PLACE_ON, "gelatin_box_01", "apple_01"),
                _snapshot())
            assert [s.skill for s in plan.steps] == ["pick", "place_on", "verify"]
        finally:
            clear_taught_attributes()

    def test_material_glass_implies_fragile(self):
        from lingxi.scene.catalog import clear_taught_attributes, teach_attributes
        try:
            merged = teach_attributes("apple_01", {"material": "glass"})
            assert merged["fragile"] is True
        finally:
            clear_taught_attributes()