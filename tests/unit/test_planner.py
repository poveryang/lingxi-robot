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
        goal = TaskGoal(ActionType.PLACE_IN, "red_cube_01", "left_bin_01")
        plan = make_plan(goal, _snapshot())
        assert [s.skill for s in plan.steps] == ["pick", "place_in", "verify"]
        assert plan.steps[1].args["target_id"] == "left_bin_01"
        assert "红色方块" in plan.explanation and "灰色盒子" in plan.explanation
        assert plan.pickup_xy == tuple(OBJECT_LAYOUT["red_cube_01"])

    def test_pick_only(self):
        plan = make_plan(TaskGoal(ActionType.PICK, "blue_cube_01"), _snapshot())
        assert [s.skill for s in plan.steps] == ["pick"]

    def test_unknown_object_rejected(self):
        with pytest.raises(PlanError):
            make_plan(TaskGoal(ActionType.PLACE_IN, "green_ball_01", "left_bin_01"), _snapshot())

    def test_already_inside_rejected(self):
        snap = _snapshot()
        pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
        pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
        pos["red_cube_01"] = pos["left_bin_01"] + np.array([0, 0, 0.03])
        snap = build_snapshot(pos)
        with pytest.raises(PlanError, match="已经在"):
            make_plan(TaskGoal(ActionType.PLACE_IN, "red_cube_01", "left_bin_01"), snap)

    def test_grasped_object_rejected(self):
        with pytest.raises(PlanError, match="夹爪"):
            make_plan(TaskGoal(ActionType.PICK, "red_cube_01"),
                      _snapshot(grasped_id="red_cube_01"))


class TestValidate:
    def test_unregistered_skill(self):
        with pytest.raises(PlanError, match="未注册"):
            validate_plan([PlanStep("fly", {})], _snapshot())

    def test_nonexistent_reference(self):
        with pytest.raises(PlanError, match="不存在"):
            validate_plan([PlanStep("pick", {"object_id": "ghost_01"})], _snapshot())


class TestPatch:
    def test_patch_remaining_target(self):
        goal = TaskGoal(ActionType.PLACE_IN, "red_cube_01", "left_bin_01")
        plan = make_plan(goal, _snapshot())
        remaining = plan.steps[1:]  # pick 已完成
        patched = patch_plan_target(plan, remaining, "right_bin_01", _snapshot())
        assert patched[0].args["target_id"] == "right_bin_01"
        assert patched[1].args["target_id"] == "right_bin_01"
        assert plan.goal.target_id == "right_bin_01"


class TestPlaceOnNextToPlans:
    def test_place_on_expands(self):
        goal = TaskGoal(ActionType.PLACE_ON, "blue_cube_01", "red_cube_01")
        plan = make_plan(goal, _snapshot())
        assert [s.skill for s in plan.steps] == ["pick", "place_on", "verify"]
        assert plan.steps[2].args["condition"] == "object_on_target"
        assert "上面" in plan.explanation

    def test_place_on_unstackable_rejected(self):
        # 圆柱不可叠放（affordances 无 stackable）
        goal = TaskGoal(ActionType.PLACE_ON, "blue_cube_01", "red_cylinder_01")
        with pytest.raises(PlanError, match="叠放"):
            make_plan(goal, _snapshot())

    def test_place_on_self_rejected(self):
        goal = TaskGoal(ActionType.PLACE_ON, "blue_cube_01", "blue_cube_01")
        with pytest.raises(PlanError, match="同一个"):
            make_plan(goal, _snapshot())

    def test_place_next_to_expands(self):
        goal = TaskGoal(ActionType.PLACE_NEXT_TO, "red_cylinder_01", "blue_cube_01")
        plan = make_plan(goal, _snapshot())
        assert [s.skill for s in plan.steps] == ["pick", "place_next_to", "verify"]
        assert plan.steps[2].args["condition"] == "object_next_to_target"


class TestGraspedObject:
    def test_place_in_grasped_object_allowed(self):
        """"拿起X"后"放进Y"：已持有对象的 place 计划应正常展开
        （2026-07-17 用户实测曾被"已在夹爪中"误拦）。"""
        goal = TaskGoal(ActionType.PLACE_IN, "blue_cube_01", "left_bin_01")
        plan = make_plan(goal, _snapshot(grasped_id="blue_cube_01"))
        assert [s.skill for s in plan.steps] == ["pick", "place_in", "verify"]

    def test_pick_grasped_object_rejected(self):
        with pytest.raises(PlanError, match="夹爪中"):
            make_plan(TaskGoal(ActionType.PICK, "blue_cube_01"),
                      _snapshot(grasped_id="blue_cube_01"))


class TestAttributeRules:
    """属性驱动的确定性冲突规则（2026-07-18 属性系统）。"""

    def test_place_on_fragile_rejected_with_alternative(self):
        goal = TaskGoal(ActionType.PLACE_ON, "red_cube_01", "cup_01")
        with pytest.raises(PlanError, match="易碎"):
            make_plan(goal, _snapshot())

    def test_heavy_object_place_on_rejected(self):
        goal = TaskGoal(ActionType.PLACE_ON, "red_cylinder_01", "red_cube_01")
        with pytest.raises(PlanError, match="重"):
            make_plan(goal, _snapshot())

    def test_fragile_place_in_gets_gentle(self):
        plan = make_plan(TaskGoal(ActionType.PLACE_IN, "cup_01", "left_bin_01"),
                         _snapshot())
        assert plan.steps[1].args["gentle"] is True
        assert "轻拿轻放" in plan.explanation

    def test_taught_fragile_takes_effect(self):
        """对话教的属性立即影响规划（蓝方块教成易碎后拒绝叠放）。"""
        from lingxi.scene.catalog import clear_taught_attributes, teach_attributes
        try:
            teach_attributes("blue_cube_01", {"fragile": True})
            with pytest.raises(PlanError, match="易碎"):
                make_plan(TaskGoal(ActionType.PLACE_ON, "red_cube_01", "blue_cube_01"),
                          _snapshot())
            plan = make_plan(TaskGoal(ActionType.PLACE_IN, "blue_cube_01", "left_bin_01"),
                             _snapshot())
            assert plan.steps[1].args["gentle"] is True
        finally:
            clear_taught_attributes()

    def test_material_glass_implies_fragile(self):
        from lingxi.scene.catalog import clear_taught_attributes, teach_attributes
        try:
            merged = teach_attributes("red_cube_01", {"material": "glass"})
            assert merged["fragile"] is True
        finally:
            clear_taught_attributes()
