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
