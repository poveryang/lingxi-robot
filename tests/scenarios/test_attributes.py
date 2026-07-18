"""属性系统仿真验收：轻放模式真实执行 + 冲突拒绝（2026-07-18）。"""

from __future__ import annotations

import pytest

from lingxi.agent.planner import PlanError, make_plan
from lingxi.agent.schemas import ActionType
from lingxi.dialogue.manager import TaskGoal
from lingxi.scene.registry import build_scene
from lingxi.skills.core import SKILL_REGISTRY

pytestmark = pytest.mark.slow


def test_cup_gentle_place_in_executes():
    """玻璃杯（预置易碎）放入盒子：轻放计划展开且真实执行成功。"""
    spec, env, session = build_scene("desk", seed=42)
    try:
        session.capture_every = 10**9
        session.settle(60)
        plan = make_plan(TaskGoal(ActionType.PLACE_IN, "cup_01", "left_bin_01"),
                         session.world.snapshot())
        assert plan.steps[1].args["gentle"] is True
        for step in plan.steps:
            r = SKILL_REGISTRY[step.skill]["fn"](session, **step.args)
            assert r.success, f"{step.skill} 失败: {r.message}"
        assert session.world.containment("cup_01") == "left_bin_01"
    finally:
        env.close()


def test_stack_on_cup_rejected_in_scene():
    spec, env, session = build_scene("desk", seed=42)
    try:
        session.settle(60)
        with pytest.raises(PlanError, match="易碎"):
            make_plan(TaskGoal(ActionType.PLACE_ON, "red_cube_01", "cup_01"),
                      session.world.snapshot())
    finally:
        env.close()


def test_take_out_to_table_executes():
    """用户实测原话补能力："把左边盒子里的红色圆柱拿出来放到桌上"。"""
    spec, env, session = build_scene("desk", seed=42)
    try:
        session.capture_every = 10**9
        session.settle(60)
        # 先放进盒子，再取出放回桌面
        for goal in (TaskGoal(ActionType.PLACE_IN, "red_cylinder_01", "left_bin_01"),
                     TaskGoal(ActionType.PLACE_ON_TABLE, "red_cylinder_01", None)):
            plan = make_plan(goal, session.world.snapshot())
            for step in plan.steps:
                r = SKILL_REGISTRY[step.skill]["fn"](session, **step.args)
                assert r.success, f"{step.skill} 失败: {r.message}"
        assert session.world.containment("red_cylinder_01") is None
    finally:
        env.close()
