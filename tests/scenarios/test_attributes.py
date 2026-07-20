"""属性系统仿真验收：轻放模式真实执行 + 冲突拒绝（2026-07-18）。"""

from __future__ import annotations

import pytest

from lingxi.agent.planner import PlanError, make_plan
from lingxi.agent.schemas import ActionType
from lingxi.dialogue.manager import TaskGoal
from lingxi.scene.registry import build_scene
from lingxi.skills.core import SKILL_REGISTRY

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def desk():
    spec, env, session = build_scene("desk", seed=42)
    session.capture_every = 10**9
    yield spec, env, session
    env.close()


@pytest.fixture(autouse=True)
def _reset_desk(desk):
    _, env, session = desk
    env.reset(seed=42)
    session.sync_after_reset()
    session.settle(60)
    yield


def test_cup_gentle_place_in_executes(desk):
    """玻璃杯（预置易碎）放入盒子：轻放计划展开且真实执行成功。"""
    _, env, session = desk
    plan = make_plan(TaskGoal(ActionType.PLACE_IN, "cup_01", "left_bin_01"),
                     session.world.snapshot())
    assert plan.steps[1].args["gentle"] is True
    for step in plan.steps:
        r = SKILL_REGISTRY[step.skill]["fn"](session, **step.args)
        assert r.success, f"{step.skill} 失败: {r.message}"
    assert session.world.containment("cup_01") == "left_bin_01"


def test_stack_on_cup_rejected_in_scene(desk):
    _, env, session = desk
    with pytest.raises(PlanError, match="易碎"):
        make_plan(TaskGoal(ActionType.PLACE_ON, "apple_01", "cup_01"),
                  session.world.snapshot())


def test_take_out_to_table_executes(desk):
    """用户实测原话补能力："把左边盒子里的苹果拿出来放到桌上"。"""
    _, env, session = desk
    for goal in (TaskGoal(ActionType.PLACE_IN, "apple_01", "left_bin_01"),
                 TaskGoal(ActionType.PLACE_ON_TABLE, "apple_01", None)):
        plan = make_plan(goal, session.world.snapshot())
        for step in plan.steps:
            r = SKILL_REGISTRY[step.skill]["fn"](session, **step.args)
            assert r.success, f"{step.skill} 失败: {r.message}"
    assert session.world.containment("apple_01") is None
