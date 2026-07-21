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


def test_real_can_place_in_executes_with_runtime_mass(desk):
    """真实质量罐头沿现有实体位姿抓取路线进入盒子。"""
    _, env, session = desk
    physics = env.unwrapped.runtime_physics["safe_can_01"]
    assert physics["actor_mass_kg"] == pytest.approx(0.4085278809)
    assert physics["physx_component_mass_kg"] == pytest.approx(0.4085278809)
    plan = make_plan(TaskGoal(ActionType.PLACE_IN, "safe_can_01", "left_bin_01"),
                     session.world.snapshot())
    for step in plan.steps:
        r = SKILL_REGISTRY[step.skill]["fn"](session, **step.args)
        assert r.success, f"{step.skill} 失败: {r.message}"
    assert session.world.containment("safe_can_01") == "left_bin_01"


def test_heavy_can_on_fragile_plate_rejected_before_motion(desk):
    _, env, session = desk
    before_steps = session.total_steps
    with pytest.raises(PlanError, match=r"0\.408528kg.*0\.30kg"):
        make_plan(TaskGoal(ActionType.PLACE_ON, "safe_can_01", "plate_01"),
                  session.world.snapshot())
    assert session.total_steps == before_steps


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
