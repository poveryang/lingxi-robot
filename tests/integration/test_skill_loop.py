"""阶段 B 闭环集成测试（需要 GPU 渲染，标记 slow）。

运行：uv run pytest tests/integration -m slow -q
"""

import gymnasium as gym
import pytest

import lingxi.simulation.desk_scene  # noqa: F401
from lingxi.execution.session import RobotSession
from lingxi.skills.core import pick, place_in, verify
from lingxi.skills.base import SkillErrorCode

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def env():
    env = gym.make(
        "DeskCollaboration-v1",
        obs_mode="none", control_mode="pd_joint_pos", render_mode="rgb_array",
        reward_mode="none", sim_backend="physx_cpu",
    )
    yield env
    env.close()


@pytest.fixture()
def session(env):
    env.reset(seed=42)
    return RobotSession(env, capture_every=10**9)


def test_full_loop(session):
    assert pick(session, "red_cube_01").success
    assert place_in(session, "red_cube_01", "left_bin_01").success
    r = verify(session, "object_inside_target", "red_cube_01", "left_bin_01")
    assert r.success


def test_pick_unknown_object_rejected(session):
    r = pick(session, "green_ball_99")
    assert not r.success and r.error_code == SkillErrorCode.PRECONDITION_FAILED


def test_pick_container_rejected(session):
    r = pick(session, "left_bin_01")
    assert not r.success and r.error_code == SkillErrorCode.PRECONDITION_FAILED


def test_place_without_grasp_rejected(session):
    r = place_in(session, "red_cube_01", "left_bin_01")
    assert not r.success and r.error_code == SkillErrorCode.PRECONDITION_FAILED


def test_verify_reports_actual_location(session):
    r = verify(session, "object_inside_target", "red_cube_01", "left_bin_01")
    assert not r.success and r.error_code == SkillErrorCode.VERIFY_FAILED
    assert verify(session, "gripper_empty").success
