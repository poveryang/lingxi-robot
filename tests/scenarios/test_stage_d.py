"""阶段 D 验收：观察—沟通—规划—行动—反馈闭环 + 中断 + 失败恢复。

标记 slow（启动仿真）；主演示用例另需 LLM 缓存（阶段 C 已填充，离线可跑）。
"""

from __future__ import annotations

import time

import gymnasium as gym
import numpy as np
import pytest

import lingxi.simulation.desk_scene  # noqa: F401
from lingxi.agent.planner import make_plan
from lingxi.agent.schemas import ActionType
from lingxi.dialogue.manager import DialogueManager, TaskGoal
from lingxi.execution.orchestrator import Orchestrator, RobotState
from lingxi.execution.session import RobotSession

pytestmark = pytest.mark.slow


def wait_until(pred, timeout=60.0, interval=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return False


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    from lingxi.obs import JsonlLogger

    tmp_path = tmp_path_factory.mktemp("stage_d")
    env = gym.make("DeskCollaboration-v1", obs_mode="none", control_mode="pd_joint_pos",
                   render_mode="rgb_array", reward_mode="none", sim_backend="physx_cpu")
    env.reset(seed=42)
    session = RobotSession(env, capture_every=10**9)  # 测试不录像
    events = []
    # 挂真实日志器：日志路径的崩溃（曾发生 kind 撞名 TypeError）必须被测试穿透
    orch = Orchestrator(session, on_event=events.append,
                        logger=JsonlLogger(tmp_path / "exec.jsonl"))
    yield env, session, orch, events
    orch.cancel()
    orch.wait(60)
    env.close()


@pytest.fixture(autouse=True)
def _reset_desk_between(rig):
    env, session, orch, events = rig
    orch.cancel()
    orch.wait(60)
    env.reset(seed=42)
    session.sync_after_reset()
    session.fault_queue.clear()
    events.clear()
    yield


def _grasped(orch):
    return any(e["state"]["grasped"] for e in orch.snapshot())


class TestMainDemoE2E:
    """主演示：语言 → 澄清 → 计划 → 执行 → 验证（需 LLM 缓存或 API）。"""

    @pytest.mark.llm
    def test_full_loop(self, rig):
        env, session, orch, events = rig
        dm = DialogueManager()
        snap = orch.snapshot()
        turn1 = dm.handle("把东西放进左边盒子。", snap)
        assert turn1.goal is None and "哪一个" in turn1.reply
        turn2 = dm.handle("苹果。", snap)
        assert turn2.goal is not None

        plan = make_plan(turn2.goal, snap)
        assert "苹果" in plan.explanation
        assert orch.submit(plan)
        orch.wait(120)
        assert session.world.containment("apple_01") == "left_bin_01"
        kinds = [e.kind for e in events]
        assert "plan_started" in kinds and "plan_done" in kinds
        assert kinds.count("step_started") >= 3  # pick / place_in / verify 各有播报


class TestCancelMidExecution:
    def test_cancel_places_object_back(self, rig):
        env, session, orch, events = rig
        plan = make_plan(TaskGoal(ActionType.PLACE_IN, "banana_01", "right_bin_01"),
                         orch.snapshot())
        assert orch.submit(plan)
        assert wait_until(lambda: _grasped(orch)), "等待抓起超时"
        assert orch.cancel()
        assert wait_until(lambda: orch.state == RobotState.IDLE, timeout=90)

        snap = orch.snapshot()
        obj = next(e for e in snap if e["id"] == "banana_01")
        assert not obj["state"]["grasped"], "取消后不应仍夹着物体"
        assert obj["state"]["inside"] is None, "取消后不应已放入容器"
        # 放回拾取位置附近（±4cm）
        assert abs(obj["state"]["position"][0] - plan.pickup_xy[0]) < 0.04
        assert abs(obj["state"]["position"][1] - plan.pickup_xy[1]) < 0.04
        assert any(e.kind == "plan_cancelled" for e in events)


class TestFailureRecovery:
    def test_grasp_miss_retry_narrated(self, rig):
        env, session, orch, events = rig
        session.inject_fault("grasp_miss")
        plan = make_plan(TaskGoal(ActionType.PLACE_IN, "apple_01", "left_bin_01"),
                         orch.snapshot())
        assert orch.submit(plan)
        orch.wait(180)
        assert session.world.containment("apple_01") == "left_bin_01", "重试后应最终成功"
        retry_events = [e for e in events if e.kind == "retry"]
        assert len(retry_events) == 1
        assert "没有成功" in retry_events[0].message  # 失败恢复演示台词


class TestPatchMidExecution:
    def test_change_target_while_carrying(self, rig):
        env, session, orch, events = rig
        plan = make_plan(TaskGoal(ActionType.PLACE_IN, "apple_01", "left_bin_01"),
                         orch.snapshot())
        assert orch.submit(plan)
        assert wait_until(lambda: _grasped(orch)), "等待抓起超时"
        assert orch.patch_target("right_bin_01")
        orch.wait(180)
        assert session.world.containment("apple_01") == "right_bin_01", \
            "改目标后应放入右边盒子"
        assert any(e.kind == "patched" for e in events)


class TestPauseResume:
    def test_pause_then_resume_completes(self, rig):
        env, session, orch, events = rig
        plan = make_plan(TaskGoal(ActionType.PLACE_IN, "banana_01", "left_bin_01"),
                         orch.snapshot())
        assert orch.submit(plan)
        assert wait_until(lambda: _grasped(orch)), "等待抓起超时"
        assert orch.pause()
        time.sleep(0.3)  # 等当前 sim 步走完、控制点生效
        steps_at_pause = session.total_steps
        time.sleep(1.0)
        assert session.total_steps - steps_at_pause <= 2, "暂停后不应继续步进"
        assert orch.resume()
        orch.wait(180)
        assert session.world.containment("banana_01") == "left_bin_01"


class TestPlanQueue:
    def test_two_plans_execute_sequentially(self, rig):
        env, session, orch, events = rig
        snap = orch.snapshot()
        p1 = make_plan(TaskGoal(ActionType.PLACE_IN, "apple_01", "right_bin_01"), snap)
        p2 = make_plan(TaskGoal(ActionType.PLACE_IN, "banana_01", "left_bin_01"), snap)
        assert orch.submit(p1)
        assert orch.submit(p2)  # 忙碌 → 排队
        orch.wait(300)
        assert session.world.containment("apple_01") == "right_bin_01"
        assert session.world.containment("banana_01") == "left_bin_01"
        kinds = [e.kind for e in events]
        assert kinds.count("plan_done") == 2
        assert "queued" in kinds

    def test_cancel_clears_queue(self, rig):
        env, session, orch, events = rig
        snap = orch.snapshot()
        p1 = make_plan(TaskGoal(ActionType.PLACE_IN, "apple_01", "right_bin_01"), snap)
        p2 = make_plan(TaskGoal(ActionType.PLACE_IN, "banana_01", "left_bin_01"), snap)
        orch.submit(p1)
        orch.submit(p2)
        assert wait_until(lambda: _grasped(orch)), "等待抓起超时"
        orch.cancel()
        assert wait_until(lambda: orch.state == RobotState.IDLE, timeout=90)
        # 第二个任务不应执行
        assert session.world.containment("banana_01") is None
        assert not any(e.kind == "plan_done" for e in events)


class TestResetWhileGrasping:
    """用户实测 bug：执行中重置场景后，快照仍显示物体在夹爪中（接触缓存陈旧）。"""

    def test_reset_clears_grasp_state(self, rig):
        env, session, orch, events = rig
        plan = make_plan(TaskGoal(ActionType.PLACE_IN, "apple_01", "left_bin_01"),
                         orch.snapshot())
        assert orch.submit(plan)
        assert wait_until(lambda: _grasped(orch)), "等待抓起超时"
        # UI 重置按钮的完整流程
        orch.cancel()
        orch.wait(60)
        env.reset(seed=42)
        session.sync_after_reset()
        orch.force_snapshot_refresh()

        snap = orch.snapshot()
        assert not any(e["state"]["grasped"] for e in snap), \
            "重置后不应有对象显示为已抓取"
        assert all(e["state"].get("inside") is None
                   for e in snap if "pickable" in e["affordances"]), \
            "重置后对象应回到桌面"


class TestPlaceOnNextToExecution:
    def test_place_on_executes(self, rig):
        env, session, orch, events = rig
        plan = make_plan(TaskGoal(ActionType.PLACE_ON, "banana_01", "apple_01"),
                         orch.snapshot())
        assert orch.submit(plan)
        orch.wait(180)
        assert session.world.is_object_on("banana_01", "apple_01"), \
            "香蕉应叠放在苹果上"
        assert any(e.kind == "plan_done" for e in events)

    def test_place_next_to_executes(self, rig):
        env, session, orch, events = rig
        plan = make_plan(TaskGoal(ActionType.PLACE_NEXT_TO, "gelatin_box_01", "banana_01"),
                         orch.snapshot())
        assert orch.submit(plan)
        orch.wait(180)
        assert session.world.is_object_next_to("gelatin_box_01", "banana_01"), \
            "果冻盒应在香蕉旁边"
        assert not session.world.grasped_id()
        assert any(e.kind == "plan_done" for e in events)


class TestSameBinTwice:
    """用户实测：两个物体先后放进同一个盒子（曾因中心占用导致验证误判 + 丢队列）。"""

    def test_two_objects_same_bin(self, rig):
        env, session, orch, events = rig
        snap = orch.snapshot()
        p1 = make_plan(TaskGoal(ActionType.PLACE_IN, "apple_01", "left_bin_01"), snap)
        p2 = make_plan(TaskGoal(ActionType.PLACE_IN, "safe_can_01", "left_bin_01"), snap)
        orch.submit(p1)
        orch.submit(p2)
        orch.wait(300)
        assert session.world.containment("apple_01") == "left_bin_01"
        assert session.world.containment("safe_can_01") == "left_bin_01", \
            "第二个物体也应判定为在盒内"
        assert [e.kind for e in events].count("plan_done") == 2


class TestQueueSurvivesFailure:
    def test_failed_task_does_not_drop_queue(self, rig):
        env, session, orch, events = rig
        # 注入两次抓取失败：重试预算耗尽 → 任务1失败；任务2必须照常执行
        session.inject_fault("grasp_miss")
        session.inject_fault("grasp_miss")
        snap = orch.snapshot()
        p1 = make_plan(TaskGoal(ActionType.PLACE_IN, "apple_01", "left_bin_01"), snap)
        p2 = make_plan(TaskGoal(ActionType.PLACE_IN, "banana_01", "right_bin_01"), snap)
        orch.submit(p1)
        orch.submit(p2)
        orch.wait(300)
        kinds = [e.kind for e in events]
        assert "plan_failed" in kinds, "任务1应失败"
        assert session.world.containment("banana_01") == "right_bin_01", \
            "任务1失败不应丢弃任务2"
        assert any("继续执行后面的任务" in e.message for e in events if e.kind == "say")
