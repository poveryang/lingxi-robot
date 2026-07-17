"""阶段 F 验收：传送带场景 + 常驻指令持续分拣。"""

from __future__ import annotations

import time

import pytest

from lingxi.agent.schemas import ActionType, ObjectQuery, StandingRule
from lingxi.execution.orchestrator import Orchestrator, RobotState
from lingxi.scene.registry import build_scene

pytestmark = pytest.mark.slow


def wait_until(pred, timeout=120.0, interval=0.2):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return False


@pytest.fixture()
def conveyor(tmp_path):
    from lingxi.obs import JsonlLogger

    spec, env, session = build_scene("conveyor", seed=42)
    session.capture_every = 10**9  # 测试不录像
    events = []
    orch = Orchestrator(session, on_event=events.append,
                        logger=JsonlLogger(tmp_path / "exec.jsonl"))
    yield env, session, orch, events
    orch.cancel()
    orch.wait(90)
    env.close()


class TestConveyorScene:
    def test_parts_spawn_and_queue(self, conveyor):
        env, session, orch, events = conveyor
        session.settle(500)
        base = env.unwrapped
        assert base.parts_spawned() >= 4
        p1 = base.objects["part_red_01"].pose.sp.p
        assert abs(p1[1] - 0.0) < 0.02 and abs(p1[0] - 0.10) < 0.02, \
            "队首零件应停在检测工位"
        p2 = base.objects["part_blue_01"].pose.sp.p
        assert p2[1] < p1[1] - 0.04, "后车应与前车保持间距"


class TestStandingRule:
    def test_continuous_sorting(self, conveyor):
        env, session, orch, events = conveyor
        rule = StandingRule(action=ActionType.PLACE_IN,
                            object_query=ObjectQuery(color="red"),
                            target_id="defect_bin_01",
                            description="红色零件 → 废料盒",
                            zone={"x_min": 0.02, "x_max": 0.18,
                                  "y_min": -0.17, "y_max": 0.05})
        assert orch.start_standing(rule)
        assert orch.state in (RobotState.MONITORING, RobotState.EXECUTING)

        ok = wait_until(
            lambda: session.world.containment("part_red_01") == "defect_bin_01"
            and session.world.containment("part_red_02") == "defect_bin_01",
            timeout=180)
        assert ok, "两个红色零件应被自动分拣进废料盒"
        # 蓝色零件不应被动过
        assert session.world.containment("part_blue_01") is None
        # 停止监控
        assert orch.cancel()
        assert wait_until(lambda: orch.state == RobotState.IDLE, timeout=60)
        assert any(e.kind == "standing_stopped" for e in events)
        assert any("发现" in e.message for e in events if e.kind == "say")
