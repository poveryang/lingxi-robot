"""阶段 F 验收：传送带场景 + 常驻指令持续分拣。"""

from __future__ import annotations

import time

import pytest

from lingxi.agent.schemas import ActionType, ObjectQuery, StandingRule
from lingxi.execution.orchestrator import Orchestrator, RobotState
from lingxi.scene.registry import SCENES, build_scene
from lingxi.simulation.conveyor_scene import BELT_X_CENTER, QUEUE_GAP, SPAWN_Y, STATION_Y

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
        base = env.unwrapped
        # 空转：队首走完入场→工位行程，再多入场 3 个节拍
        session.settle(int((STATION_Y - SPAWN_Y) / base.belt_step) + base.spawn_every * 3)
        assert base.parts_spawned() >= 4
        p1 = base.objects["part_red_01"].pose.sp.p
        assert abs(p1[1] - STATION_Y) < 0.02 and abs(p1[0] - BELT_X_CENTER) < 0.02, \
            "队首零件应停在检测工位"
        p2 = base.objects["part_blue_01"].pose.sp.p
        assert p2[1] < p1[1] - QUEUE_GAP / 2, "后车应与前车保持间距"


class TestStandingRule:
    def test_continuous_sorting(self, conveyor):
        env, session, orch, events = conveyor
        rule = StandingRule(action=ActionType.PLACE_IN,
                            object_query=ObjectQuery(color="red"),
                            target_id="defect_bin_01",
                            description="红色零件 → 废料盒",
                            zone=SCENES["conveyor"].pickup_zone)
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

    def test_multi_rule_add_and_stop_single(self, conveyor):
        """多规则常驻：红蓝两条规则并行分拣；停掉红色后蓝色继续、红件放行。"""
        env, session, orch, events = conveyor
        zone = SCENES["conveyor"].pickup_zone
        red = StandingRule(action=ActionType.PLACE_IN,
                           object_query=ObjectQuery(color="red"),
                           target_id="defect_bin_01",
                           description="红色零件 → 废料盒", zone=zone)
        blue = StandingRule(action=ActionType.PLACE_IN,
                            object_query=ObjectQuery(color="blue"),
                            target_id="good_bin_01",
                            description="蓝色零件 → 成品盒", zone=zone)
        assert orch.start_standing(red)
        assert orch.start_standing(blue)   # 监控中热追加第二条规则
        assert len(orch.standing_rules) == 2

        ok = wait_until(
            lambda: session.world.containment("part_red_01") == "defect_bin_01"
            and session.world.containment("part_blue_01") == "good_bin_01",
            timeout=240)
        assert ok, "两条规则应并行工作：红入废料盒、蓝入成品盒"

        # 停掉红色这一条，蓝色规则继续
        assert orch.stop_rule(ObjectQuery(color="red")) is not None
        assert len(orch.standing_rules) == 1
        n_events = len(events)
        ok = wait_until(
            lambda: session.world.containment("part_blue_02") == "good_bin_01",
            timeout=240)
        assert ok, "停掉红色规则后蓝色分拣应继续"
        # 停止红色规则之后，红件应被放行而不是入盒
        assert wait_until(
            lambda: any("红色" in e.message and "放行" in e.message
                        for e in events[n_events:] if e.kind == "say"),
            timeout=240), "无规则认领的红件应在工位被放行"

        assert orch.cancel()
        assert wait_until(lambda: orch.state == RobotState.IDLE, timeout=60)
