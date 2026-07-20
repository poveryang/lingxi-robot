"""阶段 F 验收：传送带场景 + 常驻指令持续分拣。"""

from __future__ import annotations

import time

import pytest

from lingxi.agent.schemas import ActionType, ObjectQuery, StandingRule
from lingxi.execution.orchestrator import Orchestrator, RobotState
from lingxi.scene.registry import SCENES, build_scene
from lingxi.simulation.conveyor_scene import (
    BELT_X_CENTER, LATERAL_SCATTER, QUEUE_GAP, SPAWN_Y, STATION_Y,
)

pytestmark = pytest.mark.slow


def wait_until(pred, timeout=120.0, interval=0.2):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return False


@pytest.fixture(scope="module")
def conveyor(tmp_path_factory):
    from lingxi.obs import JsonlLogger

    tmp_path = tmp_path_factory.mktemp("stage_f")
    spec, env, session = build_scene("conveyor", seed=42)
    session.capture_every = 10**9  # 测试不录像
    events = []
    orch = Orchestrator(session, on_event=events.append,
                        logger=JsonlLogger(tmp_path / "exec.jsonl"),
                        continuous=True)   # 生产同款：监控线程常开
    yield env, session, orch, events
    orch.cancel()
    orch.wait(90)
    orch.close()   # 常开线程必须停稳后才能关环境
    env.close()


@pytest.fixture(autouse=True)
def _reset_conveyor_between(conveyor):
    env, session, orch, events = conveyor
    orch.cancel()
    orch.wait(90)
    env.reset(seed=42)
    session.sync_after_reset()
    events.clear()
    yield


class TestConveyorScene:
    def test_belt_runs_before_any_rule(self, conveyor):
        """产线常开：没有任何对话/规则，常开监控线程也应推动皮带送料。"""
        env, session, orch, events = conveyor
        base = env.unwrapped
        assert orch.state == RobotState.IDLE and not orch.standing_rules
        assert wait_until(lambda: base.parts_spawned() >= 2, timeout=120), \
            "空闲状态下零件应自动入场（常开线程步进世界）"
        y0 = float(base.objects["part_padlock_01"].pose.sp.p[1])
        assert wait_until(
            lambda: float(base.objects["part_padlock_01"].pose.sp.p[1]) > y0 + 0.03,
            timeout=60), "皮带应持续输送零件前进"

    def test_parts_spawn_and_queue(self, conveyor):
        env, session, orch, events = conveyor
        base = env.unwrapped
        # 常开线程自行步进世界（主线程严禁 settle，避免并发 env.step），等队首到工位
        ok = wait_until(
            lambda: base.parts_spawned() >= 4
            and abs(float(base.objects["part_padlock_01"].pose.sp.p[1]) - STATION_Y) < 0.02,
            timeout=180)
        assert ok, "队首零件应抵达检测工位且后续零件持续入场"
        p1 = base.objects["part_padlock_01"].pose.sp.p
        assert abs(p1[0] - BELT_X_CENTER) <= LATERAL_SCATTER + 0.02, \
            "零件应落在带宽内（x 向允许散布）"
        p2 = base.objects["part_foam_brick_01"].pose.sp.p
        assert p2[1] < p1[1] - QUEUE_GAP / 2, "后车应与前车保持间距"


class TestStandingRule:
    def test_continuous_sorting(self, conveyor):
        env, session, orch, events = conveyor
        rule = StandingRule(action=ActionType.PLACE_IN,
                            object_query=ObjectQuery(category="padlock"),
                            target_id="defect_bin_01",
                            description="挂锁 → 废料盒",
                            zone=SCENES["conveyor"].pickup_zone)
        assert orch.start_standing(rule)
        assert orch.state in (RobotState.MONITORING, RobotState.EXECUTING)

        ok = wait_until(
            lambda: session.world.containment("part_padlock_01") == "defect_bin_01"
            and session.world.containment("part_padlock_02") == "defect_bin_01",
            timeout=180)
        assert ok, "两个挂锁应被自动分拣进废料盒"
        assert session.world.containment("part_foam_brick_01") is None
        assert orch.cancel()
        assert wait_until(lambda: orch.state == RobotState.IDLE, timeout=60)
        assert any(e.kind == "standing_stopped" for e in events)
        assert any("发现" in e.message for e in events if e.kind == "say")

    def test_multi_rule_add_and_stop_single(self, conveyor):
        """多规则常驻：挂锁/泡棉块并行；停掉挂锁后泡棉块继续、挂锁放行。"""
        env, session, orch, events = conveyor
        zone = SCENES["conveyor"].pickup_zone
        red = StandingRule(action=ActionType.PLACE_IN,
                           object_query=ObjectQuery(category="padlock"),
                           target_id="defect_bin_01",
                           description="挂锁 → 废料盒", zone=zone)
        blue = StandingRule(action=ActionType.PLACE_IN,
                            object_query=ObjectQuery(category="foam_brick"),
                            target_id="good_bin_01",
                            description="泡棉块 → 成品盒", zone=zone)
        assert orch.start_standing(red)
        assert orch.start_standing(blue)
        assert len(orch.standing_rules) == 2

        ok = wait_until(
            lambda: session.world.containment("part_padlock_01") == "defect_bin_01"
            and session.world.containment("part_foam_brick_01") == "good_bin_01",
            timeout=240)
        assert ok, "两条规则应并行工作：挂锁入废料盒、泡棉块入成品盒"

        assert orch.stop_rule(ObjectQuery(category="padlock")) is not None
        assert len(orch.standing_rules) == 1
        n_events = len(events)
        ok = wait_until(
            lambda: session.world.containment("part_foam_brick_02") == "good_bin_01",
            timeout=240)
        assert ok, "停掉挂锁规则后泡棉块分拣应继续"
        assert wait_until(
            lambda: any("挂锁" in e.message and "放行" in e.message
                        for e in events[n_events:] if e.kind == "say"),
            timeout=240), "无规则认领的挂锁应在工位被放行"

        assert orch.cancel()
        assert wait_until(lambda: orch.state == RobotState.IDLE, timeout=60)
