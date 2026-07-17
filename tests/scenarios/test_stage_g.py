"""阶段 G 验收：RGBD 感知场景图（HSV 分割 + 深度反投影，真值兜底）。"""

from __future__ import annotations

import time

import numpy as np
import pytest

from lingxi.agent.schemas import ActionType, ObjectQuery, StandingRule
from lingxi.execution.orchestrator import Orchestrator
from lingxi.perception.world import PerceivedWorldModel
from lingxi.scene.registry import SCENES, build_scene
from lingxi.scene.world_model import WorldModel

pytestmark = pytest.mark.slow


def wait_until(pred, timeout=240.0, interval=0.2):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return False


def test_desk_perception_accuracy_and_shape():
    """桌面：三个可抓物全部被感知定位，误差 <10mm（含红圆柱形状判别）。"""
    spec, env, session = build_scene("desk", seed=42)
    try:
        assert isinstance(session.world, PerceivedWorldModel)
        session.settle(60)
        truth = WorldModel(env).positions()
        perceived = session.world.positions()
        for oid in ("red_cube_01", "red_cylinder_01", "blue_cube_01"):
            err = np.linalg.norm(perceived[oid] - truth[oid]) * 1000
            assert err < 10, f"{oid} 感知误差 {err:.1f}mm 超限"
        assert session.world.viz_frame() is not None   # UI 面板缓存已生成
    finally:
        env.close()


def test_conveyor_sorting_driven_by_perception():
    """流水线：常驻分拣完全由感知场景图驱动（定位来自 RGBD）。"""
    spec, env, session = build_scene("conveyor", seed=42)
    session.capture_every = 10**9
    orch = Orchestrator(session, continuous=True)
    try:
        assert isinstance(session.world, PerceivedWorldModel)
        rule = StandingRule(action=ActionType.PLACE_IN,
                            object_query=ObjectQuery(color="red"),
                            target_id="defect_bin_01",
                            description="红色零件 → 废料盒",
                            zone=SCENES["conveyor"].pickup_zone)
        assert orch.start_standing(rule)
        ok = wait_until(
            lambda: session.world.containment("part_red_01") == "defect_bin_01")
        assert ok, "感知驱动的分拣应把红件放入废料盒"
    finally:
        orch.cancel()
        orch.wait(90)
        orch.close()
        env.close()
