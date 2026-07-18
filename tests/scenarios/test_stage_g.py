"""阶段 G 验收：RGBD 感知场景图（HSV / YOLO-seg + 深度反投影，真值兜底）。"""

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

DESK_PICKABLES = (
    "red_cube_01", "red_cylinder_01", "blue_cube_01",
    "cup_01", "banana_01", "soup_can_01", "marker_01",
)
# 15mm：模型掩码边缘 vs HSV 阈值边缘，定位误差略大于纯色阈值法
DESK_ERR_MM = 15


def wait_until(pred, timeout=240.0, interval=0.2):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return False


def test_desk_perception_accuracy_and_shape():
    """桌面 rgbd_model：7 个可抓物全部被感知定位，误差 <15mm。"""
    spec, env, session = build_scene("desk", seed=42)
    try:
        assert spec.perception == "rgbd_model"
        assert isinstance(session.world, PerceivedWorldModel)
        session.settle(60)
        truth = WorldModel(env).positions()
        perceived = session.world.positions()
        errors_mm = {}
        for oid in DESK_PICKABLES:
            err = float(np.linalg.norm(perceived[oid] - truth[oid]) * 1000)
            errors_mm[oid] = err
            assert err < DESK_ERR_MM, f"{oid} 感知误差 {err:.1f}mm 超限（阈值 {DESK_ERR_MM}mm）"
        viz = session.world.viz_frame()
        assert viz is not None and viz.size > 0
    finally:
        env.close()


def test_conveyor_sorting_driven_by_perception():
    """流水线：常驻分拣完全由感知场景图驱动（定位来自 RGBD HSV）。"""
    spec, env, session = build_scene("conveyor", seed=42)
    session.capture_every = 10**9
    orch = Orchestrator(session, continuous=True)
    try:
        assert spec.perception == "rgbd"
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
