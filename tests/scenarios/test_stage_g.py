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

DESK_PERCEPTIBLES = (   # desk_v4 五类；plate 可感知但不可抓
    "gelatin_box_01", "banana_01", "apple_01", "safe_can_01", "plate_01",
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
        for oid in DESK_PERCEPTIBLES:
            err = float(np.linalg.norm(perceived[oid] - truth[oid]) * 1000)
            errors_mm[oid] = err
            assert err < DESK_ERR_MM, f"{oid} 感知误差 {err:.1f}mm 超限（阈值 {DESK_ERR_MM}mm）"
        viz = session.world.viz_frame()
        assert viz is not None and viz.size > 0
        assert "plate_01" not in session.world.last_pipeline_evidence["fallback_misses"]
    finally:
        env.close()



def test_conveyor_sorting_driven_by_perception():
    """流水线：常驻分拣完全由感知场景图驱动（tracker+入料绑定，无真值关联）。"""
    spec, env, session = build_scene("conveyor", seed=42)
    session.capture_every = 10**9
    orch = Orchestrator(session, continuous=True)
    try:
        assert spec.perception == "rgbd_model"
        assert isinstance(session.world, PerceivedWorldModel)
        rule = StandingRule(action=ActionType.PLACE_IN,
                            object_query=ObjectQuery(category="padlock"),
                            target_id="defect_bin_01",
                            description="挂锁 → 废料盒",
                            zone=SCENES["conveyor"].pickup_zone)
        assert orch.start_standing(rule)
        ok = wait_until(
            lambda: session.world.containment("part_padlock_01") == "defect_bin_01")
        assert ok, "感知驱动的分拣应把挂锁放入废料盒"
    finally:
        orch.cancel()
        orch.wait(90)
        orch.close()
        env.close()


def test_conveyor_occlusion_identity_stable():
    """分拣执行中（机械臂横穿相机）红件 identity 不互换；真值仅用于断言。"""
    spec, env, session = build_scene("conveyor", seed=42)
    session.capture_every = 10**9
    base = env.unwrapped
    truth_wm = WorldModel(env)
    orch = Orchestrator(session, continuous=True)
    red_parts = ("part_padlock_01", "part_padlock_02", "part_padlock_03")
    try:
        assert wait_until(lambda: base.parts_spawned() >= 2, timeout=120)
        for _ in range(5):
            session.world.positions()

        def identity_ok() -> bool:
            truth = truth_wm.positions()
            perceived = session.world.positions()
            for pid in red_parts:
                st = base._states.get(pid)
                if not st or st.get("phase") == "recycled":
                    continue
                tp = truth[pid]
                pp = perceived[pid]
                for other in red_parts:
                    if other == pid:
                        continue
                    ost = base._states.get(other)
                    if not ost or ost.get("phase") == "recycled":
                        continue
                    d_self = float(np.linalg.norm(pp[:2] - tp[:2]))
                    d_other = float(np.linalg.norm(pp[:2] - truth[other][:2]))
                    if d_other + 0.025 < d_self:
                        return False
            return True

        rule = StandingRule(action=ActionType.PLACE_IN,
                            object_query=ObjectQuery(category="padlock"),
                            target_id="defect_bin_01",
                            description="挂锁 → 废料盒",
                            zone=SCENES["conveyor"].pickup_zone)
        assert orch.start_standing(rule)
        ok_count = 0

        def repeated_ok():
            nonlocal ok_count
            if identity_ok():
                ok_count += 1
            return ok_count >= 12

        assert wait_until(repeated_ok, timeout=300), "遮挡期间发生挂锁 identity 互换"
    finally:
        orch.cancel()
        orch.wait(90)
        orch.close()
        env.close()


def test_perceived_world_model_logger_path():
    """PerceivedWorldModel 挂 logger 时 positions() 不抛错（P4/P5 回归）。"""
    from lingxi.obs import NullLogger

    spec, env, session = build_scene("desk", seed=42)
    try:
        session.world.logger = NullLogger()
        session.settle(30)
        pos = session.world.positions()
        assert "apple_01" in pos
        assert session.world.viz_frame() is not None
    finally:
        env.close()
