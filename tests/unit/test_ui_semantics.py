"""UI-SEM-01-R4：视觉/语义——易碎≠易破、低置信黄框、料盒 home 对齐。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from lingxi.agent.planner import PlanError, make_plan
from lingxi.agent.schemas import ActionType
from lingxi.dialogue.manager import TaskGoal
from lingxi.perception.rgbd import Detection, PerceptionFrame, annotate
from lingxi.scene.catalog import (
    DETECTION_DISPLAY_CONF,
    DETECTION_HIGH_CONF_COLOR,
    DETECTION_LOW_CONF_COLOR,
    OBJECT_META,
    UI_STATUS_HIDDEN_IDS,
    detection_display_label,
    display_names_for_ids,
    object_display_tags,
    physical_attributes,
)
from lingxi.simulation.desk_scene import (
    BIN_CAVITY_Y_HALF_GAP,
    BIN_FLOOR_HALF_H,
    BIN_INNER_EXTENTS,
    BIN_INNER_HALF,
    BIN_LAYOUT,
    BIN_WALL_HALF_H,
    BIN_WALL_HALF_T,
    HOME_TCP_XY,
)
from lingxi.skills.core import GENTLE_RELEASE_Z, GENTLE_SETTLE, GENTLE_SLOW, RELEASE_Z
from lingxi.ui.app import LingxiApp


def _desk_snap(**overrides):
    """最小桌面快照（规划单测用）。"""
    base = {
        "gelatin_box_01": {"breakable": True, "weight": "light"},
        "banana_01": {"breakable": True, "weight": "light"},
        "apple_01": {"weight": "light"},
        "safe_can_01": {"weight": "heavy", "mass_kg": 0.4085278809070587},
        "plate_01": {"fragile": True, "weight": "light",
                     "mass_kg": 0.5680516958236694,
                     "max_supported_mass_kg": 0.30},
        "left_bin_01": {},
        "right_bin_01": {},
    }
    aff = {
        "gelatin_box_01": ["pickable", "stackable"],
        "banana_01": ["pickable"],
        "apple_01": ["pickable", "stackable"],
        "safe_can_01": ["pickable"],
        "plate_01": ["perceptible", "stackable"],
        "left_bin_01": ["container"],
        "right_bin_01": ["container"],
    }
    pos = {
        "gelatin_box_01": (0.16, -0.18, 0.03),
        "banana_01": (0.16, 0.18, 0.03),
        "apple_01": (-0.16, 0.18, 0.03),
        "safe_can_01": (-0.13, -0.19, 0.04),
        "plate_01": (0.05, 0.0, 0.01),
        "left_bin_01": (*BIN_LAYOUT["left_bin_01"], 0.0),
        "right_bin_01": (*BIN_LAYOUT["right_bin_01"], 0.0),
    }
    out = []
    for oid, attrs in base.items():
        st = {"grasped": False, "inside": None, "position": list(pos[oid])}
        if oid in overrides:
            st.update(overrides[oid])
        out.append({
            "id": oid, "attributes": dict(attrs),
            "affordances": list(aff[oid]), "state": st,
        })
    return out


def test_display_names_singular_chinese_no_index():
    ids = [
        "apple_01", "banana_01", "gelatin_box_01", "safe_can_01",
        "plate_01", "rubiks_01", "left_bin_01", "right_bin_01",
    ]
    names = display_names_for_ids(ids)
    assert names == {
        "apple_01": "苹果",
        "banana_01": "香蕉",
        "gelatin_box_01": "果冻",
        "safe_can_01": "罐头",
        "plate_01": "盘子",
        "rubiks_01": "魔方",
        "left_bin_01": "左侧盒",
        "right_bin_01": "右侧盒",
    }
    assert all("_" not in v for v in names.values())


def test_display_names_duplicate_indexed_zh_and_en():
    zh = display_names_for_ids(["apple_01", "part_padlock_01", "part_padlock_02"])
    assert zh["apple_01"] == "苹果"
    assert zh["part_padlock_01"] == "挂锁-1"
    assert zh["part_padlock_02"] == "挂锁-2"

    en = display_names_for_ids(
        ["part_padlock_01", "part_padlock_03"], lang="en")
    assert en == {
        "part_padlock_01": "padlock-1",
        "part_padlock_03": "padlock-2",
    }
    assert all("_" not in v for v in en.values())


def test_low_conf_closed_detection_name_pct_not_suspected_or_instance():
    assert DETECTION_DISPLAY_CONF == 0.90
    tag = detection_display_label(
        "apple", 0.862, bound_oid="apple_01",
        name_by_oid={"apple_01": "苹果"})
    assert tag == "苹果（86%）"
    assert "疑似" not in tag
    assert "apple_01" not in tag
    assert "apple_2" not in tag

    definite = detection_display_label(
        "apple", 0.95, bound_oid="apple_01",
        name_by_oid={"apple_01": "苹果"})
    assert definite == "苹果"
    assert "（" not in definite

    unbound = detection_display_label("apple", 0.99, bound_oid=None)
    assert unbound == "苹果"

    can_lo = detection_display_label("can", 0.80, bound_oid="safe_can_01")
    assert can_lo == "罐头（80%）"
    assert "safe_can" not in can_lo
    assert "疑似" not in can_lo

    # gelatin_box 语义 shape=box；入盒遮挡常 <0.90，不得显示成「盒子」
    gel_lo = detection_display_label(
        "box", 0.80, bound_oid="gelatin_box_01",
        name_by_oid={"gelatin_box_01": "果冻"})
    assert gel_lo == "果冻（80%）"
    assert "盒子" not in gel_lo
    gel_unbound = detection_display_label(
        "box", 0.80, detector_class="gelatin_box")
    assert gel_unbound == "果冻（80%）"
    assert "盒子" not in gel_unbound


def test_annotate_low_conf_yellow_high_conf_green():
    high = Detection("red", np.zeros(3), shape="apple",
                     bbox=(10, 20, 30, 30), confidence=0.96)
    low = Detection("red", np.zeros(3), shape="apple",
                    bbox=(80, 20, 30, 30), confidence=0.86)
    frame = PerceptionFrame(
        rgb=np.zeros((120, 160, 3), dtype=np.uint8),
        depth_m=np.zeros((120, 160), dtype=np.float32),
        detections=[high, low])
    tags = {
        id(high): detection_display_label(
            high.shape, high.confidence, bound_oid="apple_01",
            name_by_oid={"apple_01": "苹果"}),
        id(low): detection_display_label(
            low.shape, low.confidence, bound_oid="apple_01",
            name_by_oid={"apple_01": "苹果"}),
    }
    out = annotate(frame, {"apple_01": high}, tags=tags)
    assert out.shape == frame.rgb.shape
    # 高置信框左上角附近应为绿色；低置信框为黄色
    hx, hy = 10, 20
    lx, ly = 80, 20
    assert tuple(out[hy + 1, hx + 1]) == DETECTION_HIGH_CONF_COLOR
    assert tuple(out[ly + 1, lx + 1]) == DETECTION_LOW_CONF_COLOR


def test_fragile_vs_breakable_risk_tags():
    """R4：盘子=⚠易碎；果冻/香蕉=⚠易破；罐头=⚠重；无质量数值。"""
    can = object_display_tags(
        "safe_can_01",
        {"weight": "heavy", "mass_kg": 0.4085278809070587})
    assert can == ["⚠重"]
    assert not any("kg" in t for t in can)

    plate = object_display_tags(
        "plate_01",
        {"fragile": True, "mass_kg": 0.5680516958236694,
         "max_supported_mass_kg": 0.30})
    assert plate == ["⚠易碎"]
    assert "易破" not in "".join(plate)
    assert not any("kg" in t or "承重" in t or "质量" in t for t in plate)

    assert physical_attributes("plate_01").get("fragile") is True
    assert physical_attributes("plate_01").get("breakable") is not True
    assert physical_attributes("banana_01").get("breakable") is True
    assert physical_attributes("banana_01").get("fragile") is not True
    assert physical_attributes("gelatin_box_01").get("breakable") is True
    assert physical_attributes("gelatin_box_01").get("fragile") is not True
    assert object_display_tags("banana_01", {"breakable": True}) == ["⚠易破"]
    assert object_display_tags("gelatin_box_01", {"breakable": True}) == ["⚠易破"]
    assert "易碎" not in "".join(
        object_display_tags("banana_01", {"breakable": True}))


def test_physx_catalog_mass_untouched_by_display_layer():
    assert OBJECT_META["safe_can_01"]["mass_kg"] == 0.4085278809070587
    assert OBJECT_META["plate_01"]["mass_kg"] == 0.5680516958236694
    assert physical_attributes("safe_can_01")["mass_kg"] == 0.4085278809070587
    assert physical_attributes("plate_01")["mass_kg"] == 0.5680516958236694
    assert physical_attributes("plate_01")["max_supported_mass_kg"] == 0.30


def test_ui_status_risk_text_hides_bins_mass_and_pose():
    snapshot = [
        {"id": "safe_can_01",
         "attributes": {"weight": "heavy", "mass_kg": 0.4085278809},
         "state": {"grasped": True, "inside": None}},
        {"id": "plate_01",
         "attributes": {"mass_kg": 0.5680516958,
                        "max_supported_mass_kg": 0.30,
                        "fragile": True},
         "state": {"grasped": False, "inside": None}},
        {"id": "banana_01", "attributes": {"breakable": True},
         "state": {"grasped": False, "inside": "left_bin_01"}},
        {"id": "apple_01", "attributes": {},
         "state": {"grasped": False, "inside": None}},
        {"id": "gelatin_box_01", "attributes": {"breakable": True},
         "state": {"grasped": False, "inside": None}},
        {"id": "left_bin_01", "attributes": {},
         "state": {"grasped": False, "inside": None}},
        {"id": "right_bin_01", "attributes": {},
         "state": {"grasped": False, "inside": None}},
    ]
    orch = SimpleNamespace(
        state=SimpleNamespace(value="idle"), _queue=[], standing_rules=[],
        snapshot=lambda: snapshot)
    text = LingxiApp._status_from_orch(object(), orch)
    assert "- 罐头：⚠重" in text
    assert "- 盘子：⚠易碎" in text
    assert "- 香蕉：⚠易破" in text
    assert "- 果冻：⚠易破" in text
    assert "- 苹果" in text
    assert "夹爪" not in text
    assert "内）" not in text and "inside" not in text
    assert "质量" not in text and "承重" not in text and "kg" not in text
    assert "left_bin" not in text and "right_bin" not in text
    assert "左侧盒" not in text and "右侧盒" not in text
    assert "apple_01" not in text
    assert "0.408" not in text and "0.568" not in text
    assert UI_STATUS_HIDDEN_IDS >= {"left_bin_01", "right_bin_01"}


def test_fragile_breakable_reject_heavy_allow_light():
    snap = _desk_snap()
    # 轻物放易碎盘：允许
    plan = make_plan(TaskGoal(ActionType.PLACE_ON, "apple_01", "plate_01"), snap)
    assert plan.steps[0].args.get("gentle") is False  # 苹果非易破/非重

    # 重物+承重：仍按质量拦截
    with pytest.raises(PlanError, match=r"0\.408528kg.*0\.30kg"):
        make_plan(TaskGoal(ActionType.PLACE_ON, "safe_can_01", "plate_01"), snap)

    # 易破目标仅拒较重（果冻可叠放且无承重上限）
    with pytest.raises(PlanError, match="易破"):
        make_plan(TaskGoal(ActionType.PLACE_ON, "safe_can_01", "gelatin_box_01"), snap)

    # 轻物放易破果冻：允许
    plan2 = make_plan(
        TaskGoal(ActionType.PLACE_ON, "apple_01", "gelatin_box_01"), snap)
    assert any(s.skill == "place_on" for s in plan2.steps)


def test_breakable_reply_gentle_traj_no_force_claim():
    """易破回复含轻柔话术；仅 gentle 轨迹；不宣称力控/调夹爪力。"""
    snap = _desk_snap()
    plan = make_plan(TaskGoal(ActionType.PLACE_IN, "banana_01", "left_bin_01"), snap)
    assert "轻柔夹取" in plan.explanation or "轻拿轻放" in plan.explanation
    assert "力控" not in plan.explanation
    assert "力矩" not in plan.explanation
    assert "夹爪力" not in plan.explanation
    assert all(s.args.get("gentle") for s in plan.steps if "gentle" in s.args)
    assert GENTLE_SLOW == 3
    assert GENTLE_SETTLE == 30
    assert GENTLE_RELEASE_Z < RELEASE_Z


def test_heavy_and_breakable_gentle_trajectory_params():
    snap = _desk_snap()
    # 易破目标物（香蕉）抓放 → gentle
    plan_f = make_plan(TaskGoal(ActionType.PLACE_IN, "banana_01", "left_bin_01"), snap)
    assert all(s.args.get("gentle") for s in plan_f.steps if "gentle" in s.args)
    assert plan_f.steps[0].skill == "pick" and plan_f.steps[0].args["gentle"] is True
    # 重物 → gentle
    plan_h = make_plan(TaskGoal(ActionType.PLACE_IN, "safe_can_01", "right_bin_01"), snap)
    assert plan_h.steps[0].args["gentle"] is True
    assert plan_h.steps[1].args["gentle"] is True
    assert "轻拿轻放" in plan_h.explanation
    # 普通苹果 → 非 gentle
    plan_n = make_plan(TaskGoal(ActionType.PLACE_IN, "apple_01", "left_bin_01"), snap)
    assert plan_n.steps[0].args.get("gentle") is False


def test_desk_bin_extents_z_and_home_cavity_alignment():
    """平面开口指定方向 2×；z 不变；内腔中心 x=home、y 镜像。"""
    h = BIN_INNER_HALF
    assert BIN_INNER_EXTENTS["left_bin_01"] == (2 * h, h, h, 2 * h)
    assert BIN_INNER_EXTENTS["right_bin_01"] == (h, 2 * h, h, 2 * h)
    assert BIN_FLOOR_HALF_H == 0.005
    assert BIN_WALL_HALF_H == 0.02
    assert BIN_WALL_HALF_T == 0.005

    hx, hy = HOME_TCP_XY
    centers = {}
    for bid, (ax, ay) in BIN_LAYOUT.items():
        xn, xp, yn, yp = BIN_INNER_EXTENTS[bid]
        centers[bid] = (ax + 0.5 * (xp - xn), ay + 0.5 * (yp - yn))
    assert abs(centers["left_bin_01"][0] - hx) < 1e-9
    assert abs(centers["right_bin_01"][0] - hx) < 1e-9
    assert abs(
        (centers["left_bin_01"][1] - hy) + (centers["right_bin_01"][1] - hy)
    ) < 1e-9
    assert abs(centers["left_bin_01"][1] - (hy - BIN_CAVITY_Y_HALF_GAP)) < 1e-9
    assert abs(centers["right_bin_01"][1] - (hy + BIN_CAVITY_Y_HALF_GAP)) < 1e-9

    from lingxi.scene.world_model import bin_inner_extents, is_point_in_bin

    origin = np.array([0.0, 0.0, 0.0])
    left_ext = bin_inner_extents("left_bin_01")
    assert is_point_in_bin(
        np.array([-0.12, 0.12, 0.02]), origin, extents=left_ext)
    assert not is_point_in_bin(
        np.array([0.08, 0.0, 0.02]), origin, extents=left_ext)
    assert not is_point_in_bin(
        np.array([0.0, -0.08, 0.02]), origin, extents=left_ext)
    right_ext = bin_inner_extents("right_bin_01")
    assert is_point_in_bin(
        np.array([0.12, 0.12, 0.02]), origin, extents=right_ext)
    assert not is_point_in_bin(
        np.array([-0.08, 0.0, 0.02]), origin, extents=right_ext)
