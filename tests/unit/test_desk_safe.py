"""DESK-SAFE-01 的冻结域、物理安全链与 UI 展示。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from lingxi.perception.dataset import ACTOR_TO_CLASS, CLASS_NAMES
from lingxi.scene.world_model import concave_plate_stability
from lingxi.simulation.desk_scene import (
    BIN_LAYOUT,
    FRONT_CAMERA_EYE,
    FRONT_CAMERA_FOV,
    FRONT_CAMERA_SIZE,
    FRONT_CAMERA_TARGET,
    OBJECT_LAYOUT,
    RENDER_CAMERA_EYE,
    RENDER_CAMERA_FOV,
    RENDER_CAMERA_SIZE,
    RENDER_CAMERA_TARGET,
)
from lingxi.ui.app import LingxiApp


def test_desk_v4_frozen_layout_and_closed_set():
    from lingxi.simulation.desk_scene import (
        BIN_CAVITY_Y_HALF_GAP,
        BIN_INNER_EXTENTS,
        BIN_INNER_HALF,
        HOME_TCP_XY,
    )
    assert OBJECT_LAYOUT == {
        "plate_01": (0.05, 0.0),
        "safe_can_01": (-0.13, -0.19),
        "gelatin_box_01": (0.16, -0.18),
        "banana_01": (0.16, 0.18),
        "apple_01": (-0.16, 0.18),
    }
    # UI-SEM-01-R4：料盒锚点由异极开口 + home TCP 推导（非旧对称 ±0.45）
    h = BIN_INNER_HALF
    assert BIN_INNER_EXTENTS["left_bin_01"] == (2 * h, h, h, 2 * h)
    assert BIN_INNER_EXTENTS["right_bin_01"] == (h, 2 * h, h, 2 * h)
    hx, hy = HOME_TCP_XY
    g = BIN_CAVITY_Y_HALF_GAP
    assert BIN_LAYOUT["left_bin_01"] == pytest.approx(
        (hx - 0.5 * (h - 2 * h), hy - g - 0.5 * (2 * h - h)))
    assert BIN_LAYOUT["right_bin_01"] == pytest.approx(
        (hx - 0.5 * (2 * h - h), hy + g - 0.5 * (2 * h - h)))
    assert CLASS_NAMES == [
        "gelatin_box", "banana", "apple", "potted_meat_can", "plate"]
    assert ACTOR_TO_CLASS["safe_can_01"] == 3
    assert ACTOR_TO_CLASS["plate_01"] == 4


def test_desk_v4_frozen_dual_camera_domain():
    assert FRONT_CAMERA_EYE == (0.55, 0.0, 0.72)
    assert FRONT_CAMERA_TARGET == (-0.05, 0.0, 0.05)
    assert FRONT_CAMERA_FOV == pytest.approx(np.pi / 2.5)
    assert FRONT_CAMERA_SIZE == (640, 480)
    assert RENDER_CAMERA_EYE == (0.95, -0.70, 0.78)
    assert RENDER_CAMERA_TARGET == (-0.05, 0.0, 0.06)
    assert RENDER_CAMERA_FOV == pytest.approx(1.2083)
    assert RENDER_CAMERA_SIZE == (960, 720)


def test_concave_plate_stability_accepts_realistic_settled_pose():
    result = concave_plate_stability(
        np.array([0.0500, 0.0000, 0.050]),
        np.array([0.0510, 0.0005, 0.050]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.05, 0.0, 0.015]),
        grasped=False,
        settle_steps=30,
    )
    assert result["ok"] is True
    assert result["released"] is True
    assert result["drift_m"] == pytest.approx(np.hypot(0.001, 0.0005))


@pytest.mark.parametrize(
    ("after", "q", "grasped", "steps"),
    [
        ([0.053, 0.0, 0.05], [1, 0, 0, 0], False, 30),  # 漂移 >2mm
        ([0.05, 0.0, 0.05], [0.98, 0.2, 0, 0], False, 30),  # 倾角 >10°
        ([0.091, 0.0, 0.05], [1, 0, 0, 0], False, 30),  # 离盘心 >40mm
        ([0.05, 0.0, 0.05], [1, 0, 0, 0], True, 30),  # 未释放
        ([0.05, 0.0, 0.05], [1, 0, 0, 0], False, 29),  # settle 不足
    ],
)
def test_concave_plate_stability_rejects_each_failed_criterion(
        after, q, grasped, steps):
    result = concave_plate_stability(
        np.array([0.05, 0.0, 0.05]), np.array(after), np.array(q),
        np.array([0.05, 0.0, 0.015]), grasped=grasped, settle_steps=steps)
    assert result["ok"] is False


def test_ui_status_shows_real_mass_and_capacity():
    snapshot = [
        {"id": "safe_can_01",
         "attributes": {"weight": "heavy", "mass_kg": 0.4085278809},
         "state": {"grasped": False, "inside": None}},
        {"id": "plate_01",
         "attributes": {"mass_kg": 0.5680516958,
                        "max_supported_mass_kg": 0.30,
                        "fragile": True},
         "state": {"grasped": False, "inside": None}},
    ]
    orch = SimpleNamespace(
        state=SimpleNamespace(value="idle"), _queue=[], standing_rules=[],
        snapshot=lambda: snapshot)
    text = LingxiApp._status_from_orch(object(), orch)
    # UI-SEM-01-R4：短中文名 + ⚠风险；盘子=易碎；不展示质量/承重数值
    assert "- 罐头：⚠重" in text
    assert "- 盘子：⚠易碎" in text
    assert "safe_can_01" not in text and "plate_01" not in text
    assert "质量" not in text and "承重" not in text and "kg" not in text
