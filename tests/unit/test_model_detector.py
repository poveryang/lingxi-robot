"""ModelDetector 类名映射与 catalog 一致性（纯逻辑）。"""

from __future__ import annotations

from lingxi.perception.dataset import (
    ACTOR_TO_CLASS,
    CLASS_NAMES,
    CONVEYOR_V2_CLASS_NAMES,
)
from lingxi.perception.model_detector import CLASS_HALF_HEIGHT, CLASS_NAME_TO_ATTR
from lingxi.scene.catalog import OBJECT_META


def test_class_name_mapping_covers_closed_set():
    assert set(CLASS_NAMES) <= set(CLASS_NAME_TO_ATTR)
    assert len(CLASS_NAMES) == 5


def test_class_name_mapping_matches_catalog():
    for cname in CLASS_NAMES:
        color, shape = CLASS_NAME_TO_ATTR[cname]
        oid = next(k for k, v in ACTOR_TO_CLASS.items() if CLASS_NAMES[v] == cname)
        meta = OBJECT_META[oid]
        assert color == meta.get("color"), f"{cname}: color 不一致"
        assert shape == meta["shape"], f"{cname}: shape 不一致"


def test_class_half_height_for_closed_set_and_incremental_rubiks():
    for cname in CLASS_NAMES:
        assert cname in CLASS_HALF_HEIGHT
    assert CLASS_HALF_HEIGHT["rubiks"] > 0
    assert "plate" in CLASS_HALF_HEIGHT
    assert "potted_meat_can" in CLASS_HALF_HEIGHT


def test_conveyor_v2_mapping_and_clamp_half_height():
    assert CONVEYOR_V2_CLASS_NAMES == ["padlock", "clamp"]
    for cname in CONVEYOR_V2_CLASS_NAMES:
        assert cname in CLASS_NAME_TO_ATTR
        assert cname in CLASS_HALF_HEIGHT
    assert CLASS_NAME_TO_ATTR["clamp"] == (None, "clamp")
    assert CLASS_HALF_HEIGHT["clamp"] == 0.015
