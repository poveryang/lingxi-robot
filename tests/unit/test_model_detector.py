"""ModelDetector 类名映射与 catalog 一致性（纯逻辑）。"""

from __future__ import annotations

from lingxi.perception.dataset import ACTOR_TO_CLASS, CLASS_NAMES
from lingxi.perception.model_detector import CLASS_HALF_HEIGHT, CLASS_NAME_TO_ATTR
from lingxi.scene.catalog import OBJECT_META


def test_class_name_mapping_covers_all_seven_classes():
    assert set(CLASS_NAME_TO_ATTR) == set(CLASS_NAMES)
    assert len(CLASS_NAME_TO_ATTR) == 7


def test_class_name_mapping_matches_catalog():
    """类名 → (color, shape) 必须与 catalog OBJECT_META 一致。"""
    for cname in CLASS_NAMES:
        color, shape = CLASS_NAME_TO_ATTR[cname]
        # 每类在 catalog 中恰有一个桌面实例
        oid = next(k for k, v in ACTOR_TO_CLASS.items() if CLASS_NAMES[v] == cname)
        meta = OBJECT_META[oid]
        assert color == meta.get("color"), f"{cname}: color 不一致"
        assert shape == meta["shape"], f"{cname}: shape 不一致"


def test_class_half_height_for_non_cylinder():
    """非 red_cylinder 类有固定半高；圆柱由立/躺判别动态决定。"""
    expected = {
        "red_cube": 0.02,
        "blue_cube": 0.02,
        "cup": 0.0325,
        "banana": 0.019,
        "soup_can": 0.0515,
        "marker": 0.010,
    }
    for cname, half in expected.items():
        assert CLASS_HALF_HEIGHT[cname] == half
    assert "red_cylinder" not in CLASS_HALF_HEIGHT
