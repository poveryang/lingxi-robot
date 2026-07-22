"""客座魔方：guest_object=True 时入场，不在闭集 CLASS_NAMES。"""

from __future__ import annotations

from lingxi.perception.dataset import CLASS_NAMES
from lingxi.scene.catalog import DESK_OBJECTS


def test_rubiks_is_guest_not_in_closed_set():
    assert DESK_OBJECTS["rubiks_01"].get("guest") is True
    assert "rubiks" not in CLASS_NAMES
    assert "plate" in CLASS_NAMES


def test_guest_spawn_flag_in_scene_kwargs():
    import lingxi.simulation.desk_scene as ds
    assert "rubiks_01" in ds.GUEST_LAYOUT
    assert "rubiks_01" not in ds.OBJECT_LAYOUT
    assert "safe_can_01" in ds.OBJECT_LAYOUT
    assert "plate_01" in ds.OBJECT_LAYOUT
    # OVD-01-A：离线枚举选定；不得改 front_camera/主布局
    assert ds.GUEST_LAYOUT["rubiks_01"] == (-0.02, 0.18)
    assert ds.GUEST_DEMO_SEED == 33
