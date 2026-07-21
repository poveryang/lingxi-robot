"""流水线布局参数化：v1/v2 规模与释放网格（无仿真）。"""

from __future__ import annotations

from lingxi.scene.catalog import CONVEYOR_OBJECTS
from lingxi.simulation.conveyor_layout import (
    LAYOUT_V1,
    LAYOUT_V2,
    bin_release_grid,
    get_layout,
)


def test_v2_layout_scale():
    ly = LAYOUT_V2
    assert abs(ly.belt_length - 3.5) < 1e-9
    assert ly.bin_inner_half == 0.16
    order = ly.spawn_order()
    assert len(order) == 10
    assert sum(1 for p in order if "padlock" in p) == 5
    assert sum(1 for p in order if "clamp" in p) == 5
    assert "part_foam_brick_01" not in order
    assert dict(ly.bin_layout) == {
        "defect_bin_01": (-0.34, -0.26),
        "good_bin_01": (-0.34, 0.62),
    }
    assert ly.bin_z == 0.01


def test_v1_layout_compat():
    ly = LAYOUT_V1
    assert abs(ly.belt_length - 2.9) < 1e-9
    assert ly.bin_inner_half == 0.12
    assert len(ly.spawn_order()) == 6
    assert dict(ly.bin_layout) == {
        "defect_bin_01": (-0.28, -0.48),
        "good_bin_01": (-0.28, 0.48),
    }
    assert ly.bin_z == 0.0


def test_catalog_has_v2_ids_and_legacy_foam():
    for i in range(1, 6):
        assert f"part_padlock_{i:02d}" in CONVEYOR_OBJECTS
        assert f"part_clamp_{i:02d}" in CONVEYOR_OBJECTS
    assert "part_foam_brick_01" in CONVEYOR_OBJECTS
    assert CONVEYOR_OBJECTS["part_clamp_01"].get("guest") is not True


def test_bin_release_grid_scales():
    g16 = bin_release_grid(0.16)
    g12 = bin_release_grid(0.12)
    assert len(g16) >= 9
    assert max(abs(x) for x, _y in g16) <= 0.10 + 1e-9
    assert len(g12) >= 5


def test_off_scene_parts_logic_matches_world_contract():
    """核对真实 env 接口形态：recycled/park → off_scene；active 工位件不在内。"""
    from lingxi.simulation.conveyor_scene import ConveyorLineEnv

    assert callable(getattr(ConveyorLineEnv, "off_scene_parts", None))

    class _P:
        def __init__(self, x, y, z=0.05):
            self.sp = type("S", (), {"p": __import__("numpy").array([x, y, z])})()

    class _Obj:
        def __init__(self, x, y):
            self.pose = _P(x, y)

    env = ConveyorLineEnv.__new__(ConveyorLineEnv)
    from lingxi.simulation.conveyor_layout import LAYOUT_V2
    env.layout = LAYOUT_V2
    env._part_ycb = LAYOUT_V2.part_ycb()
    env._states = {
        "part_padlock_01": {"phase": "dwell"},
        "part_clamp_01": {"phase": "recycled"},
    }
    env.objects = {
        "part_padlock_01": _Obj(0.05, 0.0),
        "part_clamp_01": _Obj(3.0, 3.0),
        "part_padlock_02": _Obj(3.0, 3.0),  # never spawned / parked
    }
    # 其余 v2 零件未放入 objects → 亦应计 off_scene
    off = ConveyorLineEnv.off_scene_parts(env)
    assert "part_clamp_01" in off
    assert "part_padlock_02" in off
    assert "part_padlock_01" not in off
    assert "part_clamp_05" in off  # missing actor


def test_get_layout_names():
    assert get_layout("v2") is LAYOUT_V2
    assert get_layout(LAYOUT_V1) is LAYOUT_V1


def test_production_conveyor_uses_v2_layout():
    from lingxi.scene.registry import SCENES

    assert SCENES["conveyor"].env_kwargs["layout"] == "v2"


def test_r4_production_camera_defaults_are_frozen():
    import numpy as np
    from mani_skill.utils import sapien_utils

    from lingxi.simulation.conveyor_scene import ConveyorLineEnv

    env = ConveyorLineEnv.__new__(ConveyorLineEnv)
    front = ConveyorLineEnv._default_sensor_configs.fget(env)[0]
    render = ConveyorLineEnv._default_human_render_camera_configs.fget(env)
    expected_front = sapien_utils.look_at(
        eye=[0.62, -0.18, 0.52], target=[0.02, 0.05, 0.04])
    expected_render = sapien_utils.look_at(
        eye=[1.12, -0.88, 0.98], target=[0.0, 0.1, 0.08])

    assert (front.width, front.height, front.fov) == (
        640, 480, 0.9817477042468103)
    assert (render.width, render.height, render.fov) == (960, 720, 1.2217)
    assert np.allclose(front.pose.sp.p, expected_front.sp.p, atol=1e-7)
    assert np.allclose(front.pose.sp.q, expected_front.sp.q, atol=1e-7)
    assert np.allclose(render.pose.sp.p, expected_render.sp.p, atol=1e-7)
    assert np.allclose(render.pose.sp.q, expected_render.sp.q, atol=1e-7)
