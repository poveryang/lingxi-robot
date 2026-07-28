"""PACKAGE-01：成品包装质检场景注册、隐藏 ng 属性与可达性断言。"""

from __future__ import annotations

import numpy as np
import sapien

from lingxi.scene.catalog import OBJECT_META, PACKAGE_IDS, PACKAGE_NG_COUNT, is_ng
from lingxi.scene.registry import SCENES, build_scene
from lingxi.scene.world_model import CONTAINER_IDS
from lingxi.simulation.package_scene import (
    BIN_DROP_POINTS,
    BIN_INNER_EXTENTS,
    INSPECT_PLATFORM_HALF_SIZE,
    INSPECT_PLATFORM_ID,
    INSPECT_PLATFORM_TOP_Z,
    INSPECT_PLATFORM_XY,
    NG_BIN_ID,
    OK_BIN_ID,
    PACKAGE_LAYOUT,
)
from lingxi.skills.core import CARRY_Z, RELEASE_Z, _compute_grasp_pose


def _ik_ok(session, pose: sapien.Pose) -> bool:
    result = session.planner.move_to_pose_with_screw(pose, dry_run=True)
    if result != -1:
        return True
    result = session.planner.move_to_pose_with_RRTConnect(pose, dry_run=True)
    return result != -1


def test_scene_registry_and_build_scene():
    spec = SCENES["package"]
    assert spec.env_id == "PackageQC-v1"
    assert spec.continuous is False
    assert spec.perception == "groundtruth"
    assert spec.env_kwargs["wrist_camera"] is True

    built_spec, env, session = build_scene("package", seed=42)
    try:
        assert built_spec.key == "package"
        assert set(env.unwrapped.objects) == {
            OK_BIN_ID,
            NG_BIN_ID,
            INSPECT_PLATFORM_ID,
            *PACKAGE_IDS,
        }
        snapshot = session.world.snapshot()
        ids = {row["id"] for row in snapshot}
        assert ids == {OK_BIN_ID, NG_BIN_ID, INSPECT_PLATFORM_ID, *PACKAGE_IDS}
        assert OK_BIN_ID in CONTAINER_IDS
        assert NG_BIN_ID in CONTAINER_IDS
        ok_ext = BIN_INNER_EXTENTS[OK_BIN_ID]
        ng_ext = BIN_INNER_EXTENTS[NG_BIN_ID]
        # 两盒保持等大，且满足 2x2 成品盒放置余量目标（长边>=0.22m，短边>=0.18m）
        assert ok_ext == ng_ext
        inner_x = ok_ext[0] + ok_ext[1]
        inner_y = ok_ext[2] + ok_ext[3]
        assert max(inner_x, inner_y) >= 0.22
        assert min(inner_x, inner_y) >= 0.18
        # 6 盒应保持平行整齐布局：同一 x，y 递增；邻间距 ≥0.10m 防夹散。
        ys = [float(PACKAGE_LAYOUT[oid][1]) for oid in PACKAGE_IDS]
        xs = [float(PACKAGE_LAYOUT[oid][0]) for oid in PACKAGE_IDS]
        assert max(xs) - min(xs) <= 1e-9
        assert ys == sorted(ys)
        gaps = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
        assert all(g >= 0.099 for g in gaps)
        assert env.unwrapped.GRASP_CLOSING_DIR == (1.0, 0.0, 0.0)
    finally:
        env.close()


def test_catalog_ng_property_and_query():
    ng_ids = [oid for oid in PACKAGE_IDS if is_ng(oid)]
    assert len(ng_ids) == PACKAGE_NG_COUNT
    assert len(ng_ids) == 1
    for oid in PACKAGE_IDS:
        assert OBJECT_META[oid]["category"] == "box"
        assert "pickable" in OBJECT_META[oid]["affordances"]
        assert OBJECT_META[oid]["ng"] is is_ng(oid)
    assert OBJECT_META[OK_BIN_ID]["category"] == "bin"
    assert OBJECT_META[NG_BIN_ID]["category"] == "bin"
    assert OBJECT_META[INSPECT_PLATFORM_ID]["category"] == "platform"
    assert "container" in OBJECT_META[OK_BIN_ID]["affordances"]
    assert "container" in OBJECT_META[NG_BIN_ID]["affordances"]
    assert "stackable" in OBJECT_META[INSPECT_PLATFORM_ID]["affordances"]


def test_ng_hidden_from_snapshot_attributes():
    _, env, session = build_scene("package", seed=42)
    try:
        snapshot = session.world.snapshot()
        rows = {row["id"]: row for row in snapshot}
        for oid in PACKAGE_IDS:
            assert "ng" not in rows[oid]["attributes"]
    finally:
        env.close()


def test_package_and_bin_drop_points_reachable():
    _, env, session = build_scene("package", seed=42)
    try:
        base = env.unwrapped
        tcp_q = base.agent.tcp.pose.sp.q

        for oid in PACKAGE_IDS:
            grasp = _compute_grasp_pose(session, base.objects[oid])
            reach = sapien.Pose(
                [float(grasp.p[0]), float(grasp.p[1]), float(grasp.p[2] + 0.08)],
                grasp.q,
            )
            assert _ik_ok(session, reach), oid
            assert _ik_ok(session, grasp), oid

        for bin_id, points in BIN_DROP_POINTS.items():
            for x, y in points:
                over = sapien.Pose([x, y, CARRY_Z], tcp_q)
                rel = sapien.Pose([x, y, RELEASE_Z], tcp_q)
                assert _ik_ok(session, over), (bin_id, "over", x, y)
                assert _ik_ok(session, rel), (bin_id, "release", x, y)

        px, py = INSPECT_PLATFORM_XY
        over = sapien.Pose([px, py, CARRY_Z], tcp_q)
        rel = sapien.Pose([px, py, INSPECT_PLATFORM_TOP_Z + 0.072], tcp_q)
        assert _ik_ok(session, over), (INSPECT_PLATFORM_ID, "over", px, py)
        assert _ik_ok(session, rel), (INSPECT_PLATFORM_ID, "release", px, py)

        # 保底几何约束：各点到机械臂基座半径在 pick 预检阈值内
        base_xy = np.asarray(base.agent.robot.pose.sp.p[:2], dtype=float)
        for oid in PACKAGE_IDS:
            xy = np.asarray(base.objects[oid].pose.sp.p[:2], dtype=float)
            assert np.linalg.norm(xy - base_xy) <= 0.82
        assert INSPECT_PLATFORM_HALF_SIZE[0] >= 0.06
        assert INSPECT_PLATFORM_HALF_SIZE[1] >= 0.05
    finally:
        env.close()
