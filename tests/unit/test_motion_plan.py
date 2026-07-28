"""运动规划：粗 screw 步长应显著缩短近极限位姿的轨迹。"""

from __future__ import annotations

import sapien

from lingxi.execution.session import _MAX_TRAJ_WAYPOINTS, _SCREW_QPOS_STEPS
from lingxi.scene.registry import build_scene
from lingxi.skills.core import CARRY_Z
from lingxi.simulation.package_scene import OK_BIN_ID


def test_plan_to_pose_prefers_coarse_screw_and_logs():
    assert _SCREW_QPOS_STEPS[0] >= 0.12
    assert _SCREW_QPOS_STEPS[0] <= 0.18
    _, env, session = build_scene("package", seed=42)
    events: list[dict] = []
    session.motion_listeners.append(events.append)
    try:
        # OK 盒远角：旧默认 qpos_step=0.1 常走出 700+ 航点
        pose = sapien.Pose([0.145, -0.39, CARRY_Z], env.unwrapped.agent.tcp.pose.sp.q)
        result, meta = session.plan_to_pose(pose, allow_rrt=True)
        assert result is not None
        assert meta["ok"] is True
        assert meta["n_waypoints"] <= _MAX_TRAJ_WAYPOINTS
        assert meta["method"] and str(meta["method"]).startswith("screw")
        assert events and events[-1]["ok"] is True
        assert events[-1]["n_waypoints"] == meta["n_waypoints"]

        bin_p = env.unwrapped.objects[OK_BIN_ID].pose.sp.p
        center = sapien.Pose(
            [float(bin_p[0]), float(bin_p[1]), CARRY_Z],
            env.unwrapped.agent.tcp.pose.sp.q,
        )
        assert session.pose_reachable(center, allow_rrt=False)
    finally:
        env.close()
