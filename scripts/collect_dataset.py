#!/usr/bin/env python
"""P2：腕装相机多视角采集 + 仿真实例分割 → YOLO-seg 存档。

用法：
  uv run python scripts/collect_dataset.py --frames 20 --pilot
  uv run python scripts/collect_dataset.py --frames 500 --out artifacts/dataset/desk_v1
  uv run python scripts/collect_dataset.py --free-camera --frames 300 --append \\
      --out artifacts/dataset/desk_v1 --overlay-limit 12
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import sapien
import torch

from lingxi.perception.dataset import (
    ACTOR_TO_CLASS,
    CLASS_NAMES,
    CONVEYOR_ACTOR_TO_CLASS,
    CONVEYOR_CLASS_NAMES,
    build_actor_seg_lookup,
    contact_sheet,
    count_instances,
    mask_to_yolo_polygons,
    overlay_masks,
    summarize_stats,
    write_data_yaml,
    write_yolo_sample,
)
from lingxi.scene.registry import build_scene
from lingxi.simulation.desk_scene import OBJECT_LAYOUT
from mani_skill.utils import sapien_utils


def _class_maps(scene: str, layout: str | None = None):
    if scene == "conveyor":
        if layout == "v2":
            from lingxi.perception.dataset import (
                CONVEYOR_V2_ACTOR_TO_CLASS,
                CONVEYOR_V2_CLASS_NAMES,
            )
            return CONVEYOR_V2_CLASS_NAMES, CONVEYOR_V2_ACTOR_TO_CLASS
        return CONVEYOR_CLASS_NAMES, CONVEYOR_ACTOR_TO_CLASS
    return CLASS_NAMES, ACTOR_TO_CLASS

# 与 desk_scene hand_camera 局部位姿一致
CAM_LOCAL = sapien.Pose(
    p=[0.0464982, -0.0200011, 0.0360011],
    q=[0, 0.70710678, 0, 0.70710678],
)

# 距离主体对齐部署；难方位允许略近以换取 360° 可达覆盖
NEAR_FRAC = 0.10
DIST_DEPLOY = (0.55, 1.15)
DIST_NEAR = (0.35, 0.55)
ELEV_DEG = (25.0, 75.0)
N_AZIM_BINS = 8
ARM_BASE = np.array([-0.615, 0.0, 0.0], dtype=np.float64)
MAX_REACH = 0.95  # 腕相机 eye 相对基座软上限（米）

# 部署位标定采集（自由相机，不依赖臂展）
WORKSPACE_CENTER = np.array([-0.05, 0.0, 0.05], dtype=np.float64)
# desk_v4 冻结 front_camera；生产与采集共享同一事实来源。
from lingxi.simulation.desk_scene import (  # noqa: E402
    FRONT_CAMERA_EYE,
    FRONT_CAMERA_TARGET,
)
DESK_DEPLOY_EYE = np.asarray(FRONT_CAMERA_EYE, dtype=np.float64)
DESK_DEPLOY_TARGET = np.asarray(FRONT_CAMERA_TARGET, dtype=np.float64)
DESK_AZIM_DEG = (-35.0, 35.0)
DESK_DIST_FRAC = (0.8, 1.2)
DESK_HEIGHT_DELTA_M = (-0.15, 0.15)
# VIS-01 r4 冻结的流水线 front_camera（训练域中心必须与生产完全一致）。
CONVEYOR_DEPLOY_EYE = np.array([0.62, -0.18, 0.52], dtype=np.float64)
CONVEYOR_DEPLOY_TARGET = np.array([0.02, 0.05, 0.04], dtype=np.float64)
CONVEYOR_AZIM_DEG = (-35.0, 35.0)
CONVEYOR_DIST_FRAC = (0.8, 1.2)
CONVEYOR_HEIGHT_DELTA_M = (-0.15, 0.15)
CONVEYOR_TARGET_Y = (-0.55, 0.55)
CONVEYOR_MIN_MASK_PX = 300
CONVEYOR_MIN_CLASS_INSTANCES = 400
BORDER_MARGIN_PX = 3
CONVEYOR_EDGE_Y_ABS = (0.78, 0.90)
EDGE_LABEL_FRAC = 0.08
AZIM_HIST_EDGES = list(range(-180, 181, 45))


def _conveyor_deploy_geometry() -> tuple[float, float, float]:
    delta = CONVEYOR_DEPLOY_EYE - CONVEYOR_DEPLOY_TARGET
    dist = float(np.linalg.norm(delta))
    azim = math.degrees(math.atan2(delta[1], delta[0]))
    return dist, azim, float(CONVEYOR_DEPLOY_EYE[2])


def sample_conveyor_target(rng: np.random.Generator) -> np.ndarray:
    c = CONVEYOR_DEPLOY_TARGET.copy()
    c[0] += float(rng.uniform(-0.04, 0.04))
    c[1] = float(rng.uniform(*CONVEYOR_TARGET_Y))
    c[2] = float(rng.uniform(0.03, 0.06))
    return c


def sample_conveyor_view(rng: np.random.Generator, target: np.ndarray):
    """以部署 front_camera 为中心：方位 ±35°、距离 0.8~1.2×、高度 ±0.15m。"""
    deploy_dist, deploy_azim, deploy_eye_z = _conveyor_deploy_geometry()
    azim_deg = deploy_azim + float(rng.uniform(*CONVEYOR_AZIM_DEG))
    dist = deploy_dist * float(rng.uniform(*CONVEYOR_DIST_FRAC))
    eye_z = deploy_eye_z + float(rng.uniform(*CONVEYOR_HEIGHT_DELTA_M))
    azim = math.radians(azim_deg)
    dz = eye_z - target[2]
    horiz_sq = dist * dist - dz * dz
    if horiz_sq < 0.01:
        return None
    horiz = math.sqrt(horiz_sq)
    eye = np.array([
        target[0] + horiz * math.cos(azim),
        target[1] + horiz * math.sin(azim),
        eye_z,
    ], dtype=np.float64)
    actual_dist = float(np.linalg.norm(eye - target))
    elev = math.degrees(math.atan2(dz, horiz + 1e-9))
    actual_azim = math.degrees(math.atan2(eye[1] - target[1], eye[0] - target[0]))
    return eye, target, actual_dist, elev, actual_azim


def exact_conveyor_view():
    """r4 生产 front 精确位姿；布局仍由采集循环独立随机化。"""
    eye = CONVEYOR_DEPLOY_EYE.copy()
    target = CONVEYOR_DEPLOY_TARGET.copy()
    delta = eye - target
    dist = float(np.linalg.norm(delta))
    horiz = float(np.linalg.norm(delta[:2]))
    elev = math.degrees(math.atan2(float(delta[2]), horiz + 1e-9))
    azim = math.degrees(math.atan2(float(delta[1]), float(delta[0])))
    return eye, target, dist, elev, azim


def bias_conveyor_edge_layout(base, rng: np.random.Generator) -> None:
    """显式补采模式：两类各取一件置于 front 左右边缘对应的皮带 y 端。"""
    ly = base.layout
    side = -1.0 if float(rng.random()) < 0.5 else 1.0
    chosen = [
        (f"part_padlock_{int(rng.integers(1, 6)):02d}", side),
        (f"part_clamp_{int(rng.integers(1, 6)):02d}", -side),
    ]
    for pid, sign in chosen:
        y = sign * float(rng.uniform(*CONVEYOR_EDGE_Y_ABS))
        x = float(rng.uniform(
            ly.belt_x_center - 0.10, ly.belt_x_center + 0.10))
        yaw = float(rng.uniform(-math.pi, math.pi))
        q = [float(math.cos(yaw / 2)), 0.0, 0.0, float(math.sin(yaw / 2))]
        base.objects[pid].set_pose(
            sapien.Pose(p=[x, y, float(base._part_z[pid])], q=q))
        base._states[pid] = {
            "phase": "dwell", "dwell_left": 10**9, "bin_since": None}


def _line_at_horizontal_edge(line: str, margin: float = EDGE_LABEL_FRAC) -> bool:
    coords = [float(v) for v in line.split()[1:]]
    xs = coords[0::2]
    return bool(xs) and (min(xs) <= margin or max(xs) >= 1.0 - margin)


def _mask_area(seg: np.ndarray, seg_id: int) -> int:
    return int((seg == seg_id).sum())


def _mask_touches_border(seg: np.ndarray, seg_id: int, margin: int = BORDER_MARGIN_PX) -> bool:
    mask = seg == seg_id
    if not mask.any():
        return False
    ys, xs = np.nonzero(mask)
    h, w = seg.shape[:2]
    return (int(xs.min()) <= margin or int(xs.max()) >= w - 1 - margin
            or int(ys.min()) <= margin or int(ys.max()) >= h - 1 - margin)


def validate_conveyor_frame(
    seg: np.ndarray,
    seg_lookup: dict[int, int],
    *,
    min_mask_px: int = CONVEYOR_MIN_MASK_PX,
    allow_border: bool = False,
) -> tuple[bool, list[int]]:
    """质量门：≥1 件且掩码≥min_mask_px，且合格件不贴边裁切。"""
    if seg.ndim == 3:
        seg = seg[..., 0]
    areas: list[int] = []
    has_valid = False
    for seg_id in seg_lookup:
        area = _mask_area(seg, seg_id)
        if area == 0:
            continue
        areas.append(area)
        if area < min_mask_px:
            continue
        if not allow_border and _mask_touches_border(seg, seg_id):
            return False, areas
        has_valid = True
    if not has_valid:
        return False, areas
    return True, areas


def _to_sapien_pose(ms_pose) -> sapien.Pose:
    p = ms_pose.p
    q = ms_pose.q
    if hasattr(p, "cpu"):
        p = p[0].cpu().numpy()
        q = q[0].cpu().numpy()
    return sapien.Pose(p=np.asarray(p, dtype=np.float64),
                       q=np.asarray(q, dtype=np.float64))


def _hand_to_tcp(base) -> sapien.Pose:
    hand = base.agent.robot.links_map["panda_hand"].pose.sp
    tcp = base.agent.tcp.pose.sp
    return hand.inv() * tcp


def cam_world_to_tcp(cam_world: sapien.Pose, t_hand_tcp: sapien.Pose) -> sapien.Pose:
    hand_world = cam_world * CAM_LOCAL.inv()
    return hand_world * t_hand_tcp


def sample_target(base, rng: np.random.Generator) -> np.ndarray:
    """瞄准当前场上 1~3 个可抓物的质心（相对物体转视角，而非空桌）。"""
    ids = list(OBJECT_LAYOUT.keys())
    k = int(rng.integers(1, min(4, len(ids) + 1)))
    chosen = rng.choice(ids, size=k, replace=False)
    pts = [np.asarray(base.objects[oid].pose.sp.p, dtype=np.float64)
           for oid in chosen]
    c = np.mean(pts, axis=0)
    c[0] += float(rng.normal(0, 0.025))
    c[1] += float(rng.normal(0, 0.025))
    c[2] = float(rng.uniform(0.02, 0.08))
    return c


def sample_view(rng: np.random.Generator, target: np.ndarray, azim_bin: int):
    """按扇区采样 eye；保持方位，距离从部署带向下回退直到臂可达。"""
    lo = -math.pi + azim_bin * (2 * math.pi / N_AZIM_BINS)
    hi = lo + 2 * math.pi / N_AZIM_BINS
    azim = float(rng.uniform(lo, hi))
    azim_deg = math.degrees(azim)
    # +x 半球（相对基座更远）：更高俯角 + 更短距离，用“略近的斜俯视”换方位
    hard = abs(azim_deg) < 90
    if hard:
        elev = math.radians(float(rng.uniform(55.0, 80.0)))
        preferred = float(rng.uniform(0.40, 0.75))
        dist_candidates = sorted(
            {preferred, 0.70, 0.60, 0.50, 0.42, 0.35}, reverse=True)
        # 目标略移向基座，减轻水平伸展
        target = target.copy()
        target[0] = float(np.clip(target[0] - 0.04, -0.18, 0.15))
    else:
        elev = math.radians(float(rng.uniform(*ELEV_DEG)))
        if rng.random() < NEAR_FRAC:
            preferred = float(rng.uniform(*DIST_NEAR))
        else:
            preferred = float(rng.uniform(*DIST_DEPLOY))
        dist_candidates = sorted(
            {preferred, 0.85, 0.70, 0.60, 0.50, 0.42}, reverse=True)

    direction = np.array([
        math.cos(elev) * math.cos(azim),
        math.cos(elev) * math.sin(azim),
        math.sin(elev),
    ])
    for dist in dist_candidates:
        eye = target + dist * direction
        if eye[2] < 0.28 or eye[2] > 1.10:
            continue
        if float(np.linalg.norm(eye - ARM_BASE)) > MAX_REACH:
            continue
        elev_r = math.degrees(elev)
        azim_r = azim_deg if azim_deg < 180.0 else azim_deg - 360.0
        return eye, target, float(dist), elev_r, azim_r
    return None


def pick_azim_bin(
    rng: np.random.Generator,
    bin_counts: list[int],
    cooldown: list[int],
    allowed_bins: list[int] | None = None,
) -> int:
    """优先补最少扇区；连续失败的扇区冷却，避免空转拖死采集。"""
    pool = list(allowed_bins) if allowed_bins is not None else list(range(N_AZIM_BINS))
    for i in pool:
        if cooldown[i] > 0:
            cooldown[i] -= 1
    active = [i for i in pool if cooldown[i] <= 0]
    if not active or rng.random() < 0.15:
        return int(rng.choice(pool))
    m = min(bin_counts[i] for i in active)
    cands = [i for i in active if bin_counts[i] == m]
    return int(rng.choice(cands))


def try_ik_teleport(session, tcp_pose_world: sapien.Pose,
                    use_planner_fallback: bool = False) -> bool:
    """求解 TCP 目标 → set_qpos 瞬移 + settle。

    注意：mplib.Planner.IK 的 goal 是**基座坐标系**（即便 set_base_pose 过），
    必须把世界系 TCP 先变到基座系，否则会整体偏一个基座位姿（~0.615m）。
    难方位可回退到 screw/RRT（wrt_world=True）取终态 qpos。
    """
    planner = session.planner.planner
    base = session.base_env
    qpos_full = base.agent.robot.get_qpos()[0].cpu().numpy()
    n_arm = len(planner.joint_vel_limits)
    tcp_base = session.planner.base_pose.inv() * tcp_pose_world
    goal = np.concatenate([np.asarray(tcp_base.p), np.asarray(tcp_base.q)])
    status, results = planner.IK(goal, qpos_full, n_init_qpos=40)
    best = None
    if status == "Success" and results:
        cur = qpos_full[:n_arm]
        best = min(results, key=lambda q: np.linalg.norm(q[:n_arm] - cur))
    elif use_planner_fallback:
        result = session.planner.move_to_pose_with_screw(
            tcp_pose_world, dry_run=True)
        if result == -1:
            result = session.planner.move_to_pose_with_RRTConnect(
                tcp_pose_world, dry_run=True)
        if result != -1:
            best = result["position"][-1]
    if best is None:
        return False
    new_q = qpos_full.copy()
    new_q[:n_arm] = best[:n_arm]
    base.agent.robot.set_qpos(torch.from_numpy(new_q).float().unsqueeze(0))
    session.gripper_state = 1  # OPEN
    session.settle(6)
    return True


def _capture_sensor(base, sensor_name: str):
    """返回 rgb uint8 (H,W,3)、seg int (H,W)。"""
    sensor = base.scene.sensors[sensor_name]
    base.scene.update_render()
    sensor.capture()
    obs = sensor.get_obs(rgb=True, depth=False, position=False, segmentation=True)
    to_np = lambda t: np.asarray(t[0].cpu() if hasattr(t, "cpu") else t[0])
    rgb = to_np(obs["rgb"]).astype(np.uint8)
    seg = to_np(obs["segmentation"]).astype(np.int32)
    if seg.ndim == 3:
        seg = seg[..., 0]
    return rgb, seg


def capture_hand(base):
    return _capture_sensor(base, "hand_camera")


def set_free_camera_pose(base, cam_world: sapien.Pose) -> None:
    """世界系自由相机（复用 front_camera 传感器，不挂载机械臂）。"""
    base.scene.sensors["front_camera"].camera.set_local_pose(cam_world)


def capture_free(base):
    return _capture_sensor(base, "front_camera")


def sample_free_target(rng: np.random.Generator) -> np.ndarray:
    """工作区中心 ±5cm 抖动。"""
    c = DESK_DEPLOY_TARGET.copy()
    c[0] += float(rng.uniform(-0.05, 0.05))
    c[1] += float(rng.uniform(-0.05, 0.05))
    c[2] = float(rng.uniform(0.02, 0.08))
    return c


def sample_free_view(rng: np.random.Generator, target: np.ndarray):
    """desk_v4 部署中心邻域：±35°、距离 0.8~1.2×、高度 ±0.15m。"""
    deploy_delta = DESK_DEPLOY_EYE - DESK_DEPLOY_TARGET
    deploy_dist = float(np.linalg.norm(deploy_delta))
    deploy_azim = math.degrees(math.atan2(deploy_delta[1], deploy_delta[0]))
    azim_deg = deploy_azim + float(rng.uniform(*DESK_AZIM_DEG))
    dist = deploy_dist * float(rng.uniform(*DESK_DIST_FRAC))
    eye_z = float(DESK_DEPLOY_EYE[2] + rng.uniform(*DESK_HEIGHT_DELTA_M))
    azim = math.radians(azim_deg)
    dz = eye_z - target[2]
    horiz_sq = dist * dist - dz * dz
    if horiz_sq < 0.01:
        return None
    horiz = math.sqrt(horiz_sq)
    eye = np.array([
        target[0] + horiz * math.cos(azim),
        target[1] + horiz * math.sin(azim),
        eye_z,
    ], dtype=np.float64)
    delta = eye - target
    actual_dist = float(np.linalg.norm(delta))
    elev = math.degrees(math.atan2(delta[2], np.linalg.norm(delta[:2]) + 1e-9))
    actual_azim = math.degrees(math.atan2(delta[1], delta[0]))
    if not (deploy_azim + DESK_AZIM_DEG[0] - 1.0
            <= actual_azim
            <= deploy_azim + DESK_AZIM_DEG[1] + 1.0):
        return None
    if not (deploy_dist * DESK_DIST_FRAC[0] - 0.05
            <= actual_dist
            <= deploy_dist * DESK_DIST_FRAC[1] + 0.05):
        return None
    if not (DESK_DEPLOY_EYE[2] + DESK_HEIGHT_DELTA_M[0] - 0.02
            <= eye[2]
            <= DESK_DEPLOY_EYE[2] + DESK_HEIGHT_DELTA_M[1] + 0.02):
        return None
    return eye, target, actual_dist, elev, actual_azim


def exact_desk_view():
    """desk_v4 生产 front 精确位姿；每帧仍使用独立随机布局。"""
    eye = DESK_DEPLOY_EYE.copy()
    target = DESK_DEPLOY_TARGET.copy()
    dist, elev, azim = measure_cam_geometry_from_eye(eye, target)
    return eye, target, dist, elev, azim


def measure_cam_geometry_from_eye(eye: np.ndarray, target: np.ndarray):
    delta = eye - target
    dist = float(np.linalg.norm(delta))
    elev = math.degrees(math.atan2(delta[2], np.linalg.norm(delta[:2]) + 1e-9))
    azim = math.degrees(math.atan2(delta[1], delta[0]))
    return dist, elev, azim


def measure_cam_geometry(base, target: np.ndarray):
    """从手眼相机位姿测到 target 的距离 / 俯角 / 方位角（度）。"""
    hand = base.agent.robot.links_map["panda_hand"].pose.sp
    cam_world = hand * CAM_LOCAL
    eye = np.asarray(cam_world.p, dtype=np.float64)
    delta = eye - target
    dist = float(np.linalg.norm(delta))
    elev = math.degrees(math.atan2(delta[2], np.linalg.norm(delta[:2]) + 1e-9))
    azim = math.degrees(math.atan2(delta[1], delta[0]))  # [-180, 180]
    return dist, elev, azim, eye


def _rescan_class_counts(out: Path, class_names: list[str]) -> Counter:
    counts: Counter = Counter()
    for lp in sorted((out / "labels").glob("*.txt")):
        counts.update(count_instances(
            [ln for ln in lp.read_text().splitlines() if ln.strip()],
            class_names=class_names))
    return counts


def _merge_histogram(old_counts: list[int] | None, values: list[float],
                     edges: list[int]) -> list[int]:
    new_counts, _ = np.histogram(np.asarray(values, dtype=np.float64), bins=edges)
    if old_counts is None:
        return [int(x) for x in new_counts]
    if len(old_counts) != len(new_counts):
        raise ValueError(f"方位直方图桶数不一致: {len(old_counts)} vs {len(new_counts)}")
    return [int(a) + int(b) for a, b in zip(old_counts, new_counts)]


def finalize_merged_stats(
    out: Path,
    batch_distances: list[float],
    batch_elevations: list[float],
    batch_azimuths: list[float],
    n_batch: int,
    n_attempts: int,
    *,
    collection_mode: str,
    class_names: list[str],
) -> dict:
    """追加采集后重扫全库并合并 stats.json（方位直方图等）。"""
    out = Path(out)
    n_total = len(list((out / "images").glob("*.png")))
    class_counts = _rescan_class_counts(out, class_names)

    old_stats: dict = {}
    stats_path = out / "stats.json"
    if stats_path.exists():
        old_stats = json.loads(stats_path.read_text())

    dist = np.asarray(batch_distances, dtype=np.float64)
    elev = np.asarray(batch_elevations, dtype=np.float64)
    azim = np.asarray(batch_azimuths, dtype=np.float64)

    old_azim = (old_stats.get("azimuth_deg") or {}).get("histogram_45deg", {})
    merged_azim_counts = _merge_histogram(
        old_azim.get("counts"), batch_azimuths, AZIM_HIST_EDGES)

    def _hist(arr, edges):
        if arr.size == 0:
            return {"edges": edges, "counts": [0] * (len(edges) - 1)}
        counts, _ = np.histogram(arr, bins=edges)
        return {"edges": list(edges), "counts": [int(x) for x in counts]}

    names = list(class_names)

    stats = {
        "n_frames": n_total,
        "n_attempts": int(old_stats.get("n_attempts", 0)) + n_attempts,
        "n_ik_ok": int(old_stats.get("n_ik_ok", 0)),
        "ik_success_rate": old_stats.get("ik_success_rate", 0.0),
        "instances_per_class": {
            k: int(class_counts.get(k, 0)) for k in names
        },
        "distance_m": _hist(dist, [0.3, 0.45, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3]),
        "elevation_deg": _hist(elev, [20, 30, 40, 50, 60, 70, 80]),
        "azimuth_deg": {
            "mean": float(np.mean(azim)) if azim.size else None,
            "histogram_45deg": {
                "edges": AZIM_HIST_EDGES,
                "counts": merged_azim_counts,
            },
        },
        "class_names": names,
        "last_batch": {
            "mode": collection_mode,
            "n_frames": n_batch,
            "n_attempts": n_attempts,
        },
    }
    if dist.size:
        stats["distance_m"]["mean"] = float(dist.mean())
        stats["distance_m"]["min"] = float(dist.min())
        stats["distance_m"]["max"] = float(dist.max())
    if elev.size:
        stats["elevation_deg"]["mean"] = float(elev.mean())
        stats["elevation_deg"]["min"] = float(elev.min())
        stats["elevation_deg"]["max"] = float(elev.max())
    if azim.size:
        stats["azimuth_deg"]["min"] = float(azim.min())
        stats["azimuth_deg"]["max"] = float(azim.max())
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    return stats


def collect_free_camera(args):
    """部署位标定采集：自由相机在 front_camera 视角域采样，不经 IK。"""
    import os
    os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    scene = getattr(args, "scene", "desk")
    layout = getattr(args, "layout", None)
    class_names, actor_map = _class_maps(scene, layout=layout)

    print(f"部署位标定采集 scene={scene} layout={layout} free_camera=True "
          f"random_layout={args.random_layout} …")
    kw = dict(seed=args.seed)
    if scene == "desk":
        kw.update(spawn_noise=args.spawn_noise, wrist_camera=False,
                  random_layout=args.random_layout)
    elif scene == "conveyor":
        kw.update(collect_layout=True)
        if layout:
            kw["layout"] = layout
    _, env, session = build_scene(scene, **kw)
    base = env.unwrapped
    assert "front_camera" in base.scene.sensors, "front_camera 未挂载"
    seg_lookup = build_actor_seg_lookup(base.segmentation_id_map, actor_map)
    print(f"可标注 seg id → class: {seg_lookup}")

    distances: list[float] = []
    elevations: list[float] = []
    azimuths: list[float] = []
    overlay_paths: list[Path] = []
    class_counts: Counter = Counter()
    mask_pixel_areas: list[int] = []
    n_ok = 0
    n_attempts = 0
    exact_deploy = bool(getattr(args, "exact_deploy_pose", False))
    edge_bias = bool(getattr(args, "conveyor_edge_bias", False))
    layout_every = 1 if exact_deploy else max(1, args.views_per_layout)
    min_mask_px = getattr(args, "min_mask_pixels", CONVEYOR_MIN_MASK_PX)
    min_class_inst = getattr(args, "min_class_instances", CONVEYOR_MIN_CLASS_INSTANCES)
    enforce_class_quota = scene == "conveyor" and min_class_inst > 0

    def _class_targets_met() -> bool:
        if not enforce_class_quota:
            return True
        return all(class_counts.get(c, 0) >= min_class_inst for c in class_names)

    start_idx = 0
    if args.append:
        existing = sorted((out / "images").glob("*.png")) if (out / "images").exists() else []
        start_idx = len(existing)
        print(f"追加模式：已有 {start_idx} 帧，新帧从 {start_idx:05d} 起")
    else:
        for sub in ("images", "labels", "overlays"):
            d = out / sub
            if d.is_dir():
                for p in d.glob("*"):
                    p.unlink()

    max_attempts = max(args.frames, 1) * args.max_tries_per_frame
    if scene == "conveyor":
        max_attempts = max(max_attempts, args.frames * args.max_tries_per_frame * 3)
    while ((n_ok < args.frames or not _class_targets_met()) and n_attempts < max_attempts):
        if n_ok % layout_every == 0:
            env.reset(seed=int(rng.integers(0, 1_000_000_000)))
            session.sync_after_reset()
            if scene == "conveyor":
                session.settle(24)
                if edge_bias:
                    bias_conveyor_edge_layout(base, rng)
                    session.settle(8)
                if hasattr(base, "collect_layout_overlap") and base.collect_layout_overlap():
                    n_attempts += 1
                    continue
            else:
                session.settle(16 if args.random_layout else 6)
            seg_lookup = build_actor_seg_lookup(base.segmentation_id_map, actor_map)

        if scene == "conveyor":
            sampled = (exact_conveyor_view() if exact_deploy else
                       sample_conveyor_view(rng, sample_conveyor_target(rng)))
            n_attempts += 1
            if sampled is None:
                continue
            eye, target, dist, elev, azim = sampled
            cam_ms = sapien_utils.look_at(eye.tolist(), target.tolist())
            cam_world = _to_sapien_pose(cam_ms)
            set_free_camera_pose(base, cam_world)
        else:
            target = DESK_DEPLOY_TARGET.copy() if exact_deploy else sample_free_target(rng)
            sampled = exact_desk_view() if exact_deploy else sample_free_view(rng, target)
            n_attempts += 1
            if sampled is None:
                continue
            eye, target, dist, elev, azim = sampled
            cam_ms = sapien_utils.look_at(eye.tolist(), target.tolist())
            cam_world = _to_sapien_pose(cam_ms)
            set_free_camera_pose(base, cam_world)
            dist, elev, azim = measure_cam_geometry_from_eye(
                np.asarray(cam_world.p, dtype=np.float64), target)

        rgb, seg = capture_free(base)
        if scene == "conveyor":
            ok_frame, areas = validate_conveyor_frame(
                seg, seg_lookup, min_mask_px=min_mask_px,
                allow_border=edge_bias)
            if not ok_frame:
                continue
            mask_pixel_areas.extend(areas)
        lines = mask_to_yolo_polygons(
            seg, seg_lookup,
            min_pixels=min_mask_px if scene == "conveyor" else 30)
        if len(lines) < args.min_instances:
            continue
        if edge_bias:
            present = {int(line.split()[0]) for line in lines}
            if present != set(range(len(class_names))):
                continue
            if not any(_line_at_horizontal_edge(line) for line in lines):
                continue

        stem = f"{start_idx + n_ok:05d}"
        ov = None
        if args.pilot or (n_ok < args.overlay_limit):
            ov = overlay_masks(rgb, seg, seg_lookup, class_names=class_names)
        write_yolo_sample(out, stem, rgb, lines, overlay=ov)
        if ov is not None:
            overlay_paths.append(out / "overlays" / f"{stem}.png")

        class_counts.update(count_instances(lines, class_names=class_names))
        distances.append(dist)
        elevations.append(elev)
        azimuths.append(azim)
        n_ok += 1
        if n_ok % 50 == 0 or n_ok == args.frames or _class_targets_met():
            extra = ""
            if scene == "conveyor":
                extra = f"  实例 {dict(class_counts)}"
            print(f"  已采 {n_ok}/{args.frames}  尝试 {n_attempts}  "
                  f"距 {np.mean(distances):.2f}m  方位 {np.mean(azimuths):.1f}°{extra}")

    if args.append:
        stats = finalize_merged_stats(
            out, distances, elevations, azimuths, n_ok, n_attempts,
            collection_mode="free_camera_deploy",
            class_names=class_names,
        )
        print(f"（追加）本批 {n_ok} 帧，目录合计 {stats['n_frames']} 帧")
    else:
        final_counts = Counter()
        for lp in sorted((out / "labels").glob("*.txt")):
            final_counts.update(count_instances(
                [ln for ln in lp.read_text().splitlines() if ln.strip()],
                class_names=class_names))
        stats = summarize_stats(
            out, final_counts, distances, elevations, n_ok, n_attempts, 0,
            azimuths_deg=azimuths, class_names=class_names,
        )
        stats["collection_mode"] = "free_camera_deploy"
        if scene == "conveyor" and mask_pixel_areas:
            arr = np.asarray(mask_pixel_areas, dtype=np.float64)
            edges = [0, 300, 500, 800, 1200, 2000, 5000, 100000]
            counts, _ = np.histogram(arr, bins=edges)
            stats["mask_pixels"] = {
                "count": int(arr.size),
                "mean": float(arr.mean()),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "histogram": {"edges": edges, "counts": [int(x) for x in counts]},
            }
        (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))

    write_data_yaml(out, class_names=class_names)
    all_overlays = sorted((out / "overlays").glob("*.png")) if (out / "overlays").exists() else []
    if all_overlays:
        step = max(1, len(all_overlays) // 12)
        sheet_src = all_overlays[::step][:12]
    else:
        imgs = sorted((out / "images").glob("*.png"))
        step = max(1, len(imgs) // 12)
        sheet_src = imgs[::step][:12]
    if sheet_src:
        contact_sheet(sheet_src, out / "contact_sheet.jpg", cols=4)

    print("\n=== 部署位标定采集完成 ===")
    print(f"输出目录: {out.resolve()}")
    print(f"帧数: {stats['n_frames']}")
    print("每类实例:", stats["instances_per_class"])
    print("方位扇区(45°):", stats["azimuth_deg"]["histogram_45deg"]["counts"])
    env.close()
    return stats


def collect(args):
    import os
    os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    scene = getattr(args, "scene", "desk")
    if scene != "desk":
        raise SystemExit("腕装 IK 采集仅支持 --scene desk；流水线请用 --free-camera")
    class_names, actor_map = _class_maps(scene)

    print(f"构建桌面场景 wrist_camera=True random_layout={args.random_layout} "
          f"spawn_noise={args.spawn_noise} …")
    _, env, session = build_scene(
        "desk",
        seed=args.seed,
        spawn_noise=args.spawn_noise,
        wrist_camera=True,
        random_layout=args.random_layout,
    )
    base = env.unwrapped
    assert "hand_camera" in base.scene.sensors, "hand_camera 未挂载"
    t_hand_tcp = _hand_to_tcp(base)
    seg_lookup = build_actor_seg_lookup(base.segmentation_id_map, actor_map)
    print(f"可标注 seg id → class: {seg_lookup}")

    class_counts: Counter = Counter()
    distances: list[float] = []
    elevations: list[float] = []
    azimuths: list[float] = []
    azim_bin_counts = [0] * N_AZIM_BINS
    azim_cooldown = [0] * N_AZIM_BINS
    overlay_paths: list[Path] = []
    n_ok = 0
    n_ik = 0
    n_attempts = 0
    layout_every = max(1, args.views_per_layout)

    # 默认清空；--append 用于难方位补采
    start_idx = 0
    if args.append:
        existing = sorted((out / "images").glob("*.png")) if (out / "images").exists() else []
        start_idx = len(existing)
        print(f"追加模式：已有 {start_idx} 帧，新帧从 {start_idx:05d} 起")
    else:
        for sub in ("images", "labels", "overlays"):
            d = out / sub
            if d.is_dir():
                for p in d.glob("*"):
                    p.unlink()

    max_attempts = args.frames * args.max_tries_per_frame
    while n_ok < args.frames and n_attempts < max_attempts:
        # 每 N 个成功视角重置布局（随机打散 + 落稳）
        if n_ok % layout_every == 0:
            env.reset(seed=int(rng.integers(0, 1_000_000_000)))
            session.sync_after_reset()
            session.settle(16 if args.random_layout else 6)
            t_hand_tcp = _hand_to_tcp(base)
            seg_lookup = build_actor_seg_lookup(base.segmentation_id_map, actor_map)

        azim_bin = pick_azim_bin(
            rng, azim_bin_counts, azim_cooldown, allowed_bins=args.azim_bins)
        target = sample_target(base, rng)
        sampled = sample_view(rng, target, azim_bin)
        n_attempts += 1
        if sampled is None:
            azim_cooldown[azim_bin] = max(azim_cooldown[azim_bin], 40)
            continue
        eye, target, _, _, _ = sampled
        cam_ms = sapien_utils.look_at(eye.tolist(), target.tolist())
        cam_world = _to_sapien_pose(cam_ms)
        tcp_pose = cam_world_to_tcp(cam_world, t_hand_tcp)

        # 难方位（+x 半球，对齐部署 front）允许规划器回退
        hard_bin = azim_bin in (2, 3, 4, 5)
        if not try_ik_teleport(session, tcp_pose, use_planner_fallback=hard_bin):
            azim_cooldown[azim_bin] = max(azim_cooldown[azim_bin], 25)
            continue
        n_ik += 1

        dist, elev, azim, _ = measure_cam_geometry(base, target)
        # 距离仍对齐部署带；方位用实现值入桶
        if not (DIST_NEAR[0] - 0.05 <= dist <= DIST_DEPLOY[1] + 0.1):
            continue

        rgb, seg = capture_hand(base)
        lines = mask_to_yolo_polygons(seg, seg_lookup)
        if len(lines) < args.min_instances:
            continue

        stem = f"{start_idx + n_ok:05d}"
        ov = None
        if args.pilot or (n_ok < args.overlay_limit):
            ov = overlay_masks(rgb, seg, seg_lookup, class_names=class_names)
        write_yolo_sample(out, stem, rgb, lines, overlay=ov)
        if ov is not None:
            overlay_paths.append(out / "overlays" / f"{stem}.png")

        class_counts.update(count_instances(lines, class_names=class_names))
        distances.append(dist)
        elevations.append(elev)
        azimuths.append(azim)
        realized_bin = int(np.floor((azim + 180.0) / 45.0)) % N_AZIM_BINS
        azim_bin_counts[realized_bin] += 1
        n_ok += 1
        if n_ok % 50 == 0 or n_ok == args.frames:
            print(f"  已采 {n_ok}/{args.frames}  IK {n_ik}/{n_attempts}  "
                  f"距 {np.mean(distances):.2f}m  方位扇区 {azim_bin_counts}")

    # append 时重扫全库统计并合并方位直方图
    if args.append:
        stats = finalize_merged_stats(
            out, distances, elevations, azimuths, n_ok, n_attempts,
            collection_mode="wrist_ik",
            class_names=class_names,
        )
        stats["n_ik_ok"] = int(stats.get("n_ik_ok", 0)) + n_ik
        if stats["n_attempts"]:
            stats["ik_success_rate"] = stats["n_ik_ok"] / stats["n_attempts"]
        stats["append_azimuth_bins"] = azim_bin_counts
        (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        print(f"（追加）本批 {n_ok} 帧，目录合计 {stats['n_frames']} 帧")
    else:
        stats = summarize_stats(
            out, class_counts, distances, elevations, n_ok, n_attempts, n_ik,
            azimuths_deg=azimuths, class_names=class_names,
        )
    write_data_yaml(out, class_names=class_names)
    sheet_src = overlay_paths[:30] if overlay_paths else sorted(
        (out / "images").glob("*.png"))[:30]
    if sheet_src:
        contact_sheet(sheet_src, out / "contact_sheet.jpg", cols=5)
    print("\n=== 采集完成 ===")
    print(f"输出目录: {out.resolve()}")
    print(f"帧数: {stats['n_frames']}  IK成功率: {stats['ik_success_rate']:.2%}")
    print("每类实例:", stats["instances_per_class"])
    print("距离(m):", stats["distance_m"])
    print("方位扇区(45°):", stats["azimuth_deg"]["histogram_45deg"])
    env.close()
    return stats


def main():
    ap = argparse.ArgumentParser(description="腕装/自由相机 YOLO-seg 数据采集")
    ap.add_argument("--free-camera", action="store_true", dest="free_camera",
                    help="部署位标定：自由相机采样（不经 IK，补 +x 部署视角域）")
    ap.add_argument("--exact-deploy-pose", action="store_true",
                    dest="exact_deploy_pose",
                    help="流水线 holdout：固定为 r4 生产 front 位姿，布局仍随机")
    ap.add_argument("--conveyor-edge-bias", action="store_true",
                    dest="conveyor_edge_bias",
                    help="流水线补采：两类均衡置于 front 左右边缘并允许部分截断")
    ap.add_argument("--scene", type=str, default="desk", choices=("desk", "conveyor"))
    ap.add_argument("--layout", type=str, default=None, choices=("v1", "v2"),
                    help="流水线布局；v2=挂锁+夹钳/10件/3.5m/0.16盒。"
                         "正式采集须在 VIS 新图确认后进行")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--out", type=str, default="artifacts/dataset/desk_v3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--spawn-noise", type=float, default=0.0, dest="spawn_noise",
                    help="固定布局上的 xy 微扰；与 --random-layout 互斥时优先 random")
    ap.add_argument("--random-layout", action=argparse.BooleanOptionalAction,
                    default=True, dest="random_layout",
                    help="可抓物全桌打散+随机姿态（默认开，防场景过拟合）")
    ap.add_argument("--views-per-layout", type=int, default=2, dest="views_per_layout",
                    help="同一布局采几个视角后重置（随机布局建议 1~2）")
    ap.add_argument("--pilot", action="store_true", help="全部帧写 overlays")
    ap.add_argument("--overlay-limit", type=int, default=24,
                    help="非 pilot 时最多写多少张 overlay")
    ap.add_argument("--min-instances", type=int, default=2, dest="min_instances")
    ap.add_argument("--min-mask-pixels", type=int, default=CONVEYOR_MIN_MASK_PX,
                    dest="min_mask_pixels",
                    help="流水线质量门：单件掩码最小像素（默认 300）")
    ap.add_argument("--min-class-instances", type=int, default=CONVEYOR_MIN_CLASS_INSTANCES,
                    dest="min_class_instances",
                    help="流水线每类实例总数下限（默认 400）")
    ap.add_argument("--max-tries-per-frame", type=int, default=60,
                    dest="max_tries_per_frame",
                    help="每帧最大尝试次数（全方位采样 IK 失败更多，默认 60）")
    ap.add_argument("--append", action="store_true",
                    help="追加到已有数据集（不清空 images/labels）")
    ap.add_argument("--azim-bins", type=str, default=None,
                    help="只采这些方位扇区，逗号分隔 0-7（如 2,3,4,5 补部署侧）")
    args = ap.parse_args()
    if args.azim_bins:
        args.azim_bins = [int(x) for x in args.azim_bins.split(",")]
    else:
        args.azim_bins = None
    if args.scene == "conveyor":
        args.min_instances = 1
    if args.exact_deploy_pose and not args.free_camera:
        ap.error("--exact-deploy-pose 仅支持 --free-camera")
    if args.conveyor_edge_bias and not (args.free_camera and args.scene == "conveyor"):
        ap.error("--conveyor-edge-bias 仅支持 --free-camera --scene conveyor")
    if args.free_camera:
        collect_free_camera(args)
    else:
        collect(args)


if __name__ == "__main__":
    main()
