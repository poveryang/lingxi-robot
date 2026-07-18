#!/usr/bin/env python
"""P2：腕装相机多视角采集 + 仿真实例分割 → YOLO-seg 存档。

用法：
  uv run python scripts/collect_dataset.py --frames 20 --pilot
  uv run python scripts/collect_dataset.py --frames 500 --out artifacts/dataset/desk_v1
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import sapien
import torch

from lingxi.perception.dataset import (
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


def capture_hand(base):
    """返回 rgb uint8 (H,W,3)、seg int (H,W)。"""
    sensor = base.scene.sensors["hand_camera"]
    base.scene.update_render()
    sensor.capture()
    obs = sensor.get_obs(rgb=True, depth=False, position=False, segmentation=True)
    to_np = lambda t: np.asarray(t[0].cpu() if hasattr(t, "cpu") else t[0])
    rgb = to_np(obs["rgb"]).astype(np.uint8)
    seg = to_np(obs["segmentation"]).astype(np.int32)
    if seg.ndim == 3:
        seg = seg[..., 0]
    return rgb, seg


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


def collect(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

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
    seg_lookup = build_actor_seg_lookup(base.segmentation_id_map)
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
            seg_lookup = build_actor_seg_lookup(base.segmentation_id_map)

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
            ov = overlay_masks(rgb, seg, seg_lookup)
        write_yolo_sample(out, stem, rgb, lines, overlay=ov)
        if ov is not None:
            overlay_paths.append(out / "overlays" / f"{stem}.png")

        class_counts.update(count_instances(lines))
        distances.append(dist)
        elevations.append(elev)
        azimuths.append(azim)
        realized_bin = int(np.floor((azim + 180.0) / 45.0)) % N_AZIM_BINS
        azim_bin_counts[realized_bin] += 1
        n_ok += 1
        if n_ok % 50 == 0 or n_ok == args.frames:
            print(f"  已采 {n_ok}/{args.frames}  IK {n_ik}/{n_attempts}  "
                  f"距 {np.mean(distances):.2f}m  方位扇区 {azim_bin_counts}")

    # append 时重扫全库统计
    if args.append:
        class_counts = Counter()
        for lp in sorted((out / "labels").glob("*.txt")):
            class_counts.update(count_instances(
                [ln for ln in lp.read_text().splitlines() if ln.strip()]))
        n_total = len(list((out / "images").glob("*.png")))
        print(f"（追加）本批 {n_ok} 帧，目录合计约 {n_total} 帧")
        stats = summarize_stats(
            out, class_counts, distances, elevations, n_total, n_attempts, n_ik,
            azimuths_deg=azimuths,
        )
        stats["note"] = "azimuth/distance 直方图仅含本批补采；instances 为全库"
        stats["append_batch_frames"] = n_ok
        stats["append_azimuth_bins"] = azim_bin_counts
        (out / "stats.json").write_text(
            __import__("json").dumps(stats, indent=2, ensure_ascii=False))
    else:
        stats = summarize_stats(
            out, class_counts, distances, elevations, n_ok, n_attempts, n_ik,
            azimuths_deg=azimuths,
        )
    write_data_yaml(out)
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
    ap = argparse.ArgumentParser(description="腕装相机 YOLO-seg 数据采集")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--out", type=str, default="artifacts/dataset/desk_pilot")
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
    collect(args)


if __name__ == "__main__":
    main()
