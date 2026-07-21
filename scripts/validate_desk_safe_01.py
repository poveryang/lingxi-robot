#!/usr/bin/env python3
"""DESK-SAFE-01 布局、质量、双相机与分辨率冻结证据。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import imageio.v2 as iio
import numpy as np

os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

from lingxi.scene.registry import build_scene
from lingxi.scene.world_model import PICKABLE_IDS
from lingxi.simulation.desk_scene import (
    BIN_LAYOUT,
    BIN_INNER_HALF,
    BIN_WALL_HALF_T,
    YCB_IDS,
    _sat_separated,
)
from lingxi.simulation.layout_sampling import obb_corners_xy, ycb_xy_half_extents
from lingxi.skills.core import _compute_grasp_pose

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/images/desk-safe-01"
LOG = ROOT / "artifacts/logs/desk-safe-01"
OBJECTS = ("gelatin_box_01", "banana_01", "apple_01", "safe_can_01", "plate_01")
SEEDS = (42, 43, 44)


def _capture(base, name: str):
    sensor = base.scene.sensors[name]
    base.scene.update_render()
    sensor.capture()
    obs = sensor.get_obs(rgb=True, depth=False, position=False, segmentation=True)
    to_np = lambda x: np.asarray(x[0].cpu() if hasattr(x, "cpu") else x[0])
    rgb = to_np(obs["rgb"]).astype(np.uint8)
    seg = to_np(obs["segmentation"]).astype(np.int32)
    return rgb, seg[..., 0] if seg.ndim == 3 else seg


def _name_to_sid(base):
    return {
        getattr(actor, "name", ""): int(sid)
        for sid, actor in base.segmentation_id_map.items()
        if getattr(actor, "name", None)
    }


def _mask_stats(base, seg, names):
    h, w = seg.shape
    ids = _name_to_sid(base)
    out = {}
    for name in names:
        ys, xs = np.nonzero(seg == ids.get(name, -1))
        if not len(xs):
            out[name] = {"visible": False, "pixels": 0, "margin_min_px": None}
            continue
        margins = [int(xs.min()), int(ys.min()), int(w - 1 - xs.max()),
                   int(h - 1 - ys.max())]
        out[name] = {
            "visible": True,
            "pixels": int(len(xs)),
            "area_fraction": float(len(xs) / (w * h)),
            "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "margin_min_px": min(margins),
        }
    return out


def _yaw(q):
    w, x, y, z = np.asarray(q, dtype=float)
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _layout_gate(base):
    corners = {}
    for oid in OBJECTS:
        entry = base._ycb_db[YCB_IDS[oid]]
        half = ycb_xy_half_extents(entry["bbox"], entry.get("scales", [1.0])[0])
        pose = base.objects[oid].pose.sp
        corners[oid] = obb_corners_xy(
            np.asarray(pose.p[:2]), half[0], half[1], _yaw(pose.q))
    outer = BIN_INNER_HALF + 2 * BIN_WALL_HALF_T
    for bid, xy in BIN_LAYOUT.items():
        corners[bid] = obb_corners_xy(np.asarray(xy), outer, outer, 0.0)
    overlaps = []
    names = list(corners)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            if not _sat_separated(corners[left], corners[right], min_gap=0.0):
                overlaps.append([left, right])
    return {"passed": not overlaps, "overlaps": overlaps}


def _reachability(session):
    rows = {}
    for oid in OBJECTS:
        if oid not in PICKABLE_IDS:
            rows[oid] = {"pickable": False, "reachable": None}
            continue
        pose = _compute_grasp_pose(session, session.base_env.objects[oid])
        result = session.planner.move_to_pose_with_screw(pose, dry_run=True)
        method = "screw"
        if result == -1:
            result = session.planner.move_to_pose_with_RRTConnect(pose, dry_run=True)
            method = "rrt"
        rows[oid] = {"pickable": True, "reachable": result != -1, "method": method}
    return rows


def _build_resolution(width, height):
    _, env, session = build_scene(
        "desk", seed=42, front_width=width, front_height=height)
    session.settle(30)
    base = env.unwrapped
    rgb, seg = _capture(base, "front_camera")
    stats = _mask_stats(base, seg, OBJECTS)
    cam = base.scene.sensors["front_camera"].camera
    row = {
        "width": int(cam.width), "height": int(cam.height), "fovy": float(cam.fovy),
        "objects": stats,
    }
    env.close()
    return rgb, row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.mkdir(parents=True, exist_ok=True)
    front_640, low = _build_resolution(640, 480)
    front_960, high = _build_resolution(960, 720)
    iio.imwrite(OUT / "front_640x480.png", front_640)
    iio.imwrite(OUT / "front_960x720.png", front_960)

    seed_rows = []
    render = None
    render_stats = None
    physics = None
    render_camera = None
    for seed in SEEDS:
        _, env, session = build_scene(
            "desk", seed=seed, random_layout=True, review_camera=(seed == 42))
        session.settle(30)
        base = env.unwrapped
        if seed == 42:
            render, render_seg = _capture(base, "review_camera")
            render_stats = _mask_stats(
                base, render_seg, (*OBJECTS, "left_bin_01", "right_bin_01"))
            physics = base.runtime_physics
            cam = base.scene.sensors["review_camera"].camera
            render_camera = {
                "width": int(cam.width), "height": int(cam.height),
                "fovy": float(cam.fovy),
            }
        layout = _layout_gate(base)
        reach = _reachability(session)
        seed_rows.append({
            "seed": seed, "layout": layout, "reachability": reach,
            "passed": layout["passed"] and all(
                v["reachable"] is not False for v in reach.values()),
        })
        env.close()
    iio.imwrite(OUT / "render_960x720.png", render)

    high_to_low = cv2.resize(front_960, (640, 480), interpolation=cv2.INTER_AREA)
    source_diff = float(np.mean(np.abs(
        front_640.astype(np.int16) - high_to_low.astype(np.int16))))
    # 同为 4:3 且 YOLO imgsz=640；若 640 已让五类完整可见，则选择较小生产源。
    low_all_visible = all(v["visible"] and v["margin_min_px"] >= 8
                          for v in low["objects"].values())
    chosen = "640x480" if low_all_visible else "960x720"

    render_small = cv2.resize(render, (640, 480), interpolation=cv2.INTER_AREA)
    sheet = np.concatenate([render_small, front_640], axis=1)
    iio.imwrite(OUT / "desk_safe_01_render_front.png", sheet)

    report = {
        "task": "DESK-SAFE-01",
        "front_pose": {"eye": [0.55, 0.0, 0.72], "target": [-0.05, 0.0, 0.05]},
        "render_pose": {"eye": [0.95, -0.70, 0.78], "target": [-0.05, 0.0, 0.06]},
        "front_resolution_comparison": {
            "low": low, "high": high, "high_downsample_mae": source_diff,
            "chosen_production": chosen,
            "reason": "五类在640源均完整且YOLO输入imgsz=640" if chosen == "640x480"
                      else "640源存在裁切/边缘风险",
        },
        "render_camera": render_camera,
        "render_objects": render_stats,
        "runtime_physics": physics,
        "seeds": seed_rows,
        "passed": (
            chosen == "640x480"
            and all(v["visible"] for v in render_stats.values())
            and all(row["passed"] for row in seed_rows)
        ),
        "images": {
            "confirmation": str(OUT / "desk_safe_01_render_front.png"),
            "render": str(OUT / "render_960x720.png"),
            "front_640": str(OUT / "front_640x480.png"),
            "front_960": str(OUT / "front_960x720.png"),
        },
    }
    path = LOG / "layout_camera_gate.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
