#!/usr/bin/env python
"""流水线生产默认 v2 的料盒净空、相机边距与抓放 readback。

约束：3.5m / 10件 / front high_near / inner=0.16 不变；禁止缩皮带或减 inner。
优先 bin x≤-0.34（相对 belt 左缘 ≥0.02m 净空），扫描 y 使两盒 front margin≥8px；
验证静态 AABB vs belt/deck/rail、9 点 IK、两类各 5 yaw + 隔离抓放。

  CUDA_VISIBLE_DEVICES=2 uv run python scripts/spike_conveyor_bin_clearance.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import sapien

os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

from mani_skill.utils import sapien_utils

from lingxi.scene.registry import build_scene
from lingxi.simulation.conveyor_layout import LAYOUT_V2, bin_release_grid
from lingxi.skills.core import (
    CARRY_Z,
    RELEASE_Z,
    _compute_grasp_pose,
    pick,
    place_in,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "artifacts/logs/vis-01-spread"
OUT_DIR = ROOT / "artifacts/logs/conv-01-fix-a"
CAND_PATH = SOURCE_DIR / "candidates.json"
OUT_JSON = OUT_DIR / "production_v2_readback.json"
BORDER_PX = 8
YAWS = [0.0, math.pi / 2, math.pi, -math.pi / 2, math.pi / 4]
PANDA_BASE_XY = np.array([-0.615, 0.0], dtype=np.float64)
FOV_ATOL = 1e-4

# 几何（与 desk_scene._build_bin + LAYOUT_V2 一致）
INNER = 0.16
WALL_T = 0.005  # BIN_WALL_HALF_T
OUTER_HALF = INNER + 2 * WALL_T  # 0.17
BELT_X_CENTER = 0.05
BELT_X_HALF = 0.20
BELT_X_EXTENT = (BELT_X_CENTER - BELT_X_HALF, BELT_X_CENTER + BELT_X_HALF)  # [-0.15,0.25]
MIN_CLEARANCE = 0.02
DECK_TOP_Z = 0.01  # deck center=-0.005, half_z=0.015
BIN_Z = DECK_TOP_Z  # 盒底与金属台面顶面相切，避免原先下沉 10mm
MAX_BIN_X = -(BELT_X_HALF - BELT_X_CENTER) - OUTER_HALF - MIN_CLEARANCE
# -0.15 - 0.17 - 0.02 = -0.34
assert abs(MAX_BIN_X - (-0.34)) < 1e-9, MAX_BIN_X


def _yaw_quat(yaw: float) -> list[float]:
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]


def _radial_m(xy) -> float:
    return float(np.linalg.norm(np.asarray(xy[:2]) - PANDA_BASE_XY))


def _aabb_overlap_xy(a_c, a_h, b_c, b_h) -> tuple[bool, float]:
    """返回 (overlap?, overlap_depth_m)；无交叠时 depth=0。"""
    dx = a_h[0] + b_h[0] - abs(a_c[0] - b_c[0])
    dy = a_h[1] + b_h[1] - abs(a_c[1] - b_c[1])
    if dx > 0 and dy > 0:
        return True, float(min(dx, dy))
    return False, 0.0


def _static_clearance(bin_xy: dict, ly) -> dict:
    cy = (ly.belt_y_range[0] + ly.belt_y_range[1]) / 2
    half_len = (ly.belt_y_range[1] - ly.belt_y_range[0]) / 2
    obstacles = {
        "belt": {
            "center": [ly.belt_x_center, cy],
            "half": [ly.belt_x_half, half_len],
        },
        "deck": {
            "center": [-0.12, cy],
            "half": [0.65, half_len + 0.15],
        },
        "rail_l": {
            "center": [ly.belt_x_center - ly.belt_x_half, cy],
            "half": [0.01, half_len],
        },
        "rail_r": {
            "center": [ly.belt_x_center + ly.belt_x_half, cy],
            "half": [0.01, half_len],
        },
    }
    rows = {}
    any_hit = False
    for bid, xy in bin_xy.items():
        bx, by = float(xy[0]), float(xy[1])
        bin_c, bin_h = [bx, by], [OUTER_HALF, OUTER_HALF]
        hits = {}
        for name, ob in obstacles.items():
            ov, depth = _aabb_overlap_xy(bin_c, bin_h, ob["center"], ob["half"])
            # deck 故意铺满工作区，与料盒 xy 重叠不视为穿皮带；只报 belt/rail
            if name == "deck":
                hits[name] = {
                    "overlap_xy": ov, "depth_m": depth,
                    "note": "deck is full work surface; xy overlap expected, not belt penetration",
                    "counts_as_fail": False,
                }
                continue
            hits[name] = {"overlap_xy": ov, "depth_m": depth, "counts_as_fail": ov}
            if ov:
                any_hit = True
        # belt 左缘净空
        bin_right = bx + OUTER_HALF
        belt_left = BELT_X_EXTENT[0]
        clearance = belt_left - bin_right
        rows[bid] = {
            "bin_xy": [bx, by],
            "outer_half": OUTER_HALF,
            "bin_x_extent": [bx - OUTER_HALF, bx + OUTER_HALF],
            "belt_x_extent": list(BELT_X_EXTENT),
            "clearance_to_belt_left_m": float(clearance),
            "clearance_ok": clearance >= MIN_CLEARANCE - 1e-9,
            "obstacles": hits,
        }
        if clearance < MIN_CLEARANCE - 1e-9:
            any_hit = True
    return {
        "ok": not any_hit and all(r["clearance_ok"] for r in rows.values()),
        "inner_half": INNER,
        "outer_half": OUTER_HALF,
        "max_bin_x_for_clearance": MAX_BIN_X,
        "bins": rows,
    }


def _inject_front(base, front: dict) -> dict:
    want_fov = float(front["fov"])
    want_w, want_h = int(front["width"]), int(front["height"])
    pose = sapien_utils.look_at(eye=front["eye"], target=front["target"])
    cam = base.scene.sensors["front_camera"].camera
    cam.set_local_pose(pose.sp)
    cam.set_fovy(want_fov)
    got = float(cam.fovy), int(cam.width), int(cam.height)
    ok = (abs(got[0] - want_fov) <= FOV_ATOL
          and got[1] == want_w and got[2] == want_h)
    return {
        "ok": ok,
        "requested": {"fov": want_fov, "w": want_w, "h": want_h},
        "readback": {"fov": got[0], "w": got[1], "h": got[2]},
    }


def _capture_seg(base):
    sensor = base.scene.sensors["front_camera"]
    base.scene.update_render()
    sensor.capture()
    obs = sensor.get_obs(rgb=True, depth=False, position=False, segmentation=True)
    to_np = lambda t: np.asarray(t[0].cpu() if hasattr(t, "cpu") else t[0])
    rgb = to_np(obs["rgb"]).astype(np.uint8)
    seg = to_np(obs["segmentation"])
    if seg.ndim == 3:
        seg = seg[..., 0]
    return rgb, seg.astype(np.int32)


def _seg_id(base, name: str) -> int | None:
    id_map = getattr(base, "segmentation_id_map", None) or {}
    for sid, actor in id_map.items():
        if getattr(actor, "name", None) == name:
            return int(sid)
    actor = base.objects.get(name)
    if actor is None:
        return None
    psid = getattr(actor, "per_scene_id", None)
    if psid is None:
        return None
    arr = np.asarray(psid.cpu() if hasattr(psid, "cpu") else psid).reshape(-1)
    return int(arr[0]) if arr.size else None


def _bin_front_margin(base, bid: str) -> dict:
    rgb, seg = _capture_seg(base)
    h, w = rgb.shape[:2]
    sid = _seg_id(base, bid)
    if sid is None:
        return {"ok": False, "first_fail": "no_seg_id", "margin_min_px": None}
    ys, xs = np.nonzero(seg == sid)
    if len(xs) == 0:
        return {"ok": False, "first_fail": "zero_mask", "n_pixels": 0,
                "margin_min_px": None, "image_wh": [w, h]}
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    margins = {
        "left": x0, "right": w - 1 - x1,
        "top": y0, "bottom": h - 1 - y1,
    }
    mmin = int(min(margins.values()))
    return {
        "ok": mmin >= BORDER_PX,
        "n_pixels": int(len(xs)),
        "bbox": [x0, y0, x1, y1],
        "margins_px": margins,
        "margin_min_px": mmin,
        "image_wh": [w, h],
        "seg_id": sid,
    }


def _ik_ok(session, pose: sapien.Pose) -> tuple[bool, str]:
    r = session.planner.move_to_pose_with_screw(pose, dry_run=True)
    if r != -1:
        return True, "screw"
    r = session.planner.move_to_pose_with_RRTConnect(pose, dry_run=True)
    if r != -1:
        return True, "rrt"
    return False, "ik_fail"


def check_bin_spots(session, bin_id: str, inner: float) -> dict:
    rows = []
    first_fail = None
    bin_pos = session.base_env.objects[bin_id].pose.sp.p
    tcp_q = session.base_env.agent.tcp.pose.sp.q
    for dx, dy in bin_release_grid(inner)[:9]:
        x, y = float(bin_pos[0] + dx), float(bin_pos[1] + dy)
        over = sapien.Pose([x, y, CARRY_Z], tcp_q)
        rel = sapien.Pose([x, y, RELEASE_Z], tcp_q)
        ok_o, how_o = _ik_ok(session, over)
        ok_r, how_r = (False, "skipped") if not ok_o else _ik_ok(session, rel)
        row = {
            "offset": [dx, dy], "xy": [x, y],
            "ok": ok_o and ok_r,
            "ik_over": ok_o, "ik_release": ok_r,
        }
        if not row["ok"] and first_fail is None:
            first_fail = row
        rows.append(row)
    n_ok = sum(1 for r in rows if r["ok"])
    return {
        "bin_id": bin_id,
        "bin_xy": [float(bin_pos[0]), float(bin_pos[1])],
        "n_spots": len(rows),
        "n_ok": n_ok,
        "all_ok": n_ok == 9,
        "first_fail": first_fail,
        "spots": rows,
    }


def check_yaws(session, oid: str, xy, z) -> dict:
    base = session.base_env
    actor = base.objects[oid]
    rows, first_fail = [], None
    for yaw in YAWS:
        actor.set_pose(sapien.Pose(p=[xy[0], xy[1], z], q=_yaw_quat(yaw)))
        session.settle(6)
        try:
            grasp = _compute_grasp_pose(session, actor)
        except Exception as e:  # noqa: BLE001
            row = {"yaw": float(yaw), "ok": False, "first_fail": repr(e)}
            rows.append(row)
            first_fail = first_fail or row
            continue
        reach = sapien.Pose(
            [float(grasp.p[0]), float(grasp.p[1]), float(grasp.p[2] + 0.08)],
            grasp.q)
        ok_r, _ = _ik_ok(session, reach)
        ok_g, _ = (False, "") if not ok_r else _ik_ok(session, grasp)
        row = {"yaw": float(yaw), "ok": ok_r and ok_g}
        if not row["ok"]:
            row["first_fail"] = "ik_reach" if not ok_r else "ik_grasp"
            first_fail = first_fail or row
        rows.append(row)
    n_ok = sum(1 for r in rows if r["ok"])
    return {
        "oid": oid, "n_ok": n_ok, "n_yaw": len(YAWS),
        "all_ok": n_ok == len(YAWS), "first_fail": first_fail, "yaws": rows,
    }


def _isolate(session, oid: str) -> dict:
    from collections import deque

    base = session.base_env
    ly = base.layout
    park = ly.park_pos
    order = list(ly.spawn_order())
    isolated = []
    for pid in order:
        if pid == oid:
            continue
        z = float(base._part_z[pid])
        base.objects[pid].set_pose(
            sapien.Pose(p=[float(park[0]), float(park[1]), z]))
        base._states[pid] = {
            "phase": "recycled", "dwell_left": 0, "bin_since": None}
        isolated.append(pid)
    z = float(base._part_z[oid])
    cx, sy = float(ly.belt_x_center), float(ly.station_y)
    base.objects[oid].set_pose(
        sapien.Pose(p=[cx, sy, z], q=_yaw_quat(math.pi / 2)))
    base._states[oid] = {
        "phase": "dwell", "dwell_left": 10**9, "bin_since": None}
    base.spawn_every = 10**9
    base._spawn_queue = deque()
    session.settle(12)
    return {"active": oid, "isolated": isolated, "station": [cx, sy, z]}


def spike_once(session, oid: str, bin_id: str) -> dict:
    r = pick(session, oid)
    if not r.success:
        return {"ok": False, "phase": "pick", "first_fail": r.message}
    r2 = place_in(session, oid, bin_id)
    if not r2.success:
        session.open_gripper()
        session.settle(15)
        return {"ok": False, "phase": "place", "first_fail": r2.message}
    return {"ok": True, "phase": "done"}


def _place_bins(base, bin_xy: dict):
    for bid, xy in bin_xy.items():
        base.objects[bid].set_pose(
            sapien.Pose(p=[float(xy[0]), float(xy[1]), BIN_Z]))


def _place_parts_span(session, part_y_span, scatter=0.03):
    base = session.base_env
    ly = base.layout
    order = list(ly.spawn_order())
    ys = np.linspace(float(part_y_span[0]), float(part_y_span[1]), len(order))
    cx = float(ly.belt_x_center)
    for i, pid in enumerate(order):
        x = cx + scatter * ((i % 3) - 1) * 0.5
        z = float(base._part_z[pid])
        base.objects[pid].set_pose(
            sapien.Pose(p=[x, float(ys[i]), z], q=_yaw_quat(np.pi / 2)))
        base._states[pid] = {
            "phase": "dwell", "dwell_left": 10**9, "bin_since": None}
    session.settle(10)


def scan_y_for_front(session, front_cam, bin_x: float, y_pairs, part_y_span) -> dict:
    """扫描 (y_defect, y_good) 使两盒 front≥8px。"""
    base = session.base_env
    inj = _inject_front(base, front_cam)
    if not inj["ok"]:
        return {"ok": False, "first_fail": "front_inject", "inject": inj}

    tried = []
    best = None
    for yd, yg in y_pairs:
        bin_xy = {
            "defect_bin_01": [bin_x, yd],
            "good_bin_01": [bin_x, yg],
        }
        _place_bins(base, bin_xy)
        _place_parts_span(session, part_y_span)
        session.settle(8)
        md = _bin_front_margin(base, "defect_bin_01")
        mg = _bin_front_margin(base, "good_bin_01")
        row = {
            "bin_xy": bin_xy,
            "defect_margin": md,
            "good_margin": mg,
            "ok": bool(md.get("ok") and mg.get("ok")),
        }
        tried.append(row)
        if row["ok"]:
            return {"ok": True, "selected": row, "tried_n": len(tried),
                    "inject": inj, "all_tried": tried}
        score = (md.get("margin_min_px") or -999) + (mg.get("margin_min_px") or -999)
        if best is None or score > best[0]:
            best = (score, row)
    return {
        "ok": False,
        "selected": best[1] if best else None,
        "tried_n": len(tried),
        "inject": inj,
        "all_tried": tried,
        "first_fail": "no_y_pair_with_front_ge_8px",
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = json.loads(CAND_PATH.read_text())
    base_cand = next(
        c for c in doc["candidates"]
        if c["candidate_id"] == "conv_C_high_near_spread_max_reachable")
    front = base_cand["cameras"]["front"]
    part_y_span = list(base_cand["part_y_span"])
    prior = dict(base_cand["bin_layout"])

    report = {
        "ts": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "source_candidate": "conv_C_high_near_spread_max_reachable",
        "constraints": {
            "belt_length_m": 3.5,
            "n_parts": 10,
            "front": "high_near",
            "bin_inner_half": INNER,
            "outer_half": OUTER_HALF,
            "belt_x_extent": list(BELT_X_EXTENT),
            "no_shrink_belt": True,
            "no_reduce_inner": True,
            "min_clearance_m": MIN_CLEARANCE,
            "deck_top_z_m": DECK_TOP_Z,
            "bin_floor_bottom_z_m": BIN_Z,
            "bin_deck_z_penetration_m": max(0.0, DECK_TOP_Z - BIN_Z),
            "max_bin_x": MAX_BIN_X,
        },
        "prior_bin_layout": prior,
        "prior_penetration": None,
        "recommended": None,
        "passed": False,
    }

    # 先验穿模量
    prior_clr = _static_clearance(
        {k: list(v) for k, v in prior.items()}, LAYOUT_V2)
    report["prior_penetration"] = prior_clr

    bin_x = float(MAX_BIN_X)  # -0.34
    # y 扫描：围绕 prior / max_reachable，外扩再内收
    y_defect_opts = [-0.26, -0.30, -0.34, -0.22, -0.38, -0.18, -0.42]
    y_good_opts = [0.62, 0.58, 0.66, 0.54, 0.70, 0.50, 0.74, 0.46]
    y_pairs = [(yd, yg) for yd in y_defect_opts for yg in y_good_opts
               if yg - yd >= 0.70]  # 保持两盒分离

    # 不传 layout：验证 registry/build_scene/UI 共用的生产默认入口确为 v2。
    _, env, session = build_scene("conveyor", seed=42, guest_object=False)
    session.capture_every = 10**9
    base = env.unwrapped
    from collections import deque
    base.spawn_every = 10**9
    base._spawn_queue = deque()

    try:
        front_cam = base.scene.sensors["front_camera"].camera
        production_bins = {
            bid: [float(v) for v in np.asarray(base.objects[bid].pose.sp.p)]
            for bid, _xy in base.layout.bin_layout
        }
        expected_bins = {
            bid: [float(xy[0]), float(xy[1]), float(base.layout.bin_z)]
            for bid, xy in base.layout.bin_layout
        }
        production_ok = bool(
            base.layout.name == "v2"
            and all(np.allclose(production_bins[bid], xyz, atol=1e-6)
                    for bid, xyz in expected_bins.items())
            and abs(float(front_cam.fovy) - 0.9817477042468103) <= FOV_ATOL
            and int(front_cam.width) == 640 and int(front_cam.height) == 480
            and max(0.0, DECK_TOP_Z - float(base.layout.bin_z)) == 0.0
        )
        report["production_default_readback"] = {
            "ok": production_ok,
            "layout": base.layout.name,
            "bins_pose_xyz": production_bins,
            "expected_bins_pose_xyz": expected_bins,
            "bin_deck_z_penetration_m": max(
                0.0, DECK_TOP_Z - float(base.layout.bin_z)),
            "front_camera": {
                "fov": float(front_cam.fovy),
                "width": int(front_cam.width),
                "height": int(front_cam.height),
            },
        }
        scan = scan_y_for_front(session, front, bin_x, y_pairs, part_y_span)
        report["y_scan"] = {
            "ok": scan["ok"],
            "tried_n": scan["tried_n"],
            "first_fail": scan.get("first_fail"),
            "inject": scan.get("inject"),
            "selected": scan.get("selected"),
            # 精简 tried：只留 margin 摘要
            "tried_summary": [
                {
                    "bin_xy": t["bin_xy"],
                    "defect_min_px": t["defect_margin"].get("margin_min_px"),
                    "good_min_px": t["good_margin"].get("margin_min_px"),
                    "ok": t["ok"],
                }
                for t in scan.get("all_tried", [])
            ],
        }
        if not scan["ok"] or not scan.get("selected"):
            report["first_fail"] = scan.get("first_fail") or "y_scan_failed"
            OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            print("WROTE", OUT_JSON)
            return 1

        bin_xy = scan["selected"]["bin_xy"]
        clr = _static_clearance(bin_xy, LAYOUT_V2)
        report["static_aabb"] = clr
        if not clr["ok"]:
            report["first_fail"] = "aabb_overlap_or_clearance"
            OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            print("WROTE", OUT_JSON)
            return 1

        _place_bins(base, bin_xy)
        session.settle(8)
        bins_ik = {
            bid: check_bin_spots(session, bid, INNER) for bid in bin_xy
        }
        report["bins_ik"] = {
            k: {kk: vv for kk, vv in v.items() if kk != "spots"} | {
                "spots_n_ok": v["n_ok"]}
            for k, v in bins_ik.items()
        }
        bins_ok = all(v["all_ok"] for v in bins_ik.values())
        if not bins_ok:
            report["first_fail"] = "bin_9spot_ik"
            # 仍继续 yaw/spike 以保留完整证据

        # 两类 yaw + 隔离抓放
        reps = [
            ("part_padlock_01", "defect_bin_01"),
            ("part_clamp_01", "good_bin_01"),
        ]
        yaw_ik = {}
        spikes = {}
        for oid, bid in reps:
            iso = _isolate(session, oid)
            z = float(base._part_z[oid])
            xy = (float(base.layout.belt_x_center), float(base.layout.station_y))
            yaw_ik[oid] = check_yaws(session, oid, xy, z)
            yaw_ik[oid]["isolation"] = iso
            # 重置隔离后再 spike
            iso2 = _isolate(session, oid)
            sp = spike_once(session, oid, bid)
            sp["isolation"] = "station_park_recycled_others"
            sp["iso_detail"] = iso2
            spikes[oid] = sp

        report["yaw_ik"] = yaw_ik
        report["spikes"] = spikes
        yaw_ok = all(v.get("all_ok") for v in yaw_ik.values())
        spike_ok = all(v.get("ok") for v in spikes.values())
        front_ok = bool(scan["ok"])
        report["passed"] = bool(
            production_ok and clr["ok"] and bins_ok and yaw_ok and spike_ok
            and front_ok)
        report["recommended"] = {
            "bin_layout": bin_xy,
            "bin_x": bin_x,
            "part_y_span": part_y_span,
            "bin_inner_half": INNER,
            "outer_half": OUTER_HALF,
            "bin_z": BIN_Z,
            "deck_top_z": DECK_TOP_Z,
            "bin_deck_z_penetration_m": max(0.0, DECK_TOP_Z - BIN_Z),
            "clearance_to_belt_left_m": {
                bid: clr["bins"][bid]["clearance_to_belt_left_m"]
                for bid in bin_xy
            },
            "front_margins_px": {
                "defect_bin_01": scan["selected"]["defect_margin"].get(
                    "margin_min_px"),
                "good_bin_01": scan["selected"]["good_margin"].get(
                    "margin_min_px"),
            },
            "note": (
                "CONV-01-FIX-A 生产默认 v2 readback；"
                "冻结值已写入 LAYOUT_V2 / registry。"
            ),
        }
        report["summary"] = {
            "static_aabb_ok": clr["ok"],
            "bins_9ik_ok": bins_ok,
            "yaw_5_ok": yaw_ok,
            "spikes_ok": spike_ok,
            "front_ge_8px": front_ok,
            "production_default_ok": production_ok,
            "passed": report["passed"],
        }
        if not report["passed"] and "first_fail" not in report:
            if not bins_ok:
                report["first_fail"] = "bin_9spot_ik"
            elif not yaw_ok:
                report["first_fail"] = "yaw_ik"
            elif not spike_ok:
                report["first_fail"] = "spike"
    except Exception as e:  # noqa: BLE001
        report["fatal"] = repr(e)
        report["traceback"] = traceback.format_exc()
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass

    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({
        "passed": report.get("passed"),
        "recommended": report.get("recommended"),
        "first_fail": report.get("first_fail"),
        "summary": report.get("summary"),
        "path": str(OUT_JSON),
    }, ensure_ascii=False, indent=2))
    print("WROTE", OUT_JSON)
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
