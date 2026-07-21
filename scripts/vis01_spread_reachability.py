#!/usr/bin/env python
"""VIS-01 摊开布局可达性 harness（验收纠正版）。

读取 artifacts/logs/vis-01-spread/candidates.json 的 candidates[]，
按 candidate_id 遍历 original / safe / limit。

硬约束（Codex 复核）：
  - front 注入 pose + fovy，并断言读回 fovy/width/height == 候选
  - 多 yaw：5 个 yaw 全部 reach+grasp（all_ok），不放宽
  - front 仿真 mask：全部应感知对象非裁切且 margin_min>=8px
  - plate/drill 注入后 segmentation_id_map 必须含它们，否则显式失败
  - 径向距离相对 Panda base 现算，不用 stale soft_reach_*
  - conveyor：工位两类代表 mesh 多 yaw；其余 8 件仅 feed 队列可见性；
    每候选真实抓放两类各 1 次（5/5 属 CONV-01 后续）
  - desk：5 个可抓物逐个真实抓放；plate 仅稳定/可见
  - 不降低边缘标准；全失败时给出 r3d 最外可见坐标建议
  - 本脚本不删除任何文件

  CUDA_VISIBLE_DEVICES=2 uv run python scripts/vis01_spread_reachability.py --only desk_B_original
  CUDA_VISIBLE_DEVICES=2 uv run python scripts/vis01_spread_reachability.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import sapien

os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

from mani_skill import ASSET_DIR
from mani_skill.utils import sapien_utils
from mani_skill.utils.building.actors.ycb import get_ycb_builder

from lingxi.scene.registry import build_scene
from lingxi.simulation.conveyor_layout import bin_release_grid
from lingxi.skills.core import (
    CARRY_Z,
    RELEASE_Z,
    _compute_grasp_pose,
    pick,
    place_in,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts/logs/vis-01-spread"
CAND_PATH = OUT_DIR / "candidates.json"
BORDER_PX = 8
YAWS = [0.0, math.pi / 2, math.pi, -math.pi / 2, math.pi / 4]
PLATE_YCB = "029_plate"
DRILL_YCB = "035_power_drill"
DESK_PARK = (3.0, 3.0, 0.05)
PANDA_BASE_XY = np.array([-0.615, 0.0], dtype=np.float64)
FOV_ATOL = 1e-4


def _yaw_quat(yaw: float) -> list[float]:
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]


def _radial_m(xy) -> float:
    p = np.asarray(xy[:2], dtype=np.float64)
    return float(np.linalg.norm(p - PANDA_BASE_XY))


def _load_doc() -> dict:
    if not CAND_PATH.exists():
        raise FileNotFoundError(f"缺少 {CAND_PATH}")
    doc = json.loads(CAND_PATH.read_text())
    if not isinstance(doc.get("candidates"), list) or not doc["candidates"]:
        raise ValueError("candidates.json 顶层必须含非空 candidates 数组")
    return doc


def _ik_ok(session, pose: sapien.Pose) -> tuple[bool, str]:
    r = session.planner.move_to_pose_with_screw(pose, dry_run=True)
    if r != -1:
        return True, "screw"
    r = session.planner.move_to_pose_with_RRTConnect(pose, dry_run=True)
    if r != -1:
        return True, "rrt"
    return False, "ik_fail"


def _ycb_z(ycb_id: str, z_offset: float = 0.002) -> float:
    db = json.loads((ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json").read_text())
    return -db[ycb_id]["bbox"]["min"][2] * db[ycb_id].get("scales", [1.0])[0] + z_offset


def _render_cam(base, name: str = "front_camera"):
    sensor = base.scene.sensors[name]
    return sensor, sensor.camera  # mani_skill.utils.structs.render_camera.RenderCamera


def _inject_front_camera(base, front: dict) -> dict:
    """临时注入候选 front pose+FOV；读回严格断言。不写生产常量。

    ManiSkill 3：sensor=Camera，sensor.camera=RenderCamera（mount=None），
    用 set_local_pose / set_fovy；无 entity。
    """
    want_fov = float(front["fov"])
    want_w = int(front["width"])
    want_h = int(front["height"])
    try:
        pose = sapien_utils.look_at(eye=front["eye"], target=front["target"])
        _sensor, cam = _render_cam(base)
        if not hasattr(cam, "set_local_pose"):
            raise RuntimeError(
                f"RenderCamera.set_local_pose missing; type={type(cam)}")
        if not hasattr(cam, "set_fovy"):
            raise RuntimeError(f"RenderCamera.set_fovy missing; type={type(cam)}")
        cam.set_local_pose(pose.sp)
        near = float(getattr(cam, "near", 0.01))
        far = float(getattr(cam, "far", 100.0))
        cam.set_fovy(want_fov)

        got_pose = cam.local_pose
        got_fov = float(cam.fovy)
        got_w = int(cam.width)
        got_h = int(cam.height)
        ok = (
            abs(got_fov - want_fov) <= FOV_ATOL
            and got_w == want_w
            and got_h == want_h
        )
        out = {
            "ok": ok,
            "requested": {"fov": want_fov, "width": want_w, "height": want_h,
                          "eye": front["eye"], "target": front["target"]},
            "readback": {
                "fov": got_fov, "width": got_w, "height": got_h,
                "near": near, "far": far,
                "pose_type": type(got_pose).__name__ if got_pose is not None else None,
                "pose_p": (list(map(float, got_pose.p))
                           if got_pose is not None and hasattr(got_pose, "p")
                           else None),
                "pose_q": (list(map(float, got_pose.q))
                           if got_pose is not None and hasattr(got_pose, "q")
                           else None),
            },
        }
        if not ok:
            out["first_fail"] = (
                f"camera_assert fov/wh mismatch want=({want_fov},{want_w},{want_h}) "
                f"got=({got_fov},{got_w},{got_h})"
            )
        return out
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "first_fail": f"inject_front:{e!r}"}


def _ensure_pickable(oid: str) -> None:
    import lingxi.scene.world_model as wm
    import lingxi.skills.core as sk

    for mod in (wm, sk):
        bag = list(getattr(mod, "PICKABLE_IDS"))
        if oid not in bag:
            setattr(mod, "PICKABLE_IDS", bag + [oid])


def _seg_name_map(base) -> dict[str, int]:
    """name→segmentation id：先读初始化缓存 map，再补动态 Actor.per_scene_id。"""
    id_map = getattr(base, "segmentation_id_map", None) or {}
    out: dict[str, int] = {}
    for sid, actor in id_map.items():
        name = getattr(actor, "name", None)
        if name:
            out[str(name)] = int(sid)
    # 运行时注入的 plate/drill 不在初始化缓存（最高到 26），用 per_scene_id 补齐
    for name, actor in getattr(base, "objects", {}).items():
        key = str(name)
        if key in out:
            continue
        psid = getattr(actor, "per_scene_id", None)
        if psid is None:
            continue
        try:
            arr = np.asarray(psid.cpu() if hasattr(psid, "cpu") else psid).reshape(-1)
            if arr.size == 0:
                continue
            out[key] = int(arr[0])
        except Exception:  # noqa: BLE001
            continue
    return out


def _assert_seg_ids(base, required: list[str]) -> dict:
    """注入后必须能解析到 seg id（缓存 map 或 Actor.per_scene_id）；缺失显式失败。"""
    base.scene.update_render()
    name_map = _seg_name_map(base)
    missing = [oid for oid in required if oid not in name_map]
    return {
        "ok": not missing,
        "present": {oid: name_map[oid] for oid in required if oid in name_map},
        "missing": missing,
        "first_fail": (None if not missing
                       else f"seg id unresolved (cache+per_scene_id): {missing}"),
    }


def _capture_seg(base, camera_name: str = "front_camera"):
    sensor = base.scene.sensors[camera_name]
    base.scene.update_render()
    sensor.capture()
    obs = sensor.get_obs(rgb=True, depth=True, position=False, segmentation=True)
    to_np = lambda t: np.asarray(t[0].cpu() if hasattr(t, "cpu") else t[0])
    rgb = to_np(obs["rgb"]).astype(np.uint8)
    seg = to_np(obs["segmentation"])
    if seg.ndim == 3:
        seg = seg[..., 0]
    h, w = rgb.shape[:2]
    return rgb, seg.astype(np.int32), w, h


def _margins_from_seg(base, oids: list[str], border: int = BORDER_PX) -> dict:
    """仿真 actor 分割 mask/bbox 边缘裕量。YOLO 准确率明确 pending。"""
    rgb, seg, w, h = _capture_seg(base)
    name_to_sid = _seg_name_map(base)
    out: dict = {
        "method": "sim_actor_segmentation",
        "detector_accuracy": "pending_retrain_holdout",
        "note": "仿真 mask 边缘裕量 ≠ YOLO 新域检出通过",
        "image_wh": [w, h],
        "border_px_required": border,
        "objects": {},
    }
    for oid in oids:
        sid = name_to_sid.get(oid)
        if sid is None:
            out["objects"][oid] = {
                "ok": False,
                "first_fail": "no_segmentation_id",
                "in_frame": False,
                "cropped": True,
                "edge_risk": True,
                "margin_min_px": None,
            }
            continue
        ys, xs = np.nonzero(seg == sid)
        if len(xs) == 0:
            out["objects"][oid] = {
                "ok": False,
                "first_fail": "zero_mask_pixels",
                "in_frame": False,
                "cropped": True,
                "edge_risk": True,
                "n_pixels": 0,
                "margin_min_px": None,
            }
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        margins = {
            "left": x0, "top": y0,
            "right": w - 1 - x1, "bottom": h - 1 - y1,
        }
        margin_min = int(min(margins.values()))
        cropped = margin_min < 0
        edge_risk = margin_min < border
        out["objects"][oid] = {
            "ok": (not cropped) and (not edge_risk),
            "in_frame": not cropped,
            "cropped": cropped,
            "edge_risk": edge_risk,
            "bbox_xywh": [x0, y0, bw, bh],
            "margins_px": margins,
            "margin_min_px": margin_min,
            "n_pixels": int(len(xs)),
            "detector_accuracy": "pending_retrain_holdout",
        }
    # 全体通过条件：每个 oid ok（非裁切且 >=border）
    out["all_ok"] = all(v.get("ok") for v in out["objects"].values()) and bool(oids)
    fails = {oid: v for oid, v in out["objects"].items() if not v.get("ok")}
    if fails:
        out["first_fail"] = {
            "where": "front_margins",
            "objects": {
                oid: {
                    "margin_min_px": v.get("margin_min_px"),
                    "cropped": v.get("cropped"),
                    "edge_risk": v.get("edge_risk"),
                    "reason": v.get("first_fail") or (
                        "cropped" if v.get("cropped") else "edge_risk"),
                }
                for oid, v in fails.items()
            },
        }
    return out


def _suggest_visible_envelope(margins: dict, placed: dict[str, list],
                              bins: dict[str, list]) -> dict:
    """全候选失败时：在同一 selected pose/FOV 下建议最外仍可见的 bin/part 坐标。"""
    objs = margins.get("objects", {})
    visible_parts = []
    visible_bins = []
    for oid, meta in objs.items():
        if not meta.get("ok"):
            continue
        if oid in bins:
            visible_bins.append((oid, bins[oid], meta.get("margin_min_px")))
        elif oid in placed:
            visible_parts.append((oid, placed[oid], meta.get("margin_min_px")))
    def _span(items, axis):
        if not items:
            return None
        vals = [float(xy[axis]) for _oid, xy, _m in items]
        return [min(vals), max(vals)]
    return {
        "note": "供 ui-render 生成 r3d；不降低 8px 边缘标准",
        "visible_bins": [
            {"id": oid, "xy": xy, "margin_min_px": m, "radial_m": _radial_m(xy)}
            for oid, xy, m in visible_bins
        ],
        "visible_parts": [
            {"id": oid, "xy": xy[:2], "margin_min_px": m, "radial_m": _radial_m(xy)}
            for oid, xy, m in visible_parts
        ],
        "suggested_bin_y_span": _span(visible_bins, 1),
        "suggested_part_y_span": _span(visible_parts, 1),
        "suggested_bin_x": (
            float(np.mean([xy[0] for _o, xy, _m in visible_bins]))
            if visible_bins else None),
    }


def check_bin_spots(session, bin_id: str, inner: float) -> dict:
    rows = []
    first_fail = None
    bin_pos = session.base_env.objects[bin_id].pose.sp.p
    tcp_q = session.base_env.agent.tcp.pose.sp.q
    radial = _radial_m(bin_pos)
    for dx, dy in bin_release_grid(inner):
        x, y = float(bin_pos[0] + dx), float(bin_pos[1] + dy)
        over = sapien.Pose([x, y, CARRY_Z], tcp_q)
        rel = sapien.Pose([x, y, RELEASE_Z], tcp_q)
        ok_o, how_o = _ik_ok(session, over)
        ok_r, how_r = (False, "skipped") if not ok_o else _ik_ok(session, rel)
        row = {
            "bin": bin_id, "offset": [dx, dy], "xy": [x, y],
            "radial_m": _radial_m([x, y]),
            "ik_over": ok_o, "ik_over_via": how_o,
            "ik_release": ok_r, "ik_release_via": how_r,
            "ok": ok_o and ok_r,
        }
        if not row["ok"] and first_fail is None:
            first_fail = {"spot": row,
                          "reason": "ik_over" if not ok_o else "ik_release"}
            row["first_fail"] = first_fail["reason"]
        rows.append(row)
    n_ok = sum(1 for r in rows if r["ok"])
    return {
        "bin_id": bin_id,
        "bin_xy": [float(bin_pos[0]), float(bin_pos[1])],
        "bin_radial_m": radial,
        "inner_half": inner,
        "n_spots": len(rows),
        "n_ok": n_ok,
        "all_ok": n_ok == len(rows) and len(rows) > 0,
        "first_fail": first_fail,
        "spots": rows,
    }


def check_object_yaws(session, oid: str, xy: tuple[float, float], z: float) -> dict:
    """五个既定 yaw 全部 reach+grasp；all_ok 才算通过。"""
    base = session.base_env
    actor = base.objects[oid]
    rows = []
    first_fail = None
    for yaw in YAWS:
        actor.set_pose(sapien.Pose(p=[xy[0], xy[1], z], q=_yaw_quat(yaw)))
        session.settle(6)
        try:
            grasp = _compute_grasp_pose(session, actor)
        except Exception as e:  # noqa: BLE001
            row = {"oid": oid, "yaw": float(yaw), "ok": False,
                   "first_fail": f"grasp_pose:{e!r}"}
            rows.append(row)
            if first_fail is None:
                first_fail = row
            continue
        reach = sapien.Pose(
            [float(grasp.p[0]), float(grasp.p[1]), float(grasp.p[2] + 0.08)],
            grasp.q)
        ok_r, how_r = _ik_ok(session, reach)
        ok_g, how_g = (False, "skipped") if not ok_r else _ik_ok(session, grasp)
        row = {
            "oid": oid, "yaw": float(yaw),
            "ik_reach": ok_r, "ik_reach_via": how_r,
            "ik_grasp": ok_g, "ik_grasp_via": how_g,
            "ok": ok_r and ok_g,
        }
        if not row["ok"]:
            row["first_fail"] = "ik_reach" if not ok_r else "ik_grasp"
            if first_fail is None:
                first_fail = row
        rows.append(row)
    n_ok = sum(1 for r in rows if r["ok"])
    return {
        "oid": oid,
        "xy": [xy[0], xy[1]],
        "z": z,
        "radial_m": _radial_m(xy),
        "n_yaw": len(rows),
        "n_ok": n_ok,
        "all_ok": n_ok == len(rows) and len(rows) == len(YAWS),
        "first_fail": first_fail,
        "yaws": rows,
        "note": "必须 5/5 yaw 全部 reach+grasp；不接受 any_ok",
    }


def spike_pick_place(session, oid: str, bin_id: str) -> dict:
    r = pick(session, oid)
    if not r.success:
        return {
            "oid": oid, "bin": bin_id, "ok": False, "phase": "pick",
            "first_fail": r.message, "error_code": str(r.error_code),
        }
    r2 = place_in(session, oid, bin_id)
    if not r2.success:
        session.open_gripper()
        session.settle(15)
        return {
            "oid": oid, "bin": bin_id, "ok": False, "phase": "place",
            "first_fail": r2.message, "error_code": str(r2.error_code),
        }
    return {"oid": oid, "bin": bin_id, "ok": True, "phase": "done"}


def _park_desk_extras(base, keep: set[str]) -> list[str]:
    parked = []
    for oid, actor in list(base.objects.items()):
        if oid in keep or "bin" in oid:
            continue
        if not hasattr(actor, "set_pose"):
            continue
        z = float(getattr(base, "_ycb_z", {}).get(oid, DESK_PARK[2]))
        actor.set_pose(sapien.Pose(p=[DESK_PARK[0], DESK_PARK[1], z]))
        parked.append(oid)
    return parked


def _ensure_desk_asset(base, oid: str, ycb_id: str) -> float:
    if oid in base.objects:
        return float(base._ycb_z.get(oid, _ycb_z(ycb_id)))
    z = _ycb_z(ycb_id)
    builder = get_ycb_builder(base.scene, id=ycb_id)
    builder.set_initial_pose(
        sapien.Pose(p=[DESK_PARK[0], DESK_PARK[1], z]))
    actor = builder.build(name=oid)
    base.objects[oid] = actor
    if not hasattr(base, "_ycb_z"):
        base._ycb_z = {}
    base._ycb_z[oid] = z
    return z


def _apply_desk_candidate(session, cand: dict) -> dict:
    base = session.base_env
    objects = cand["objects"]
    bins = cand["bins"]
    keep = set(objects) | set(bins)
    parked = _park_desk_extras(base, keep)

    z_plate = _ensure_desk_asset(base, "plate_01", PLATE_YCB)
    z_drill = _ensure_desk_asset(base, "drill_01", DRILL_YCB)
    _ensure_pickable("drill_01")

    placed = {}
    radials = {}
    for oid, xy in objects.items():
        if oid == "plate_01":
            z = z_plate
        elif oid == "drill_01":
            z = z_drill
        else:
            z = float(base._ycb_z.get(oid, 0.03))
        base.objects[oid].set_pose(
            sapien.Pose(p=[float(xy[0]), float(xy[1]), z]))
        placed[oid] = [float(xy[0]), float(xy[1]), z]
        radials[oid] = _radial_m(xy)

    bin_xy = {}
    for bid, xy in bins.items():
        base.objects[bid].set_pose(
            sapien.Pose(p=[float(xy[0]), float(xy[1]), 0.0]))
        bin_xy[bid] = [float(xy[0]), float(xy[1])]
        radials[bid] = _radial_m(xy)

    session.settle(30)
    plate_pose = base.objects["plate_01"].pose.sp.p
    plate_stable = (
        abs(float(plate_pose[0]) - float(objects["plate_01"][0])) < 0.05
        and abs(float(plate_pose[1]) - float(objects["plate_01"][1])) < 0.05
        and float(plate_pose[2]) < 0.08
    )
    return {
        "parked": parked,
        "placed": placed,
        "bins_xy": bin_xy,
        "radial_m_from_panda_base": radials,
        "soft_reach_from_json_ignored": True,
        "plate_stable": plate_stable,
        "plate_xyz_after_settle": [float(x) for x in plate_pose],
    }


def _disable_conveyor_spawning(base) -> dict:
    """禁止长测中自动入料：spawn_every 极大并清空队列。"""
    from collections import deque

    prev = {
        "spawn_every": int(base.spawn_every),
        "queue": list(base._spawn_queue),
    }
    base.spawn_every = 10**9
    base._spawn_queue = deque()
    return {
        "ok": True,
        "spawn_every_now": int(base.spawn_every),
        "queue_len_now": len(base._spawn_queue),
        "previous": prev,
    }


def _isolate_station_actor(session, oid: str) -> dict:
    """工位测试隔离：仅被测件在 station/dwell；其余 9 件 park + recycled。"""
    from collections import deque

    base = session.base_env
    ly = base.layout
    park = ly.park_pos
    order = list(ly.spawn_order())
    if oid not in order:
        raise KeyError(f"{oid} not in spawn_order")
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
    cx = float(ly.belt_x_center)
    sy = float(ly.station_y)
    base.objects[oid].set_pose(
        sapien.Pose(p=[cx, sy, z], q=_yaw_quat(math.pi / 2)))
    base._states[oid] = {
        "phase": "dwell", "dwell_left": 10**9, "bin_since": None}
    base.spawn_every = 10**9
    base._spawn_queue = deque()
    session.settle(12)
    # 断言：工位附近不应再有其他件
    others_near = []
    for pid in isolated:
        p = base.objects[pid].pose.sp.p
        if abs(float(p[1]) - sy) < 0.08 and abs(float(p[0]) - cx) < 0.15:
            others_near.append(pid)
    return {
        "active": oid,
        "isolated_parked_recycled": isolated,
        "n_isolated": len(isolated),
        "station_xy": [cx, sy],
        "station_z": z,
        "others_near_station": others_near,
        "ok": len(isolated) == len(order) - 1 and not others_near,
    }


def _apply_conveyor_candidate(session, cand: dict) -> dict:
    base = session.base_env
    if getattr(base.layout, "name", None) != "v2":
        raise RuntimeError("conveyor harness 需要 layout=v2")
    bin_layout = cand["bin_layout"]
    part_y_span = cand["part_y_span"]
    belt = cand.get("belt", {})
    inner = float(belt.get("bin_inner_half", base.bin_inner_half))
    cx = float(belt.get("belt_x_center", base.layout.belt_x_center))
    scatter = float(cand.get("lateral_scatter", 0.03))

    radials = {}
    bin_xy = {}
    for bid, xy in bin_layout.items():
        base.objects[bid].set_pose(
            sapien.Pose(p=[float(xy[0]), float(xy[1]), 0.0]))
        bin_xy[bid] = [float(xy[0]), float(xy[1])]
        radials[bid] = _radial_m(xy)

    order = list(base.layout.spawn_order())
    y0, y1 = float(part_y_span[0]), float(part_y_span[1])
    ys = np.linspace(y0, y1, len(order))
    placed = {}
    feed_queue = []
    station_reps = []
    for i, pid in enumerate(order):
        x = cx + scatter * ((i % 3) - 1) * 0.5
        z = float(base._part_z[pid])
        base.objects[pid].set_pose(
            sapien.Pose(p=[x, float(ys[i]), z], q=_yaw_quat(np.pi / 2)))
        base._states[pid] = {
            "phase": "dwell", "dwell_left": 10**9, "bin_since": None}
        placed[pid] = [x, float(ys[i]), z]
        radials[pid] = _radial_m([x, float(ys[i])])
        if pid in ("part_padlock_01", "part_clamp_01"):
            station_reps.append(pid)
        else:
            feed_queue.append(pid)

    session.settle(25)
    return {
        "bin_layout_applied": bin_layout,
        "part_y_span_applied": part_y_span,
        "bin_inner_half": inner,
        "placed_parts": placed,
        "bins_xy": bin_xy,
        "radial_m_from_panda_base": radials,
        "soft_reach_from_json_ignored": True,
        "station_grasp_representatives": station_reps,
        "feed_queue_visibility_only": feed_queue,
        "note": (
            "工位多 yaw/抓放仅两类代表 mesh；其余 8 件为移动队列位姿，"
            "只验 front 可见性，不声称原位可抓"
        ),
    }


def run_desk_candidate(cand: dict) -> dict:
    cid = cand["candidate_id"]
    report: dict = {
        "candidate_id": cid,
        "scene": "desk",
        "spread_level": cand.get("spread_level"),
        "passed": False,
    }
    _, env, session = build_scene(
        "desk", seed=42, guest_object=bool(cand.get("guest", True)))
    session.capture_every = 10**9
    base = env.unwrapped
    try:
        inj = _inject_front_camera(base, cand["cameras"]["front"])
        report["front_inject"] = inj
        if not inj.get("ok"):
            report["first_fail"] = {"where": "front_inject", **inj}
            return report

        report["layout"] = _apply_desk_candidate(session, cand)

        seg_chk = _assert_seg_ids(base, ["plate_01", "drill_01"])
        report["segmentation_inject"] = seg_chk
        if not seg_chk["ok"]:
            report["first_fail"] = {
                "where": "segmentation_inject", **seg_chk}
            return report

        pickables = [oid for oid in cand["objects"] if oid != "plate_01"]
        report["plate"] = {
            "pickable": False,
            "stable": report["layout"]["plate_stable"],
            "role": "non_grasp_support",
            "radial_m": report["layout"]["radial_m_from_panda_base"].get("plate_01"),
        }
        if not report["plate"]["stable"]:
            report["first_fail"] = {
                "where": "plate_stability",
                "plate_xyz": report["layout"]["plate_xyz_after_settle"],
            }

        report["yaw_ik"] = {}
        report["spikes"] = {}
        report["spike_isolation"] = "layout_reset_empty_bin"
        # 每个对象独立：yaw 前 / spike 前各重置一次候选布局，避免同盒堆积污染
        for oid in pickables:
            report["layout"] = _apply_desk_candidate(session, cand)
            xy = cand["objects"][oid]
            z = float(base.objects[oid].pose.sp.p[2])
            yaw_rep = check_object_yaws(
                session, oid, (float(xy[0]), float(xy[1])), z)
            report["yaw_ik"][oid] = yaw_rep
            if not yaw_rep["all_ok"] and "first_fail" not in report:
                report["first_fail"] = {
                    "where": f"yaw_ik:{oid}", "detail": yaw_rep["first_fail"]}

            report["layout"] = _apply_desk_candidate(session, cand)
            sp = spike_pick_place(session, oid, "left_bin_01")
            sp["isolation"] = "layout_reset_empty_bin"
            report["spikes"][oid] = sp
            if not sp["ok"] and "first_fail" not in report:
                report["first_fail"] = {"where": f"spike:{oid}", **sp}

        report["bins"] = {
            bid: check_bin_spots(session, bid, 0.065)
            for bid in cand["bins"]
        }
        for bid, brep in report["bins"].items():
            if not brep["all_ok"] and "first_fail" not in report:
                report["first_fail"] = {
                    "where": f"bin_grid:{bid}", "detail": brep["first_fail"]}

        _apply_desk_candidate(session, cand)
        vis_ids = list(cand["objects"]) + list(cand["bins"])
        report["front_margins"] = _margins_from_seg(base, vis_ids)
        if (not report["front_margins"].get("all_ok")
                and "first_fail" not in report):
            report["first_fail"] = report["front_margins"].get("first_fail")

        yaw_ok = all(v.get("all_ok") for v in report["yaw_ik"].values())
        spike_ok = all(v.get("ok") for v in report["spikes"].values())
        bins_ok = all(v.get("all_ok") for v in report["bins"].values())
        plate_ok = bool(report["plate"]["stable"])
        margin_ok = bool(report["front_margins"].get("all_ok"))
        cam_ok = bool(inj.get("ok"))
        seg_ok = bool(seg_chk.get("ok"))
        report["passed"] = all(
            [yaw_ok, spike_ok, bins_ok, plate_ok, margin_ok, cam_ok, seg_ok])
        report["summary"] = {
            "camera_fov_assert": cam_ok,
            "seg_inject": seg_ok,
            "yaw_all_ok": yaw_ok,
            "spikes_all_ok": spike_ok,
            "spike_isolation": "layout_reset_empty_bin",
            "bins_all_ok": bins_ok,
            "plate_stable": plate_ok,
            "front_mask_margin_ge_8px": margin_ok,
            "yolo_accuracy": "pending_retrain_holdout",
            "radial_m": report["layout"]["radial_m_from_panda_base"],
        }
    except Exception as e:  # noqa: BLE001
        report["fatal"] = repr(e)
        report["traceback"] = traceback.format_exc()
        report["first_fail"] = report.get("first_fail") or {
            "where": "desk_fatal", "error": repr(e)}
    finally:
        env.close()
    return report


def run_conveyor_candidate(cand: dict) -> dict:
    cid = cand["candidate_id"]
    report: dict = {
        "candidate_id": cid,
        "scene": "conveyor",
        "spread_level": cand.get("spread_level"),
        "passed": False,
        "isolation": {"events": [], "note": (
            "station yaw/spike 每次仅 1 件在站；其余 park+recycled；"
            "spawn 禁用。02:09/02:14 同站污染结论标 invalid_harness"
        )},
    }
    _, env, session = build_scene("conveyor", seed=42, layout="v2")
    session.capture_every = 10**9
    base = env.unwrapped
    try:
        report["isolation"]["spawn_disable"] = _disable_conveyor_spawning(base)

        inj = _inject_front_camera(base, cand["cameras"]["front"])
        report["front_inject"] = inj
        if not inj.get("ok"):
            report["first_fail"] = {"where": "front_inject", **inj}
            return report

        report["layout"] = _apply_conveyor_candidate(session, cand)
        # apply 后再次钉死 spawn（防止队列被重置语义残留）
        report["isolation"]["spawn_disable_after_layout"] = (
            _disable_conveyor_spawning(base))
        inner = float(report["layout"]["bin_inner_half"])
        order = list(base.layout.spawn_order())

        station_y = float(base.layout.station_y)
        cx = float(base.layout.belt_x_center)
        report["yaw_ik"] = {}
        for oid in ("part_padlock_01", "part_clamp_01"):
            iso = _isolate_station_actor(session, oid)
            report["isolation"]["events"].append(
                {"phase": "yaw_ik", **iso})
            if not iso.get("ok") and "first_fail" not in report:
                report["first_fail"] = {
                    "where": f"isolation:yaw_ik:{oid}", "detail": iso}
            z = float(base._part_z[oid])
            report["yaw_ik"][oid] = check_object_yaws(
                session, oid, (cx, station_y), z)
            report["yaw_ik"][oid]["isolation"] = {
                "active": iso["active"],
                "isolated_parked_recycled": iso["isolated_parked_recycled"],
            }
            if (not report["yaw_ik"][oid]["all_ok"]
                    and "first_fail" not in report):
                report["first_fail"] = {
                    "where": f"yaw_ik:{oid}",
                    "detail": report["yaw_ik"][oid]["first_fail"],
                }

        report["bins"] = {
            bid: check_bin_spots(session, bid, inner)
            for bid in cand["bin_layout"]
        }
        for bid, brep in report["bins"].items():
            if not brep["all_ok"] and "first_fail" not in report:
                report["first_fail"] = {
                    "where": f"bin_grid:{bid}", "detail": brep["first_fail"]}

        report["spikes"] = {}
        report["spike_policy"] = (
            "per_candidate: padlock×1 + clamp×1 at isolated station; "
            "CONV-01 later does 5/5 each class"
        )
        for oid, bid in (("part_padlock_01", "defect_bin_01"),
                         ("part_clamp_01", "good_bin_01")):
            iso = _isolate_station_actor(session, oid)
            report["isolation"]["events"].append(
                {"phase": "spike", **iso})
            if not iso.get("ok") and "first_fail" not in report:
                report["first_fail"] = {
                    "where": f"isolation:spike:{oid}", "detail": iso}
            sp = spike_pick_place(session, oid, bid)
            sp["isolation"] = {
                "active": iso["active"],
                "isolated_parked_recycled": iso["isolated_parked_recycled"],
            }
            report["spikes"][oid] = sp
            if not sp["ok"] and "first_fail" not in report:
                report["first_fail"] = {"where": f"spike:{oid}", **sp}

        # 重新铺候选再测 front（全部 10 件 + 双盒）
        report["layout_for_front"] = _apply_conveyor_candidate(session, cand)
        report["isolation"]["spawn_disable_before_front"] = (
            _disable_conveyor_spawning(base))
        vis_ids = order + list(cand["bin_layout"])
        report["front_margins"] = _margins_from_seg(base, vis_ids)
        if (not report["front_margins"].get("all_ok")
                and "first_fail" not in report):
            report["first_fail"] = report["front_margins"].get("first_fail")

        report["r3d_suggestion"] = _suggest_visible_envelope(
            report["front_margins"],
            report["layout_for_front"]["placed_parts"],
            report["layout_for_front"]["bins_xy"],
        )

        yaw_ok = all(v.get("all_ok") for v in report["yaw_ik"].values())
        spike_ok = all(v.get("ok") for v in report["spikes"].values())
        bins_ok = all(v.get("all_ok") for v in report["bins"].values())
        margin_ok = bool(report["front_margins"].get("all_ok"))
        cam_ok = bool(inj.get("ok"))
        iso_ok = all(
            e.get("ok") for e in report["isolation"]["events"]) if report[
            "isolation"]["events"] else True
        report["passed"] = all(
            [yaw_ok, spike_ok, bins_ok, margin_ok, cam_ok, iso_ok])
        report["summary"] = {
            "camera_fov_assert": cam_ok,
            "isolation_ok": iso_ok,
            "yaw_all_ok_station_reps": yaw_ok,
            "spikes_two_classes_once": spike_ok,
            "bins_all_ok": bins_ok,
            "front_all_10_parts_and_bins_margin_ge_8px": margin_ok,
            "feed_queue_not_claimed_graspable": report["layout"][
                "feed_queue_visibility_only"],
            "bin_layout_used": cand["bin_layout"],
            "part_y_span_used": cand["part_y_span"],
            "radial_m": report["layout"]["radial_m_from_panda_base"],
            "yolo_accuracy": "pending_retrain_holdout",
            "prior_logs_invalid_harness": [
                "smoke ~02:09 original", "smoke ~02:14 safe"],
        }
    except Exception as e:  # noqa: BLE001
        report["fatal"] = repr(e)
        report["traceback"] = traceback.format_exc()
        report["first_fail"] = report.get("first_fail") or {
            "where": "conveyor_fatal", "error": repr(e)}
    finally:
        env.close()
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--desk-only", action="store_true")
    ap.add_argument("--conveyor-only", action="store_true")
    ap.add_argument("--only", type=str, default=None,
                    help="只跑某个 candidate_id（smoke 用）")
    args = ap.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = _load_doc()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = OUT_DIR / f"reachability_{stamp}.log"
    results = {
        "stamp": stamp,
        "candidates_path": str(CAND_PATH),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "frozen_selection": doc.get("frozen_selection"),
        "yolo_accuracy": "pending_retrain_holdout",
        "border_px_required": BORDER_PX,
        "yaw_policy": "all_5_yaws_must_pass",
        "per_candidate": [],
        "passed_ids": [],
        "failed_ids": [],
    }

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a") as f:
            f.write(line + "\n")

    log(f"loaded {len(doc['candidates'])} candidates; only={args.only}")
    t0 = time.time()

    for cand in doc["candidates"]:
        cid = cand["candidate_id"]
        if args.only and cid != args.only:
            continue
        scene = cand["scene"]
        if args.desk_only and scene != "desk":
            continue
        if args.conveyor_only and scene != "conveyor":
            continue
        log(f"BEGIN {cid} ({scene}/{cand.get('spread_level')})")
        try:
            if scene == "desk":
                rep = run_desk_candidate(cand)
            elif scene == "conveyor":
                rep = run_conveyor_candidate(cand)
            else:
                rep = {"candidate_id": cid, "passed": False,
                       "first_fail": {"where": "unknown_scene", "scene": scene}}
        except Exception as e:  # noqa: BLE001
            rep = {
                "candidate_id": cid, "passed": False,
                "fatal": repr(e), "traceback": traceback.format_exc(),
                "first_fail": {"where": "runner", "error": repr(e)},
            }
            log(f"FATAL {cid}: {e!r}")
        results["per_candidate"].append(rep)
        if rep.get("passed"):
            results["passed_ids"].append(cid)
            log(f"PASS {cid}")
        else:
            results["failed_ids"].append(cid)
            log(f"FAIL {cid}: {rep.get('first_fail') or rep.get('fatal')}")

        results["elapsed_s"] = round(time.time() - t0, 2)
        (OUT_DIR / "reachability.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2))

    results["elapsed_s"] = round(time.time() - t0, 2)
    rank = {"limit": 3, "safe": 2, "original": 1}
    passed = [c for c in results["per_candidate"] if c.get("passed")]
    best = {}
    for scene in ("desk", "conveyor"):
        opts = [c for c in passed if c.get("scene") == scene]
        if not opts:
            best[scene] = None
            continue
        opts.sort(key=lambda c: rank.get(c.get("spread_level"), 0), reverse=True)
        best[scene] = opts[0]["candidate_id"]
    results["recommend_max_passed_spread"] = best

    # 若 conveyor 全败，汇总 r3d 建议（取各候选建议的交集式报告）
    conv_fails = [c for c in results["per_candidate"]
                  if c.get("scene") == "conveyor" and not c.get("passed")]
    if conv_fails and not best.get("conveyor"):
        results["conveyor_all_failed_r3d"] = {
            "n_failed": len(conv_fails),
            "edge_standard_px": BORDER_PX,
            "note": "未降低边缘标准；下列为各候选精确失败 margin + 可见包络建议",
            "candidates": [
                {
                    "candidate_id": c["candidate_id"],
                    "first_fail": c.get("first_fail"),
                    "margin_fails": (
                        c.get("front_margins", {}).get("first_fail")),
                    "r3d_suggestion": c.get("r3d_suggestion"),
                    "radial_m": c.get("summary", {}).get("radial_m"),
                }
                for c in conv_fails
            ],
        }

    results["summary"] = {
        "n_total": len(results["per_candidate"]),
        "n_passed": len(results["passed_ids"]),
        "n_failed": len(results["failed_ids"]),
        "passed_ids": results["passed_ids"],
        "failed_ids": results["failed_ids"],
        "recommend": best,
        "yolo_accuracy": "pending_retrain_holdout",
    }
    out = OUT_DIR / "reachability.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    (OUT_DIR / f"reachability_{stamp}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2))
    log(f"WROTE {out}")
    log(f"SUMMARY {results['summary']}")
    return 0 if results["failed_ids"] == [] and results["per_candidate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
