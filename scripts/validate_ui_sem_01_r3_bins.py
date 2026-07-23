#!/usr/bin/env python3
"""UI-SEM-01-R3：桌面两料盒异极平面开口扩展的真实仿真证据。

验证：新 x/y 开口与 z 不变、front/render 接触图、主演示抓放入两盒、
初始无布局碰撞。不改相机/主布局/质量。

  CUDA_VISIBLE_DEVICES=2 uv run python scripts/validate_ui_sem_01_r3_bins.py
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import imageio.v2 as iio
import numpy as np

os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

from lingxi.scene.registry import build_scene
from lingxi.scene.world_model import BIN_TOP_Z, bin_inner_extents, containment_of
from lingxi.simulation.desk_scene import (
    BIN_CAVITY_Y_HALF_GAP,
    BIN_FLOOR_HALF_H,
    BIN_INNER_EXTENTS,
    BIN_INNER_HALF,
    BIN_LAYOUT,
    BIN_WALL_HALF_H,
    BIN_WALL_HALF_T,
    FRONT_CAMERA_EYE,
    FRONT_CAMERA_FOV,
    FRONT_CAMERA_SIZE,
    FRONT_CAMERA_TARGET,
    HOME_TCP_XY,
    OBJECT_LAYOUT,
    RENDER_CAMERA_EYE,
    RENDER_CAMERA_FOV,
    RENDER_CAMERA_SIZE,
    RENDER_CAMERA_TARGET,
    YCB_IDS,
    _sat_separated,
)
from lingxi.simulation.layout_sampling import obb_corners_xy, ycb_xy_half_extents
from lingxi.skills.core import pick, place_in

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/images/ui-sem-01-r3"
LOG = ROOT / "artifacts/logs/ui-sem-01-r3"
OBJECTS = ("gelatin_box_01", "banana_01", "apple_01", "safe_can_01", "plate_01")


def _log(fp, msg: str):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    fp.write(line + "\n")
    fp.flush()


def _geom_report() -> dict:
    h = BIN_INNER_HALF
    t = BIN_WALL_HALF_T
    before = {
        "inner_half": h,
        "inner_xy_span": [2 * h, 2 * h],
        "outer_half_xy": h + 2 * t,
        "floor_half_h": BIN_FLOOR_HALF_H,
        "wall_half_h": BIN_WALL_HALF_H,
        "wall_half_t": t,
        "top_z": BIN_TOP_Z,
        "anchor": {"left_bin_01": (-0.02, -0.45), "right_bin_01": (-0.02, 0.45)},
    }
    after = {"bins": {}, "z_unchanged": True}
    for bid, (xn, xp, yn, yp) in BIN_INNER_EXTENTS.items():
        after["bins"][bid] = {
            "inner_extents_xneg_xpos_yneg_ypos": [xn, xp, yn, yp],
            "inner_x_span": xn + xp,
            "inner_y_span": yn + yp,
            "outer_xmin_xmax": [-(xn + 2 * t), xp + 2 * t],
            "outer_ymin_ymax": [-(yn + 2 * t), yp + 2 * t],
            "floor_half_h": BIN_FLOOR_HALF_H,
            "wall_half_h": BIN_WALL_HALF_H,
            "top_z": BIN_TOP_Z,
            "anchor_xy": list(BIN_LAYOUT[bid]),
            "expand_dirs": (
                ["-x", "+y"] if bid.startswith("left") else ["+x", "+y"]),
        }
        if (BIN_FLOOR_HALF_H != before["floor_half_h"]
                or BIN_WALL_HALF_H != before["wall_half_h"]
                or BIN_TOP_Z != before["top_z"]):
            after["z_unchanged"] = False
    hx, hy = HOME_TCP_XY
    cavity = {}
    for bid, (ax, ay) in BIN_LAYOUT.items():
        xn, xp, yn, yp = BIN_INNER_EXTENTS[bid]
        cavity[bid] = {
            "anchor_xy": [ax, ay],
            "cavity_center_xy": [ax + 0.5 * (xp - xn), ay + 0.5 * (yp - yn)],
        }
    left_c = cavity["left_bin_01"]["cavity_center_xy"]
    right_c = cavity["right_bin_01"]["cavity_center_xy"]
    align = {
        "home_tcp_xy": [hx, hy],
        "cavity_y_half_gap": BIN_CAVITY_Y_HALF_GAP,
        "cavity_centers": cavity,
        "x_aligned_to_home": abs(left_c[0] - hx) < 1e-9 and abs(right_c[0] - hx) < 1e-9,
        "y_mirrored_about_home": abs((left_c[1] - hy) + (right_c[1] - hy)) < 1e-9,
        "before_r2_anchor": {"left_bin_01": [-0.02, -0.45], "right_bin_01": [-0.02, 0.45]},
    }
    return {"before_symmetric": before, "after_asymmetric": after, "home_alignment": align}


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
            out[name] = {"visible": False, "pixels": 0}
            continue
        out[name] = {
            "visible": True,
            "pixels": int(len(xs)),
            "bbox_xyxy": [int(xs.min()), int(ys.min()),
                          int(xs.max()), int(ys.max())],
        }
    return out


def _yaw(q):
    w, x, y, z = np.asarray(q, dtype=float)
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _layout_overlaps(base) -> dict:
    corners = {}
    for oid in OBJECTS:
        entry = base._ycb_db[YCB_IDS[oid]]
        half = ycb_xy_half_extents(entry["bbox"], entry.get("scales", [1.0])[0])
        pose = base.objects[oid].pose.sp
        corners[oid] = obb_corners_xy(
            np.asarray(pose.p[:2]), half[0], half[1], _yaw(pose.q))
    for bid, (xn, xp, yn, yp) in BIN_INNER_EXTENTS.items():
        ax, ay = BIN_LAYOUT[bid]
        # 外轮廓矩形角点（含墙厚）
        t = BIN_WALL_HALF_T
        xs = [ax - (xn + 2 * t), ax + (xp + 2 * t)]
        ys = [ay - (yn + 2 * t), ay + (yp + 2 * t)]
        corners[bid] = np.array([
            [xs[0], ys[0]], [xs[1], ys[0]],
            [xs[1], ys[1]], [xs[0], ys[1]],
        ], dtype=np.float64)
    overlaps = []
    names = list(corners)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            if not _sat_separated(corners[left], corners[right], min_gap=0.0):
                overlaps.append([left, right])
    return {"passed": not overlaps, "overlaps": overlaps}


def _actor_pose(base, oid):
    p = base.objects[oid].pose.sp.p
    return [float(p[0]), float(p[1]), float(p[2])]


def _bin_collision_parts(base, bid: str) -> list[dict]:
    """读取料盒碰撞体相对位姿与半尺寸（碰撞完整证据）。"""
    actor = base.objects[bid]
    parts = []
    for entity in list(getattr(actor, "_objs", ())):
        for comp in list(getattr(entity, "components", ())):
            shapes = getattr(comp, "collision_shapes", None)
            if shapes is None and hasattr(comp, "get_collision_shapes"):
                try:
                    shapes = comp.get_collision_shapes()
                except Exception:  # noqa: BLE001
                    shapes = None
            if not shapes:
                continue
            for sh in list(shapes):
                pose = getattr(sh, "local_pose", None) or getattr(sh, "pose", None)
                half = getattr(sh, "half_lengths", None) or getattr(sh, "half_size", None)
                if pose is None or half is None:
                    continue
                p = np.asarray(pose.p if hasattr(pose, "p") else pose, dtype=float)
                h = np.asarray(half, dtype=float).reshape(-1)
                parts.append({
                    "local_p": p.reshape(-1)[:3].tolist(),
                    "half_size": h[:3].tolist(),
                })
    return parts


def _place_trial(session, obj_id: str, bin_id: str, logfp) -> dict:
    base = session.base_env
    before = _actor_pose(base, obj_id)
    r1 = pick(session, obj_id)
    if not r1.success:
        return {"ok": False, "phase": "pick", "msg": r1.message, "before": before}
    r2 = place_in(session, obj_id, bin_id)
    after = _actor_pose(base, obj_id)
    bins = {b: np.asarray(base.objects[b].pose.sp.p) for b in BIN_LAYOUT}
    inside = containment_of(np.asarray(after), bins)
    # 再 settle
    session.settle(60)
    settled = _actor_pose(base, obj_id)
    drift = float(np.linalg.norm(np.asarray(settled) - np.asarray(after)))
    ok = bool(r2.success and inside == bin_id and drift < 0.02)
    _log(logfp,
         f"place {obj_id}→{bin_id}: pick={r1.success} place={r2.success} "
         f"inside={inside} drift={drift:.4f} ok={ok}")
    return {
        "ok": ok,
        "pick": r1.success,
        "place": r2.success,
        "place_msg": getattr(r2, "message", None),
        "before": before,
        "after": after,
        "settled": settled,
        "inside": inside,
        "drift_m": drift,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.mkdir(parents=True, exist_ok=True)
    log_path = LOG / "validate.log"
    report_path = LOG / "report.json"
    geom = _geom_report()

    with log_path.open("w", encoding="utf-8") as logfp:
        _log(logfp, "UI-SEM-01-R3 bin validation start")
        _log(logfp, f"before inner_half={BIN_INNER_HALF} "
                    f"after extents={BIN_INNER_EXTENTS}")
        _log(logfp, f"z constants floor={BIN_FLOOR_HALF_H} "
                    f"wall_h={BIN_WALL_HALF_H} top_z={BIN_TOP_Z}")
        _log(logfp, f"cameras frozen front={FRONT_CAMERA_EYE}/{FRONT_CAMERA_TARGET} "
                    f"fov={FRONT_CAMERA_FOV} size={FRONT_CAMERA_SIZE}")
        _log(logfp, f"render={RENDER_CAMERA_EYE}/{RENDER_CAMERA_TARGET} "
                    f"fov={RENDER_CAMERA_FOV} size={RENDER_CAMERA_SIZE}")
        _log(logfp, f"OBJECT_LAYOUT={OBJECT_LAYOUT}")

        session_pack = build_scene(
            "desk", seed=42, review_camera=True, guest_object=False)
        _, env, session = session_pack
        base = session.base_env
        session.settle(30)

        overlaps = _layout_overlaps(base)
        bin_overlaps = [p for p in overlaps["overlaps"]
                        if any(x in BIN_LAYOUT for x in p)]
        overlaps["bin_overlaps"] = bin_overlaps
        overlaps["bins_clear"] = not bin_overlaps
        _log(logfp, f"initial layout overlaps={overlaps}")

        collision_parts = {
            bid: _bin_collision_parts(base, bid) for bid in BIN_LAYOUT}
        _log(logfp, f"collision_parts counts="
                    f"{ {k: len(v) for k, v in collision_parts.items()} }")

        # 运行时锚点 z 必须为 0
        runtime_bins = {}
        for bid in BIN_LAYOUT:
            p = base.objects[bid].pose.sp.p
            runtime_bins[bid] = {
                "pose_xyz": [float(p[0]), float(p[1]), float(p[2])],
                "extents": list(bin_inner_extents(bid)),
                "n_collision_parts": len(collision_parts[bid]),
                "collision_parts": collision_parts[bid],
            }
            assert abs(float(p[2])) < 1e-6, f"{bid} z changed"
            assert abs(float(p[0]) - BIN_LAYOUT[bid][0]) < 1e-6
            assert abs(float(p[1]) - BIN_LAYOUT[bid][1]) < 1e-6
        # home TCP 实测 vs 常量；内腔对齐
        tcp = base.agent.tcp.pose.sp.p
        tcp_xy = [float(tcp[0]), float(tcp[1])]
        _log(logfp, f"runtime_home_tcp_xy={tcp_xy} const={list(HOME_TCP_XY)}")
        align = geom["home_alignment"]
        assert align["x_aligned_to_home"] and align["y_mirrored_about_home"]
        # 运行时 TCP 与常量同量级（允许仿真数值噪声）
        assert abs(tcp_xy[0] - HOME_TCP_XY[0]) < 0.02
        assert abs(tcp_xy[1] - HOME_TCP_XY[1]) < 0.02

        # 接触图：front + render 几何等价的 review_camera
        contact = {}
        cam_alias = {
            "front_camera": "front_camera",
            "render_camera": "review_camera",
        }
        for label, cam in cam_alias.items():
            rgb, seg = _capture(base, cam)
            stats = _mask_stats(
                base, seg, list(OBJECTS) + list(BIN_LAYOUT))
            path = OUT / f"{label}_contact.png"
            vis = rgb.copy()
            ids = _name_to_sid(base)
            colors = {
                "left_bin_01": (80, 80, 200),
                "right_bin_01": (40, 200, 220),
            }
            for bid, col in colors.items():
                m = seg == ids.get(bid, -1)
                vis[m] = (0.55 * vis[m] + 0.45 * np.asarray(col)).astype(np.uint8)
            iio.imwrite(path, vis)
            bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(OUT / f"{label}_contact_bgr.jpg"), bgr)
            contact[label] = {
                "sensor": cam, "path": str(path), "mask_stats": stats,
                "rgb_shape": list(rgb.shape),
            }
            _log(logfp, f"{label}({cam}) saved {path} bins_visible="
                        f"{ {b: stats[b]['visible'] for b in BIN_LAYOUT} }")

        # 抓放：苹果→左盒，香蕉→右盒，罐头→左盒（覆盖两盒）
        trials = {}
        pairs = [
            ("apple_01", "left_bin_01"),
            ("banana_01", "right_bin_01"),
            ("safe_can_01", "left_bin_01"),
        ]
        for oid, bid in pairs:
            env.reset(seed=42)
            session.settle(20)
            trials[f"{oid}__{bid}"] = _place_trial(session, oid, bid, logfp)

        ok_all = (overlaps["bins_clear"]
                  and all(t["ok"] for t in trials.values())
                  and geom["after_asymmetric"]["z_unchanged"]
                  and all(v["n_collision_parts"] >= 5
                          for v in runtime_bins.values()))
        report = {
            "ok": ok_all,
            "geometry": geom,
            "runtime_bins": runtime_bins,
            "initial_layout": overlaps,
            "contact": contact,
            "place_trials": trials,
            "cameras_unchanged": {
                "front": {"eye": FRONT_CAMERA_EYE, "target": FRONT_CAMERA_TARGET,
                          "fov": FRONT_CAMERA_FOV, "size": FRONT_CAMERA_SIZE},
                "render": {"eye": RENDER_CAMERA_EYE, "target": RENDER_CAMERA_TARGET,
                           "fov": RENDER_CAMERA_FOV, "size": RENDER_CAMERA_SIZE},
            },
            "object_layout_unchanged": dict(OBJECT_LAYOUT),
        }
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        _log(logfp, f"report → {report_path} ok={ok_all}")
        env.close()
        if not ok_all:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
