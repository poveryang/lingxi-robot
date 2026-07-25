#!/usr/bin/env python
"""PILLBOX-02B 全流程演示：平台中转腕拍 + NG 叠标 + 路由落盒。"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import sapien

os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

from lingxi.perception.enrollment import _hand_to_tcp, _ik_to_lookat, capture_hand_rgb
from lingxi.perception.pillbox_photo import (
    build_photo_wall,
    default_roi_rect,
    save_pillbox_photo,
)
from lingxi.scene.catalog import PILLBOX_IDS, is_ng
from lingxi.scene.pillbox_trace import build_trace_row, summarize_trace_rows, trace_id_for_object
from lingxi.scene.registry import build_scene
from lingxi.simulation.pillbox_scene import (
    DEFAULT_PILLBOX_YCB_ID,
    INSPECT_PLATFORM_COLOR_RGBA,
    INSPECT_PLATFORM_HALF_SIZE,
    INSPECT_PLATFORM_ID,
    INSPECT_PLATFORM_TOP_Z,
    INSPECT_PLATFORM_XY,
    NG_BIN_ID,
    OK_BIN_ID,
)
from lingxi.skills.core import CARRY_Z, pick, place_in

ROOT = Path(__file__).resolve().parents[1]
OUT_VIDEO_DIR = ROOT / "artifacts/videos/pillbox"
OUT_LOG_DIR = ROOT / "artifacts/logs/pillbox"
OUT_IMAGE_DIR = ROOT / "artifacts/images/pillbox"

INSPECT_XY = INSPECT_PLATFORM_XY
INSPECT_RELEASE_Z = INSPECT_PLATFORM_TOP_Z + 0.072
INSPECT_CAMERA_EYE_Z = INSPECT_PLATFORM_TOP_Z + 0.165
INSPECT_CAMERA_TARGET_Z = INSPECT_PLATFORM_TOP_Z + 0.022


def _result_dict(res) -> dict:
    return {
        "success": bool(res.success),
        "phase": res.phase,
        "message": res.message,
        "error_code": str(getattr(res, "error_code", None)),
    }


def _fail(phase: str, message: str, error_code: str | None = None) -> dict:
    return {
        "success": False,
        "phase": phase,
        "message": message,
        "error_code": error_code,
    }


def _ok(phase: str, message: str, **extra) -> dict:
    out = {"success": True, "phase": phase, "message": message, "error_code": None}
    out.update(extra)
    return out


def _place_on_platform_at(session, object_id: str, xy: tuple[float, float]) -> dict:
    if not session.world.is_grasped(object_id):
        return _fail("pre_check", f"夹爪当前未持有 {object_id}")
    tcp_q = session.base_env.agent.tcp.pose.sp.q
    over_pose = sapien.Pose([xy[0], xy[1], CARRY_Z], tcp_q)
    if not session.move_to_pose(over_pose):
        return _fail("move_over", "无法规划到检视位上方", "SkillErrorCode.PLAN_FAILED")
    if not session.world.is_grasped(object_id):
        return _fail("move_over", "移动到检视位上方时掉落", "SkillErrorCode.OBJECT_DROPPED")
    release_pose = sapien.Pose([xy[0], xy[1], INSPECT_RELEASE_Z], tcp_q)
    if not session.move_to_pose(release_pose):
        return _fail("descend", "检视位下降段规划失败", "SkillErrorCode.PLAN_FAILED")
    session.open_gripper()
    session.move_to_pose(over_pose)
    session.settle(15)
    pos = np.asarray(session.world.positions()[object_id], dtype=float)
    if session.world.containment(object_id) is not None or session.world.is_grasped(object_id):
        return _fail("post_check", "药盒未稳定放在检视平台", "SkillErrorCode.VERIFY_FAILED")
    dx = float(pos[0] - xy[0])
    dy = float(pos[1] - xy[1])
    hx, hy, _ = INSPECT_PLATFORM_HALF_SIZE
    if abs(dx) > (hx - 0.01) or abs(dy) > (hy - 0.01):
        return _fail("post_check", "药盒未落在检视平台有效区域", "SkillErrorCode.VERIFY_FAILED")
    if float(pos[2]) < (INSPECT_PLATFORM_TOP_Z + 0.015):
        return _fail("post_check", "药盒高度异常，疑似未稳放到平台", "SkillErrorCode.VERIFY_FAILED")
    return _ok(
        "done",
        "已放到检视平台",
        final_xy=[float(pos[0]), float(pos[1])],
        final_z=float(pos[2]),
    )


def _move_hand_camera_to_inspect(session, t_hand_tcp, xy: tuple[float, float]) -> dict:
    eye = np.array([xy[0], xy[1], INSPECT_CAMERA_EYE_Z], dtype=np.float64)
    tgt = np.array([xy[0], xy[1], INSPECT_CAMERA_TARGET_Z], dtype=np.float64)
    if not _ik_to_lookat(session, eye, tgt, t_hand_tcp):
        return _fail("move_hand_camera", "腕相机俯视位姿 IK 失败", "SkillErrorCode.PLAN_FAILED")
    session.settle(4)
    session.capture_frame()
    return _ok("done", "已移动到腕相机俯视位姿")


def main() -> int:
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = OUT_VIDEO_DIR / f"full_process_{stamp}.mp4"
    log_path = OUT_LOG_DIR / f"full_process_{stamp}.json"
    latest_path = OUT_LOG_DIR / "full_process_latest.json"
    run_image_dir = OUT_IMAGE_DIR / f"run_{stamp}"
    photo_dir = run_image_dir / "wrist_photos"
    photo_wall_path = run_image_dir / "wrist_photo_wall.png"
    photo_dir.mkdir(parents=True, exist_ok=True)

    _, env, session = build_scene(
        "pillbox",
        seed=42,
        pillbox_ycb_id=DEFAULT_PILLBOX_YCB_ID,
    )
    session.capture_every = 1
    # 使用固定交付帧率采样，录制缓冲由 session 有界 ring-buffer 保障。
    session._recording_interval_s = 1 / 25

    report = {
        "task": "PILLBOX-02B",
        "stamp": stamp,
        "scene": "pillbox",
        "pillbox_ycb_id": DEFAULT_PILLBOX_YCB_ID,
        "action": "pick_to_inspect_capture_mark_pick_back_place_in",
        "routing_rule": {"ng_true_to": NG_BIN_ID, "ng_false_to": OK_BIN_ID},
        "inspect_xy": [INSPECT_XY[0], INSPECT_XY[1]],
        "inspect_platform_id": INSPECT_PLATFORM_ID,
        "inspect_platform_half_size": [float(v) for v in INSPECT_PLATFORM_HALF_SIZE],
        "inspect_platform_top_z": float(INSPECT_PLATFORM_TOP_Z),
        "inspect_platform_color_rgba": [float(v) for v in INSPECT_PLATFORM_COLOR_RGBA],
        "hand_camera_expected": "hand_camera",
        "video_path": str(video_path),
        "photo_wall_path": str(photo_wall_path),
        "trace_id_source": "system_assigned_mapping_non_ocr",
        "roi_mode": "fixed_center_fallback",
        "roi_xyxy": None,
        "trace_records": [],
        "boxes": [],
        "summary": {},
    }

    saved_photo_paths: list[Path] = []
    roi_xyxy: tuple[int, int, int, int] | None = None
    try:
        env.reset(seed=42)
        session.sync_after_reset()
        base = env.unwrapped
        report["hand_camera_mounted"] = "hand_camera" in base.scene.sensors
        t_hand_tcp = _hand_to_tcp(base)
        report["hand_camera_check"] = {
            "mounted": bool(report["hand_camera_mounted"]),
            "sensors": sorted(base.scene.sensors.keys()),
        }

        session.start_recording(external=False)
        session.settle(10)

        for oid in PILLBOX_IDS:
            released_before = False
            if session.world.grasped_id() is not None:
                session.open_gripper()
                session.settle(8)
                released_before = True

            ng_flag = bool(is_ng(oid))
            target_id = NG_BIN_ID if ng_flag else OK_BIN_ID
            row = {
                "object_id": oid,
                "id": trace_id_for_object(oid),
                "is_ng": ng_flag,
                "target_bin": target_id,
                "cleanup_release_before_pick": released_before,
                "steps": {},
                "photo_path": None,
                "success": False,
            }

            pick_res = pick(session, oid)
            row["steps"]["pick_from_cluster"] = _result_dict(pick_res)

            if pick_res.success:
                row["steps"]["place_to_inspect"] = _place_on_platform_at(session, oid, INSPECT_XY)
            else:
                row["steps"]["place_to_inspect"] = _fail("skipped", "pick 失败，未执行平台中转放置")

            if row["steps"]["place_to_inspect"]["success"]:
                row["steps"]["move_hand_camera"] = _move_hand_camera_to_inspect(
                    session, t_hand_tcp, INSPECT_XY
                )
            else:
                row["steps"]["move_hand_camera"] = _fail(
                    "skipped", "平台中转放置失败，未执行腕相机俯视移动"
                )

            image_rgb = None
            if row["steps"]["move_hand_camera"]["success"]:
                image_rgb = capture_hand_rgb(session.env, "hand_camera")
                if image_rgb is None:
                    row["steps"]["capture_hand_rgb"] = _fail(
                        "capture", "capture_hand_rgb 返回 None", "no_hand_camera_frame"
                    )
                else:
                    row["steps"]["capture_hand_rgb"] = _ok(
                        "done",
                        "腕拍成功",
                        image_shape=[int(v) for v in image_rgb.shape],
                    )
            else:
                row["steps"]["capture_hand_rgb"] = _fail(
                    "skipped", "俯视移动失败，未执行腕拍"
                )

            if image_rgb is not None:
                if roi_xyxy is None:
                    roi_xyxy = default_roi_rect(image_rgb.shape)
                    report["roi_xyxy"] = [int(v) for v in roi_xyxy]
                path = save_pillbox_photo(
                    image_rgb,
                    photo_dir,
                    oid,
                    is_ng=ng_flag,
                    roi_xyxy=roi_xyxy,
                )
                row["photo_path"] = str(path)
                row["steps"]["save_photo"] = _ok(
                    "done",
                    "照片已保存",
                    path=str(path),
                    ng_overlay=bool(ng_flag),
                    roi_xyxy=[int(v) for v in roi_xyxy],
                )
                saved_photo_paths.append(path)
            else:
                row["steps"]["save_photo"] = _fail("skipped", "无有效腕拍图，未保存")

            pick_back = pick(session, oid)
            row["steps"]["pick_from_inspect"] = _result_dict(pick_back)
            if pick_back.success:
                place_res = place_in(session, oid, target_id)
                row["steps"]["place_in_route"] = _result_dict(place_res)
            else:
                row["steps"]["place_in_route"] = _fail(
                    "skipped", "平台位回抓失败，未执行路由放盒"
                )

            if session.world.grasped_id() is not None:
                session.open_gripper()
                session.settle(8)

            row["success"] = all(
                row["steps"][k]["success"]
                for k in (
                    "pick_from_cluster",
                    "place_to_inspect",
                    "move_hand_camera",
                    "capture_hand_rgb",
                    "save_photo",
                    "pick_from_inspect",
                    "place_in_route",
                )
            )
            row["trace_row"] = build_trace_row(
                object_id=oid,
                is_ng=ng_flag,
                routed_bin=target_id,
                photo_path=row["photo_path"],
            )
            report["boxes"].append(row)
            report["trace_records"].append(dict(row["trace_row"]))

        if len(saved_photo_paths) > 0:
            n_cols = 3 if len(saved_photo_paths) == 6 else 5
            wall = build_photo_wall(saved_photo_paths, photo_wall_path, n_cols=n_cols)
            report["photo_wall_path"] = str(wall)
            report["photo_count"] = len(saved_photo_paths)
            report["photo_wall_n_cols"] = int(n_cols)
        else:
            report["photo_wall_path"] = None
            report["photo_count"] = 0

        session.settle(20)
        session.stop_recording()
        saved = session.flush_video(video_path)
        report["video_saved"] = saved is not None
        report["video_path"] = str(saved or video_path)
    finally:
        env.close()

    ng_rows = [r for r in report["boxes"] if r["is_ng"]]
    ok_rows = [r for r in report["boxes"] if not r["is_ng"]]
    report["trace_summary"] = summarize_trace_rows(report["trace_records"])
    report["summary"] = {
        "n_total": len(report["boxes"]),
        "n_ok_route_objects": len(ok_rows),
        "n_ng_route_objects": len(ng_rows),
        "ok_bin_success": f"{sum(1 for r in ok_rows if r['steps']['place_in_route']['success'])}/{len(ok_rows)}",
        "ng_bin_success": f"{sum(1 for r in ng_rows if r['steps']['place_in_route']['success'])}/{len(ng_rows)}",
        "all_steps_success": all(r["success"] for r in report["boxes"]),
        "ng_object_ids": [r["object_id"] for r in ng_rows],
        "ok_count": int(report["trace_summary"]["ok_count"]),
        "ng_count": int(report["trace_summary"]["ng_count"]),
    }

    text = json.dumps(report, ensure_ascii=False, indent=2)
    log_path.write_text(text)
    latest_path.write_text(text)
    print(text)
    print("WROTE", log_path)
    print("WROTE", latest_path)
    print("WROTE", report["video_path"])
    if report.get("photo_wall_path"):
        print("WROTE", report["photo_wall_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
