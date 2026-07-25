#!/usr/bin/env python
"""PACKAGE 全流程演示薄壳：组合基础动作原语。"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

from lingxi.execution.package_runtime import inspect_one_package
from lingxi.perception.package_photo import build_photo_wall
from lingxi.scene.catalog import PACKAGE_IDS, is_ng
from lingxi.scene.package_trace import summarize_trace_rows
from lingxi.scene.registry import build_scene
from lingxi.simulation.package_scene import (
    DEFAULT_PACKAGE_YCB_ID,
    INSPECT_PLATFORM_COLOR_RGBA,
    INSPECT_PLATFORM_HALF_SIZE,
    INSPECT_PLATFORM_ID,
    INSPECT_PLATFORM_TOP_Z,
    INSPECT_PLATFORM_XY,
    NG_BIN_ID,
    OK_BIN_ID,
)
from lingxi.skills.core import pick, place_in, place_on

ROOT = Path(__file__).resolve().parents[1]
OUT_VIDEO_DIR = ROOT / "artifacts/videos/package"
OUT_LOG_DIR = ROOT / "artifacts/logs/package"
OUT_IMAGE_DIR = ROOT / "artifacts/images/package"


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
        "package",
        seed=42,
        package_ycb_id=DEFAULT_PACKAGE_YCB_ID,
    )
    session.capture_every = 1
    session._recording_interval_s = 1 / 25

    report = {
        "task": "PACKAGE-05",
        "stamp": stamp,
        "scene": "package",
        "package_ycb_id": DEFAULT_PACKAGE_YCB_ID,
        "inspect_platform_id": INSPECT_PLATFORM_ID,
        "inspect_platform_half_size": [float(v) for v in INSPECT_PLATFORM_HALF_SIZE],
        "inspect_platform_top_z": float(INSPECT_PLATFORM_TOP_Z),
        "inspect_platform_color_rgba": [float(v) for v in INSPECT_PLATFORM_COLOR_RGBA],
        "inspect_xy": [float(INSPECT_PLATFORM_XY[0]), float(INSPECT_PLATFORM_XY[1])],
        "video_path": str(video_path),
        "photo_wall_path": str(photo_wall_path),
        "trace_records": [],
        "boxes": [],
        "summary": {},
    }

    try:
        env.reset(seed=42)
        session.sync_after_reset()
        session.start_recording(external=False)
        session.settle(10)
        saved_photo_paths: list[str] = []
        for oid in PACKAGE_IDS:
            ng_flag = bool(is_ng(oid))
            target_id = NG_BIN_ID if ng_flag else OK_BIN_ID
            row = {
                "object_id": oid,
                "is_ng": ng_flag,
                "target_bin": target_id,
                "steps": {},
                "success": False,
                "photo_path": None,
            }
            pick_res = pick(session, oid)
            row["steps"]["pick_from_cluster"] = _result_dict(pick_res)
            if pick_res.success:
                row["steps"]["place_to_platform"] = _result_dict(
                    place_on(session, oid, INSPECT_PLATFORM_ID)
                )
            else:
                row["steps"]["place_to_platform"] = _fail("skipped", "pick 失败，未执行放平台")

            if row["steps"]["place_to_platform"]["success"]:
                inspect_res = inspect_one_package(
                    session,
                    object_id=oid,
                    photo_dir=photo_dir,
                    routed_bin="inspect_only",
                )
                row["steps"]["inspect"] = {
                    "success": bool(inspect_res["success"]),
                    "phase": inspect_res["phase"],
                    "message": inspect_res["message"],
                    "error_code": inspect_res["error_code"],
                }
                trace_row = inspect_res.get("trace_row")
                if trace_row:
                    report["trace_records"].append(dict(trace_row))
                if inspect_res.get("photo_path"):
                    row["photo_path"] = str(inspect_res["photo_path"])
                    saved_photo_paths.append(str(inspect_res["photo_path"]))
            else:
                row["steps"]["inspect"] = _fail("skipped", "未放到平台，跳过质检")

            if row["steps"]["place_to_platform"]["success"]:
                pick_back = pick(session, oid)
                row["steps"]["pick_from_platform"] = _result_dict(pick_back)
            else:
                row["steps"]["pick_from_platform"] = _fail("skipped", "未放平台，无法回抓")

            if row["steps"]["pick_from_platform"]["success"]:
                row["steps"]["place_in_route"] = _result_dict(place_in(session, oid, target_id))
            else:
                row["steps"]["place_in_route"] = _fail("skipped", "回抓失败，未执行路由放置")
            row["success"] = all(
                row["steps"][k]["success"]
                for k in ("pick_from_cluster", "place_to_platform", "inspect", "pick_from_platform", "place_in_route")
            )
            report["boxes"].append(row)

        if saved_photo_paths:
            n_cols = 3 if len(saved_photo_paths) == 6 else 5
            wall = build_photo_wall(
                [Path(p) for p in saved_photo_paths],
                photo_wall_path,
                n_cols=n_cols,
            )
            report["photo_wall_path"] = str(wall)
            report["photo_wall_n_cols"] = int(n_cols)
            report["photo_count"] = len(saved_photo_paths)
        else:
            report["photo_wall_path"] = None
            report["photo_count"] = 0
        report["saved_photo_paths"] = saved_photo_paths
        report["trace_summary"] = summarize_trace_rows(report["trace_records"])
        session.settle(20)
        session.stop_recording()
        saved = session.flush_video(video_path)
        report["video_saved"] = saved is not None
        report["video_path"] = str(saved or video_path)
    finally:
        env.close()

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
