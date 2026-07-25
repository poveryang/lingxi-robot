#!/usr/bin/env python
"""PACKAGE 全流程演示薄壳：调用运行时模块。"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

from lingxi.execution.package_runtime import run_package_qc_cycle
from lingxi.perception.package_photo import build_photo_wall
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

ROOT = Path(__file__).resolve().parents[1]
OUT_VIDEO_DIR = ROOT / "artifacts/videos/package"
OUT_LOG_DIR = ROOT / "artifacts/logs/package"
OUT_IMAGE_DIR = ROOT / "artifacts/images/package"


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
        "task": "PACKAGE-04",
        "stamp": stamp,
        "scene": "package",
        "package_ycb_id": DEFAULT_PACKAGE_YCB_ID,
        "inspect_platform_id": INSPECT_PLATFORM_ID,
        "inspect_platform_half_size": [float(v) for v in INSPECT_PLATFORM_HALF_SIZE],
        "inspect_platform_top_z": float(INSPECT_PLATFORM_TOP_Z),
        "inspect_platform_color_rgba": [float(v) for v in INSPECT_PLATFORM_COLOR_RGBA],
        "inspect_xy": [float(INSPECT_PLATFORM_XY[0]), float(INSPECT_PLATFORM_XY[1])],
        "process": {
            "staging": "inspect_platform_01",
            "each": True,
            "inspect": "photo",
            "route": {"ng": NG_BIN_ID, "default": OK_BIN_ID},
        },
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
        cycle = run_package_qc_cycle(
            session,
            photo_dir=photo_dir,
            process=report["process"],
        )
        report.update(cycle)
        if cycle["saved_photo_paths"]:
            n_cols = 3 if len(cycle["saved_photo_paths"]) == 6 else 5
            wall = build_photo_wall(
                [Path(p) for p in cycle["saved_photo_paths"]],
                photo_wall_path,
                n_cols=n_cols,
            )
            report["photo_wall_path"] = str(wall)
            report["photo_wall_n_cols"] = int(n_cols)
        else:
            report["photo_wall_path"] = None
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
