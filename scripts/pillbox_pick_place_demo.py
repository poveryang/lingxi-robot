#!/usr/bin/env python
"""PILLBOX-01 动图证据：真实执行一次 pick -> place_in(ok_bin_01)。"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

from lingxi.scene.registry import build_scene
from lingxi.simulation.pillbox_scene import DEFAULT_PILLBOX_YCB_ID, OK_BIN_ID
from lingxi.skills.core import pick, place_in

ROOT = Path(__file__).resolve().parents[1]
OUT_VIDEO_DIR = ROOT / "artifacts/videos/pillbox"
OUT_LOG_DIR = ROOT / "artifacts/logs/pillbox"
SOURCE_ID = "pillbox_01"


def main() -> int:
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = OUT_VIDEO_DIR / f"pick_place_in_ok_bin_{stamp}.mp4"
    log_path = OUT_LOG_DIR / f"pick_place_demo_{stamp}.json"
    latest_path = OUT_LOG_DIR / "pick_place_demo_latest.json"

    _, env, session = build_scene(
        "pillbox",
        seed=42,
        pillbox_ycb_id=DEFAULT_PILLBOX_YCB_ID,
    )
    session.capture_every = 1
    session._recording_interval_s = 1 / 25  # 真实壁钟节奏，不做加速伪造

    report: dict = {
        "task": "PILLBOX-01",
        "stamp": stamp,
        "scene": "pillbox",
        "pillbox_ycb_id": DEFAULT_PILLBOX_YCB_ID,
        "source_id": SOURCE_ID,
        "target_id": OK_BIN_ID,
        "action": "pick_then_place_in_ok_bin",
        "pick_success": False,
        "place_in_success": False,
        "success": False,
        "video_path": str(video_path),
    }

    try:
        env.reset(seed=42)
        session.sync_after_reset()
        session.start_recording(external=False)
        session.settle(8)
        pick_res = pick(session, SOURCE_ID)
        report["pick"] = {
            "success": bool(pick_res.success),
            "phase": pick_res.phase,
            "message": pick_res.message,
            "error_code": str(getattr(pick_res, "error_code", None)),
        }
        report["pick_success"] = bool(pick_res.success)
        if pick_res.success:
            place_res = place_in(session, SOURCE_ID, OK_BIN_ID)
            report["place_in"] = {
                "success": bool(place_res.success),
                "phase": place_res.phase,
                "message": place_res.message,
                "error_code": str(getattr(place_res, "error_code", None)),
            }
            report["place_in_success"] = bool(place_res.success)
        else:
            report["place_in"] = {
                "success": False,
                "phase": "skipped",
                "message": "pick 失败，未执行 place_in",
                "error_code": None,
            }
        session.settle(18)
        session.stop_recording()
        saved = session.flush_video(video_path)
        report["video_saved"] = saved is not None
        report["video_path"] = str(saved or video_path)
        report["success"] = bool(report["pick_success"] and report["place_in_success"])
    finally:
        env.close()

    text = json.dumps(report, ensure_ascii=False, indent=2)
    log_path.write_text(text)
    latest_path.write_text(text)
    print(text)
    print("WROTE", log_path)
    print("WROTE", latest_path)
    print("WROTE", report["video_path"])
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
