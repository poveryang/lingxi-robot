#!/usr/bin/env python
"""PILLBOX-01 全 5 盒路由演示：按 is_ng 路由到 OK/NG 料盒。"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

from lingxi.scene.catalog import PILLBOX_IDS, is_ng
from lingxi.scene.registry import build_scene
from lingxi.simulation.pillbox_scene import DEFAULT_PILLBOX_YCB_ID, NG_BIN_ID, OK_BIN_ID
from lingxi.skills.core import pick, place_in

ROOT = Path(__file__).resolve().parents[1]
OUT_VIDEO_DIR = ROOT / "artifacts/videos/pillbox"
OUT_LOG_DIR = ROOT / "artifacts/logs/pillbox"


def _result_dict(res) -> dict:
    return {
        "success": bool(res.success),
        "phase": res.phase,
        "message": res.message,
        "error_code": str(getattr(res, "error_code", None)),
    }


def main() -> int:
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = OUT_VIDEO_DIR / f"full_sort_{stamp}.mp4"
    log_path = OUT_LOG_DIR / f"full_sort_{stamp}.json"
    latest_path = OUT_LOG_DIR / "full_sort_latest.json"

    _, env, session = build_scene(
        "pillbox",
        seed=42,
        pillbox_ycb_id=DEFAULT_PILLBOX_YCB_ID,
    )
    session.capture_every = 1
    # 以交付帧率采样，避免“加速造假”观感。
    session._recording_interval_s = 1 / 25

    report = {
        "task": "PILLBOX-01",
        "stamp": stamp,
        "scene": "pillbox",
        "pillbox_ycb_id": DEFAULT_PILLBOX_YCB_ID,
        "action": "full_5_pillbox_sort_by_is_ng",
        "routing_rule": {
            "ng_true_to": NG_BIN_ID,
            "ng_false_to": OK_BIN_ID,
        },
        "video_path": str(video_path),
        "boxes": [],
        "summary": {},
    }

    try:
        env.reset(seed=42)
        session.sync_after_reset()
        session.start_recording(external=False)
        session.settle(10)

        for oid in PILLBOX_IDS:
            # 防止上一步失败后仍持物，导致后续 pick pre_check 误报。
            released_before = False
            if session.world.grasped_id() is not None:
                session.open_gripper()
                session.settle(10)
                released_before = True

            ng_flag = bool(is_ng(oid))
            target_id = NG_BIN_ID if ng_flag else OK_BIN_ID
            row = {
                "object_id": oid,
                "is_ng": ng_flag,
                "target_bin": target_id,
                "cleanup_release_before_pick": released_before,
                "pick": None,
                "place_in": None,
                "success": False,
            }

            pick_res = pick(session, oid)
            row["pick"] = _result_dict(pick_res)
            if pick_res.success:
                place_res = place_in(session, oid, target_id)
                row["place_in"] = _result_dict(place_res)
                row["success"] = bool(place_res.success)
            else:
                row["place_in"] = {
                    "success": False,
                    "phase": "skipped",
                    "message": "pick 失败，未执行 place_in",
                    "error_code": None,
                }
                row["success"] = False
            report["boxes"].append(row)

        session.settle(20)
        session.stop_recording()
        saved = session.flush_video(video_path)
        report["video_saved"] = saved is not None
        report["video_path"] = str(saved or video_path)
    finally:
        env.close()

    ng_rows = [r for r in report["boxes"] if r["is_ng"]]
    ok_rows = [r for r in report["boxes"] if not r["is_ng"]]
    report["summary"] = {
        "n_total": len(report["boxes"]),
        "n_ok_route_objects": len(ok_rows),
        "n_ng_route_objects": len(ng_rows),
        "ok_bin_success": f"{sum(1 for r in ok_rows if r['success'])}/{len(ok_rows)}",
        "ng_bin_success": f"{sum(1 for r in ng_rows if r['success'])}/{len(ng_rows)}",
        "all_success": all(r["success"] for r in report["boxes"]),
        "ng_object_ids": [r["object_id"] for r in ng_rows],
    }

    text = json.dumps(report, ensure_ascii=False, indent=2)
    log_path.write_text(text)
    latest_path.write_text(text)
    print(text)
    print("WROTE", log_path)
    print("WROTE", latest_path)
    print("WROTE", report["video_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
