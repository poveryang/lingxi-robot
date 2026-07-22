#!/usr/bin/env python
"""OVD-01-A：对选中 guest 配置做 5 次重复演示；YOLOE 魔方 top1/2 必须 5/5。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from mani_skill.utils.structs.pose import Pose

os.environ.setdefault("LINGXI_PERCEPTION", "rgbd_model")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ovd01a_enumerate_guest import (  # noqa: E402
    CLOSED_WEIGHTS, DEVICE, HIT_IOU, OUT_DIR, PROMPT, YOLOE_WEIGHTS,
    capture_rgbd_seg, check_reachable, closed_overlap_on_gt, rubiks_gt_mask,
    set_guest_xy, yoloe_raw_cube,
)

XY = (-0.02, 0.18)
SEED = 33
N = 5


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    from lingxi.scene.registry import build_scene
    from lingxi.simulation import desk_scene as ds

    ds.GUEST_LAYOUT["rubiks_01"] = XY
    ovd = YOLO(str(YOLOE_WEIGHTS))
    pe = ovd.get_text_pe([PROMPT])
    ovd.set_classes([PROMPT], pe)
    ovd.predict(np.zeros((480, 640, 3), dtype=np.uint8),
                conf=0.01, verbose=False, device=DEVICE, max_det=30)
    closed = YOLO(str(CLOSED_WEIGHTS))
    closed.predict(np.zeros((480, 640, 3), dtype=np.uint8),
                   conf=0.25, verbose=False, device=DEVICE, max_det=30)

    _, env, session = build_scene(
        "desk", seed=SEED, guest_object=True, spawn_noise=0.0)
    base = env.unwrapped
    z = float(base._ycb_z["rubiks_01"]) + 0.008
    rows = []
    try:
        for i in range(N):
            env.reset(seed=SEED)
            if hasattr(session, "world") and session.world is not None:
                session.world.reset()
            set_guest_xy(base, XY, z)
            session.settle(16)
            rgb, _, seg = capture_rgbd_seg(env)
            gt = rubiks_gt_mask(base, seg)
            closed_hits = closed_overlap_on_gt(closed, rgb, gt)
            best, top5, ms, _ = yoloe_raw_cube(ovd, rgb, gt)
            ok = bool(best and best["rank"] <= 2 and best["iou"] >= HIT_IOU)
            reach, planner = check_reachable(session, base)
            rec = {
                "rep": i,
                "ok_top2": ok,
                "yoloe_best_cube": best,
                "yoloe_top5": top5,
                "closed_fp_on_gt": closed_hits,
                "gt_pixels": int(gt.sum() // 255),
                "reachable": reach,
                "planner": planner,
                "infer_ms": round(ms, 2),
            }
            rows.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
    finally:
        env.close()

    n_ok = sum(1 for r in rows if r["ok_top2"])
    summary = {
        "card": "OVD-01-A",
        "phase": "repeat5",
        "xy": list(XY),
        "seed": SEED,
        "n": N,
        "n_ok_top2": n_ok,
        "verdict": "PASS" if n_ok == N else "FAIL",
        "reason": None if n_ok == N else f"YOLOE cube top1/2 {n_ok}/{N} < {N}/{N}",
        "rows": rows,
        "bias_disclosure": (
            "闭集对 GT 魔方仍有高置信误检（常为 apple）；"
            "本配置是枚举中 rank<=2 且闭集误检 conf 最低者，"
            "不是无把闭集误检压到低置信的配置。运行时不使用 GT 选候选。"
        ),
    }
    path = OUT_DIR / "repeat5.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("VERDICT", summary["verdict"], summary["reason"], "→", path)
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
