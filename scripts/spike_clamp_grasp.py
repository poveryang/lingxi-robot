#!/usr/bin/env python
"""夹钳 5 次连续抓放 spike（CONV-01）。layout=v2；首次失败保留原样并停止。

  CUDA_VISIBLE_DEVICES=2 uv run python scripts/spike_clamp_grasp.py
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sapien

os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

from lingxi.scene.registry import build_scene
from lingxi.skills.core import pick, place_in

N_TRIALS = 5
OUT = Path("artifacts/logs/conv-01")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "stamp": stamp,
        "object": "part_clamp_01",
        "ycb": "050_medium_clamp",
        "n_trials": N_TRIALS,
        "layout": "v2",
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "trials": [],
    }
    t0 = time.time()
    _, env, session = build_scene("conveyor", seed=0, layout="v2")
    session.capture_every = 10**9
    base = env.unwrapped
    session.settle(40)
    oid = "part_clamp_01"
    z = base._part_z[oid]
    cx = base.layout.belt_x_center
    sy = base.layout.station_y

    for i in range(N_TRIALS):
        x = cx + 0.012 * (i % 3 - 1)
        yaw = np.pi / 2 + float(np.random.uniform(-0.15, 0.15))
        q = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
        base.objects[oid].set_pose(sapien.Pose(p=[x, sy, z], q=q))
        session.settle(25)
        r = pick(session, oid)
        if not r.success:
            trial = {"i": i + 1, "ok": False, "phase": "pick",
                     "message": r.message, "error_code": str(r.error_code)}
            report["trials"].append(trial)
            report["first_fail"] = trial
            report["passed"] = False
            print(f"FAIL t{i+1} pick: {r.message}")
            break
        r2 = place_in(session, oid, "good_bin_01")
        if not r2.success:
            session.open_gripper()
            session.settle(20)
            trial = {"i": i + 1, "ok": False, "phase": "place",
                     "message": r2.message, "error_code": str(r2.error_code)}
            report["trials"].append(trial)
            report["first_fail"] = trial
            report["passed"] = False
            print(f"FAIL t{i+1} place: {r2.message}")
            break
        trial = {"i": i + 1, "ok": True}
        report["trials"].append(trial)
        print(f"OK t{i+1}")
        session.open_gripper()
        session.settle(30)
    else:
        report["passed"] = True

    env.close()
    report["elapsed_s"] = round(time.time() - t0, 2)
    path = OUT / f"clamp_spike_{stamp}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    latest = OUT / "clamp_spike_latest.json"
    latest.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("SUMMARY", "PASS" if report.get("passed") else "FAIL", path)
    if not report.get("passed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
