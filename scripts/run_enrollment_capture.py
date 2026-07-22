#!/usr/bin/env python
"""ENROLL-CAP-01 真实桌面采集取证（所有者线程；失败不静默重跑）。

用法：
  uv run python scripts/run_enrollment_capture.py \\
      --out artifacts/dataset --slug rubiks --name 魔方
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/dataset")
    ap.add_argument("--slug", default="rubiks")
    ap.add_argument("--name", default="魔方")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-valid", type=int, default=60)
    ap.add_argument("--holdout", type=int, default=20)
    ap.add_argument("--n-views", type=int, default=5)
    ap.add_argument("--frames-per-view", type=int, default=4)
    ap.add_argument("--flip-rounds", type=int, default=2)
    ap.add_argument("--max-wall-s", type=float, default=180.0)
    args = ap.parse_args()

    os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

    from lingxi.perception.enrollment import (
        EnrollmentConfig,
        EnrollmentStateStore,
        run_enrollment,
        sanitize_enroll_slug,
    )
    from lingxi.scene.registry import build_scene

    slug = sanitize_enroll_slug(args.slug)
    print(f"[enroll] build desk guest+wrist seed={args.seed} slug={slug}")
    t_build = time.monotonic()
    _, env, session = build_scene(
        "desk", seed=args.seed, guest_object=True, wrist_camera=True)
    print(f"[enroll] built in {time.monotonic() - t_build:.1f}s; "
          f"sensors={list(env.unwrapped.scene.sensors)}")
    assert "hand_camera" in env.unwrapped.scene.sensors

    store = EnrollmentStateStore()
    cfg = EnrollmentConfig(
        n_views=args.n_views,
        frames_per_view=args.frames_per_view,
        n_flip_rounds=args.flip_rounds,
        min_valid=args.min_valid,
        target_valid=max(args.min_valid, 80),
        holdout_frames=args.holdout,
        max_wall_s=args.max_wall_s,
        dataset_root=Path(args.out),
    )
    t0 = time.monotonic()
    result = run_enrollment(
        session,
        slug=slug,
        display_name=args.name,
        store=store,
        config=cfg,
    )
    wall = time.monotonic() - t0
    progress = store.get()
    print(json.dumps({
        "result_ok": result.get("ok"),
        "cancelled": result.get("cancelled", False),
        "error": result.get("error"),
        "dataset_dir": result.get("dataset_dir"),
        "wall_s": wall,
        "progress": {k: progress[k] for k in progress if k not in ()},
        "manifest_summary": {
            k: (result.get("manifest") or {}).get(k)
            for k in (
                "valid_frames", "holdout_frames", "n_faces", "faces_seen",
                "training_label_source", "fallback", "recon_quality",
                "wall_clock_s", "shadow_abandoned", "shadow_reason",
            )
        },
    }, indent=2, ensure_ascii=False))

    env.close()
    # 失败不静默重跑：非 0 退出
    if result.get("cancelled"):
        raise SystemExit(2)
    if not result.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
