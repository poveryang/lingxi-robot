#!/usr/bin/env python
"""PACKAGE-01 抓取选盒 spike：候选盒 5 次抓取→放盒统计。"""

from __future__ import annotations

import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

import imageio.v2 as iio
import numpy as np

os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

from mani_skill import ASSET_DIR

from lingxi.scene.registry import build_scene
from lingxi.simulation.package_scene import (
    BIN_LAYOUT,
    DEFAULT_PACKAGE_YCB_ID,
    NG_BIN_ID,
    OK_BIN_ID,
    PACKAGE_IDS,
    PACKAGE_LAYOUT,
)
from lingxi.skills.core import pick, place_in

ROOT = Path(__file__).resolve().parents[1]
OUT_LOG_DIR = ROOT / "artifacts/logs/package"
OUT_IMG_DIR = ROOT / "artifacts/images/package"
N_TRIALS = 5
TRIAL_SEED = 42

CANDIDATES = [
    ("004_sugar_box", "sugar_box"),
    ("008_pudding_box", "pudding_box"),
    ("009_gelatin_box", "gelatin_box"),
]

# 尺寸越接近该目标越像药盒（用于同成功数时的次序）
TARGET_FOOTPRINT_M = 0.085
TARGET_HEIGHT_M = 0.035
PACKAGE_LIKE_HEIGHT_CAP_M = 0.090


def _log(fp, msg: str):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fp:
        fp.write(line + "\n")
        fp.flush()


def _ycb_size(ycb_id: str) -> dict:
    db = json.loads((ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json").read_text())
    e = db[ycb_id]
    scale = float(e.get("scales", [1.0])[0])
    bmin = np.asarray(e["bbox"]["min"], dtype=np.float64) * scale
    bmax = np.asarray(e["bbox"]["max"], dtype=np.float64) * scale
    size = bmax - bmin
    return {
        "xyz_m": size.tolist(),
        "footprint_long_m": float(max(size[0], size[1])),
        "footprint_short_m": float(min(size[0], size[1])),
        "height_m": float(size[2]),
        "z0_on_table": float(-bmin[2] + 0.002),
    }


def _package_like_score(size: dict) -> float:
    h = size["height_m"]
    long_edge = size["footprint_long_m"]
    if h > PACKAGE_LIKE_HEIGHT_CAP_M:
        return -1.0
    return 1.0 - (
        abs(long_edge - TARGET_FOOTPRINT_M) + abs(h - TARGET_HEIGHT_M)
    )


def _capture_preview(base_env, out_path: Path):
    frame = base_env.render()
    arr = frame[0].cpu().numpy() if hasattr(frame, "cpu") else frame[0]
    iio.imwrite(out_path, arr)


def _run_candidate(ycb_id: str, label: str, fp) -> dict:
    size = _ycb_size(ycb_id)
    rep: dict = {
        "ycb_id": ycb_id,
        "label": label,
        "size": size,
        "package_like_score": _package_like_score(size),
        "n_trials": N_TRIALS,
        "trials": [],
        "n_ok": 0,
        "n_pick_ok": 0,
    }
    _log(
        fp,
        f"=== candidate={label} ycb={ycb_id} size={size['xyz_m']} "
        f"package_like={rep['package_like_score']:.4f} ===",
    )
    _, env, session = build_scene(
        "package",
        seed=TRIAL_SEED,
        package_ycb_id=ycb_id,
        review_camera=False,
    )
    session.capture_every = 10**9
    try:
        for i in range(1, N_TRIALS + 1):
            env.reset(seed=TRIAL_SEED + i)
            session.open_gripper()
            session.settle(12)
            source_id = PACKAGE_IDS[(i - 1) % len(PACKAGE_IDS)]
            row = {
                "trial": i,
                "source_id": source_id,
                "target_bin": OK_BIN_ID,
                "pick_success": False,
                "place_success": False,
                "ok": False,
                "first_fail": None,
            }
            r_pick = pick(session, source_id)
            row["pick"] = {
                "success": bool(r_pick.success),
                "phase": r_pick.phase,
                "message": r_pick.message,
                "error_code": str(getattr(r_pick, "error_code", None)),
            }
            if r_pick.success:
                rep["n_pick_ok"] += 1
                row["pick_success"] = True
            else:
                row["first_fail"] = {"phase": "pick", "message": r_pick.message}
                rep["trials"].append(row)
                _log(fp, f"  t{i} FAIL pick: {r_pick.message}")
                continue

            r_place = place_in(session, source_id, OK_BIN_ID)
            row["place_in"] = {
                "success": bool(r_place.success),
                "phase": r_place.phase,
                "message": r_place.message,
                "error_code": str(getattr(r_place, "error_code", None)),
            }
            row["place_success"] = bool(r_place.success)
            if r_place.success:
                row["ok"] = True
                rep["n_ok"] += 1
                rep["trials"].append(row)
                _log(fp, f"  t{i} OK pick+place_in")
                continue

            row["first_fail"] = {"phase": "place_in", "message": r_place.message}
            _log(fp, f"  t{i} FAIL place_in: {r_place.message}")
            if session.world.grasped_id() is not None:
                session.open_gripper()
                session.settle(15)
            rep["trials"].append(row)
    except Exception as exc:  # noqa: BLE001
        rep["fatal"] = repr(exc)
        rep["traceback"] = traceback.format_exc()
        _log(fp, f"  FATAL {exc!r}")
    finally:
        env.close()
    rep["summary"] = {
        "pick_success": f"{rep['n_pick_ok']}/{N_TRIALS}",
        "pick_place_success": f"{rep['n_ok']}/{N_TRIALS}",
    }
    return rep


def _select_candidate(results: dict[str, dict]) -> tuple[str, dict]:
    # 主排序：pick+place 成功数；次排序：像药盒；再按 pick 成功数
    ranked = sorted(
        results.items(),
        key=lambda kv: (
            kv[1].get("n_ok", 0),
            kv[1].get("package_like_score", -1.0),
            kv[1].get("n_pick_ok", 0),
        ),
        reverse=True,
    )
    return ranked[0]


def _render_selected_preview(ycb_id: str, out_path: Path):
    _, env, session = build_scene(
        "package",
        seed=TRIAL_SEED,
        package_ycb_id=ycb_id,
        review_camera=True,
    )
    session.capture_every = 10**9
    try:
        session.settle(20)
        _capture_preview(env.unwrapped, out_path)
    finally:
        env.close()


def main():
    OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = OUT_LOG_DIR / f"package_spike_{stamp}.log"
    json_path = OUT_LOG_DIR / f"package_spike_{stamp}.json"
    latest_path = OUT_LOG_DIR / "package_spike_latest.json"
    preview_path = OUT_IMG_DIR / f"package_scene_preview_{stamp}.png"

    out: dict = {
        "task": "PACKAGE-01",
        "stamp": stamp,
        "policy": {
            "n_trials": N_TRIALS,
            "action": "pick_then_place_in_ok_bin",
            "scene_layout": {
                "bins": BIN_LAYOUT,
                "packagees": PACKAGE_LAYOUT,
                "ok_bin": OK_BIN_ID,
                "ng_bin": NG_BIN_ID,
            },
            "default_scene_ycb": DEFAULT_PACKAGE_YCB_ID,
        },
        "candidates": {},
        "selected": None,
        "preview_image": None,
    }

    with open(log_path, "w", encoding="utf-8") as fp:
        _log(fp, "package spike start")
        for ycb_id, label in CANDIDATES:
            rep = _run_candidate(ycb_id, label, fp)
            out["candidates"][label] = rep
            _log(
                fp,
                f"candidate={label} pick={rep['n_pick_ok']}/{N_TRIALS} "
                f"pick_place={rep['n_ok']}/{N_TRIALS}",
            )
        selected_label, selected_rep = _select_candidate(out["candidates"])
        out["selected"] = {
            "label": selected_label,
            "ycb_id": selected_rep["ycb_id"],
            "pick_success": f"{selected_rep['n_pick_ok']}/{N_TRIALS}",
            "pick_place_success": f"{selected_rep['n_ok']}/{N_TRIALS}",
            "package_like_score": selected_rep["package_like_score"],
            "reason": (
                "按 pick+place 成功数优先；同分按药盒形态分与 pick 成功数排序"
            ),
        }
        _render_selected_preview(selected_rep["ycb_id"], preview_path)
        out["preview_image"] = str(preview_path)
        out["log_path"] = str(log_path)
        _log(
            fp,
            f"selected={selected_label} ycb={selected_rep['ycb_id']} "
            f"pick_place={selected_rep['n_ok']}/{N_TRIALS}",
        )

    text = json.dumps(out, ensure_ascii=False, indent=2)
    json_path.write_text(text)
    latest_path.write_text(text)
    print("WROTE", json_path)
    print("WROTE", latest_path)
    print("WROTE", preview_path)
    print("WROTE", log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
