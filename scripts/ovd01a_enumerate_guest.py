#!/usr/bin/env python
"""OVD-01-A：有限 guest 摆位 + 固定 seed 离线枚举（选配置，不改模型/提示词/阈值）。

对每个 (xy, seed)：
  - 安全门：与闭集物/料盒无 OBB 重叠、前相机 GT 清晰、臂遮挡低、screw 可达
  - 闭集 YOLO：与 GT 魔方重叠的错误已知类 + 置信度（越低越好）
  - YOLOE raw：与 GT 魔方 IoU 最佳候选的 conf 序 rank/conf/IoU（要求 rank≤2）

选中：安全可达清晰 且 YOLOE rank≤2 中，闭集误检置信度最低者。
若不存在 → FAIL 并停。运行时选候选绝不使用 GT/actor ID。

  CUDA_VISIBLE_DEVICES=1 uv run python scripts/ovd01a_enumerate_guest.py

产物：artifacts/logs/ovd-01-a/{enum.jsonl,enum_summary.json,enum.log,preview_*.png}
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from mani_skill.utils.structs.pose import Pose

os.environ.setdefault("LINGXI_PERCEPTION", "rgbd_model")

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts/logs/ovd-01-a"
sys.path.insert(0, str(ROOT / "src"))
from lingxi.perception.runtime_assets import (  # noqa: E402
    YOLOE_WEIGHTS,
    ensure_ultralytics_runtime_assets,
)

CLOSED_WEIGHTS = ROOT / "artifacts/models/desk_v4/best.pt"
ensure_ultralytics_runtime_assets()

PROMPT = "colored cube"  # 冻结，不得改
CONF_THRESH = 0.25
HIT_IOU = 0.30
CLOSED_CONF = 0.25
DEVICE = 0
MIN_GT_PX = 400
MAX_ARM_IN_BBOX = 30
MIN_SEP = 0.075  # 与闭集/料盒中心距

# 有限候选：近景清晰区优先；避开 OBJECT_LAYOUT / BIN_LAYOUT
CANDIDATE_XY = [
    (0.06, -0.20), (0.04, -0.20), (0.08, -0.18), (0.00, -0.20),
    (-0.02, -0.18), (0.10, -0.16), (0.02, -0.16), (0.08, 0.18),
    (0.04, 0.20), (0.00, 0.20), (-0.02, 0.18), (0.10, 0.16),
    (0.12, 0.00), (-0.08, 0.00), (0.00, -0.12), (0.00, 0.12),
    (-0.10, -0.10), (0.12, -0.10), (-0.10, 0.10), (0.06, 0.10),
]
SEEDS = (0, 7, 11, 22, 33, 42)


def _log(fp, msg: str):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fp:
        fp.write(line + "\n")
        fp.flush()


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.astype(bool)
    bb = b.astype(bool)
    inter = np.logical_and(aa, bb).sum()
    union = np.logical_or(aa, bb).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def capture_rgbd_seg(env, camera_name: str = "front_camera"):
    base = env.unwrapped
    sensor = base.scene.sensors[camera_name]
    base.scene.update_render()
    sensor.capture()
    obs = sensor.get_obs(rgb=True, depth=True, position=False, segmentation=True)
    to_np = lambda t: np.asarray(t[0].cpu() if hasattr(t, "cpu") else t[0])
    rgb = to_np(obs["rgb"]).astype(np.uint8)
    depth_m = to_np(obs["depth"]).squeeze(-1).astype(np.float32) / 1000.0
    seg = to_np(obs["segmentation"]).astype(np.int32)
    if seg.ndim == 3:
        seg = seg[..., 0]
    return rgb, depth_m, seg


def rubiks_gt_mask(base, seg: np.ndarray) -> np.ndarray:
    out = np.zeros(seg.shape[:2], dtype=np.uint8)
    for seg_id, obj in base.segmentation_id_map.items():
        if getattr(obj, "name", None) == "rubiks_01":
            out[seg == int(seg_id)] = 255
    return out


def arm_pixels_in_bbox(base, seg: np.ndarray, gt: np.ndarray) -> int:
    if not gt.any():
        return 0
    ys, xs = np.nonzero(gt)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    arm_ids = set()
    for seg_id, obj in base.segmentation_id_map.items():
        name = getattr(obj, "name", "") or ""
        if "panda" in name.lower() or "link" in name.lower() or "finger" in name.lower():
            arm_ids.add(int(seg_id))
    if not arm_ids:
        # fallback：非桌面物/料盒的大连通（机械臂）
        return 0
    crop = seg[y0:y1 + 1, x0:x1 + 1]
    return int(sum(np.sum(crop == sid) for sid in arm_ids))


def closed_overlap_on_gt(closed_model, rgb: np.ndarray, gt: np.ndarray):
    """闭集检测与 GT 魔方重叠的错误类列表（按重叠 IoU 降序）。"""
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    results = closed_model.predict(
        bgr, conf=CLOSED_CONF, verbose=False, device=DEVICE, max_det=30)
    hits = []
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return hits
    r = results[0]
    names = r.names if isinstance(r.names, dict) else {i: n for i, n in enumerate(r.names)}
    for i in range(len(r.boxes)):
        conf = float(r.boxes.conf[i].cpu().numpy())
        cls_id = int(r.boxes.cls[i].cpu().numpy())
        cname = names.get(cls_id, str(cls_id))
        if r.masks is None:
            continue
        mask_small = r.masks.data[i].cpu().numpy()
        mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
        mask_u8 = (mask > 0.5).astype(np.uint8) * 255
        iou = _iou(mask_u8, gt)
        inter = int(np.logical_and(mask_u8 > 0, gt > 0).sum())
        if inter >= 20 or iou >= 0.05:
            hits.append({
                "class": cname,
                "conf": round(conf, 4),
                "iou_vs_gt": round(iou, 4),
                "inter_px": inter,
            })
    hits.sort(key=lambda d: (-d["conf"], -d["iou_vs_gt"]))
    return hits


def yoloe_raw_cube(ovd_model, rgb: np.ndarray, gt: np.ndarray):
    """原始 YOLOE 候选按 conf 降序；事后找与 GT 魔方 IoU 最大者。不参与运行时选择。"""
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    t0 = time.perf_counter()
    results = ovd_model.predict(
        bgr, conf=0.01, verbose=False, device=DEVICE, max_det=30)
    infer_ms = (time.perf_counter() - t0) * 1000
    cands = []
    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        r = results[0]
        for i in range(len(r.boxes)):
            conf = float(r.boxes.conf[i].cpu().numpy())
            if r.masks is None:
                continue
            mask_small = r.masks.data[i].cpu().numpy()
            mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
            raw = (mask > 0.5).astype(np.uint8) * 255
            cands.append({"conf": conf, "mask": raw})
    cands.sort(key=lambda c: c["conf"], reverse=True)
    best = None
    for rank, c in enumerate(cands, start=1):
        iou = _iou(c["mask"], gt) if gt.any() else 0.0
        if best is None or iou > best["iou"]:
            best = {
                "rank": rank,
                "conf": round(float(c["conf"]), 4),
                "iou": round(float(iou), 4),
            }
    top_brief = [{"rank": i + 1, "conf": round(c["conf"], 4)}
                 for i, c in enumerate(cands[:5])]
    return best, top_brief, infer_ms, cands


def layout_sep_ok(xy, object_layout, bin_layout) -> tuple[bool, list]:
    overlaps = []
    for oid, (ox, oy) in {**object_layout, **bin_layout}.items():
        d = float(np.hypot(xy[0] - ox, xy[1] - oy))
        # 料盒中心距可略松（盒大但边缘可用）
        need = 0.12 if "bin" in oid else MIN_SEP
        if d < need:
            overlaps.append({"with": oid, "dist": round(d, 4)})
    return len(overlaps) == 0, overlaps


def set_guest_xy(base, xy, z: float):
    actor = base.objects["rubiks_01"]
    xyz = torch.tensor([[xy[0], xy[1], z]], dtype=torch.float32)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    actor.set_pose(Pose.create_from_pq(xyz, quat))


def check_reachable(session, base) -> tuple[bool, str]:
    """上方接近位姿 screw dry_run。"""
    try:
        pos = base.objects["rubiks_01"].pose.sp.p
        import sapien
        hover = sapien.Pose(
            p=[float(pos[0]), float(pos[1]), float(pos[2]) + 0.12],
            q=[0, 0.7071068, 0, 0.7071068],
        )
        result = session.planner.move_to_pose_with_screw(hover, dry_run=True)
        if result != -1:
            return True, "screw"
        result = session.planner.move_to_pose_with_RRTConnect(hover, dry_run=True)
        if result != -1:
            return True, "rrt"
        return False, "fail"
    except Exception as e:  # noqa: BLE001
        return False, f"err:{type(e).__name__}"


def annotate(rgb, gt, closed_hits, best_raw, label: str) -> np.ndarray:
    out = rgb.copy()
    if gt.any():
        m = (gt > 0).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (0, 255, 0), 2)
    conf_s = "none" if not closed_hits else f"{closed_hits[0]['class']}@{closed_hits[0]['conf']:.2f}"
    rank_s = "na" if best_raw is None else f"r{best_raw['rank']} c={best_raw['conf']:.2f}"
    cv2.putText(out, label[:60], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, f"closed_fp={conf_s} yoloe={rank_s}", (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2, cv2.LINE_AA)
    return out


def run() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "enum.log"
    jsonl_path = OUT_DIR / "enum.jsonl"
    summary_path = OUT_DIR / "enum_summary.json"

    with log_path.open("w") as log, jsonl_path.open("w") as jf:
        _log(log, "=== OVD-01-A guest placement enumeration ===")
        _log(log, f"prompt={PROMPT!r} (frozen) closed_conf={CLOSED_CONF}")
        _log(log, f"n_xy={len(CANDIDATE_XY)} seeds={SEEDS}")

        if not YOLOE_WEIGHTS.is_file() or not CLOSED_WEIGHTS.is_file():
            _log(log, "FAIL: missing weights")
            return 2

        from ultralytics import YOLO
        ovd = YOLO(str(YOLOE_WEIGHTS))
        pe = ovd.get_text_pe([PROMPT])
        ovd.set_classes([PROMPT], pe)
        ovd.predict(np.zeros((480, 640, 3), dtype=np.uint8),
                    conf=0.01, verbose=False, device=DEVICE, max_det=30)
        closed = YOLO(str(CLOSED_WEIGHTS))
        closed.predict(np.zeros((480, 640, 3), dtype=np.uint8),
                       conf=CLOSED_CONF, verbose=False, device=DEVICE, max_det=30)

        from lingxi.scene.registry import build_scene
        from lingxi.simulation import desk_scene as ds

        # 临时写入候选摆位；枚举结束后由调用方再定稿 GUEST_LAYOUT
        records = []
        # 单 env：spawn_noise=0 可复现；按 seed 重建（seed 影响物理 RNG，摆位 xy 由我们强制）
        for seed in SEEDS:
            _log(log, f"-- build seed={seed} --")
            # 先放一个占位 guest，后续 set_pose 覆盖
            ds.GUEST_LAYOUT["rubiks_01"] = CANDIDATE_XY[0]
            _, env, session = build_scene(
                "desk", seed=seed, guest_object=True, spawn_noise=0.0)
            base = env.unwrapped
            z_rubiks = float(base._ycb_z["rubiks_01"]) + 0.008
            try:
                for xy in CANDIDATE_XY:
                    env.reset(seed=seed)
                    if hasattr(session, "world") and session.world is not None:
                        session.world.reset()
                    set_guest_xy(base, xy, z_rubiks)
                    session.settle(16)
                    actual = base.objects["rubiks_01"].pose.sp.p
                    actual_xy = (round(float(actual[0]), 4), round(float(actual[1]), 4))

                    sep_ok, overlaps = layout_sep_ok(
                        xy, ds.OBJECT_LAYOUT, ds.BIN_LAYOUT)
                    rgb, depth_m, seg = capture_rgbd_seg(env)
                    gt = rubiks_gt_mask(base, seg)
                    gt_px = int(gt.sum() // 255)
                    arm_px = arm_pixels_in_bbox(base, seg, gt)
                    reachable, planner = check_reachable(session, base)

                    clear = (
                        sep_ok and gt_px >= MIN_GT_PX
                        and arm_px <= MAX_ARM_IN_BBOX and reachable
                    )

                    closed_hits = []
                    best_raw = None
                    top_brief = []
                    infer_ms = None
                    if clear and gt_px > 0:
                        closed_hits = closed_overlap_on_gt(closed, rgb, gt)
                        best_raw, top_brief, infer_ms, _ = yoloe_raw_cube(ovd, rgb, gt)

                    closed_max_conf = (
                        None if not closed_hits else float(closed_hits[0]["conf"]))
                    yoloe_ok = (
                        best_raw is not None
                        and best_raw["rank"] <= 2
                        and best_raw["iou"] >= HIT_IOU
                    )
                    eligible = bool(clear and yoloe_ok)

                    rec = {
                        "seed": seed,
                        "xy": list(xy),
                        "actual_xy": list(actual_xy),
                        "sep_ok": sep_ok,
                        "overlaps": overlaps,
                        "gt_pixels": gt_px,
                        "arm_pixels_in_gt_bbox": arm_px,
                        "reachable": reachable,
                        "planner": planner,
                        "clear": clear,
                        "closed_fp_on_gt": closed_hits,
                        "closed_max_conf_on_gt": closed_max_conf,
                        "yoloe_best_cube": best_raw,
                        "yoloe_top5": top_brief,
                        "yoloe_rank_le2": yoloe_ok,
                        "eligible": eligible,
                        "infer_ms": None if infer_ms is None else round(infer_ms, 2),
                        "selection_uses_gt_at_runtime": False,
                        "note": "GT only for offline enum scoring",
                    }
                    records.append(rec)
                    jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    jf.flush()
                    _log(
                        log,
                        f"xy={xy} seed={seed} clear={clear} "
                        f"gt={gt_px} arm={arm_px} reach={reachable}/{planner} "
                        f"closed_fp={closed_max_conf} "
                        f"yoloe={best_raw} eligible={eligible}",
                    )
                    if eligible:
                        tag = f"s{seed}_x{xy[0]:+.2f}_y{xy[1]:+.2f}"
                        prev = annotate(
                            rgb, gt, closed_hits, best_raw,
                            f"{tag} eligible")
                        cv2.imwrite(
                            str(OUT_DIR / f"preview_{tag}.png"),
                            cv2.cvtColor(prev, cv2.COLOR_RGB2BGR),
                        )
            finally:
                env.close()

        eligible = [r for r in records if r["eligible"]]
        # 闭集误检最低：无 FP 视为 conf=-1；同 conf 取 YOLOE rank 更优、再取 gt_px
        def sort_key(r):
            c = r["closed_max_conf_on_gt"]
            c_key = -1.0 if c is None else float(c)
            rank = r["yoloe_best_cube"]["rank"]
            return (c_key, rank, -r["gt_pixels"])

        eligible.sort(key=sort_key)
        selected = eligible[0] if eligible else None

        summary = {
            "card": "OVD-01-A",
            "phase": "placement_enum",
            "prompt": PROMPT,
            "n_candidates": len(records),
            "n_clear": sum(1 for r in records if r["clear"]),
            "n_eligible": len(eligible),
            "selected": selected,
            "eligible_top": eligible[:10],
            "verdict": "PASS" if selected else "FAIL",
            "reason": (
                None if selected else
                "no clear+reachable placement with YOLOE raw cube rank<=2 "
                "and IoU>=0.30; stop per card (do not force-pick or change model)"
            ),
            "policy": {
                "runtime_uses_gt_or_actor_id": False,
                "closed_mask_hard_delete": False,
                "only_guest_xy_seed_adjustable": True,
            },
            "artifacts": {
                "log": str(log_path),
                "enum_jsonl": str(jsonl_path),
                "summary": str(summary_path),
            },
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        _log(log, f"VERDICT={summary['verdict']} n_eligible={len(eligible)}")
        if selected:
            _log(log, f"SELECTED xy={selected['xy']} seed={selected['seed']} "
                 f"closed_fp={selected['closed_max_conf_on_gt']} "
                 f"yoloe={selected['yoloe_best_cube']}")
        else:
            _log(log, "FAIL stop: no eligible placement")
        return 0 if selected else 1


if __name__ == "__main__":
    try:
        sys.exit(run())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
