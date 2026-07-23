#!/usr/bin/env python
"""OVD-00-R：桌面魔方 YOLOE 定向可行性 spike（重开；隔离 harness，不改生产代码）。

复用本地 yoloe-11s-seg.pt + desk_v4 闭集权重；在最终 front_camera 域采集 ≥3 seed /
30 帧。选框只靠文本提示 + 闭集区域扣除 + conf 排序；仿真真值掩码仅用于事后 IoU
评估（含最佳魔方候选 rank），绝不参与候选排序。

验收（替代 OVD-00 stop-A 的 top-1 门）：未被闭集扣除的候选中，与 GT 魔方 IoU 最佳者
在 conf 序 top-3 且 IoU≥0.30 的帧数 ≥27/30 → PASS。黄盒 top-1 本身不构成失败。

  CUDA_VISIBLE_DEVICES=1 uv run python scripts/spike_ovd.py

产物：artifacts/logs/ovd-00-r/{summary.json,frames.jsonl,preview_*.png,
contact_gt_seeds.png,ovd-00-r.log}
"""

from __future__ import annotations

import json
import os
import socket
import statistics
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
OUT_DIR = ROOT / "artifacts/logs/ovd-00-r"
sys.path.insert(0, str(ROOT / "src"))
from lingxi.perception.runtime_assets import (  # noqa: E402
    YOLOE_WEIGHTS,
    ensure_ultralytics_runtime_assets,
)

CLOSED_WEIGHTS = ROOT / "artifacts/models/desk_v4/best.pt"
ensure_ultralytics_runtime_assets()

# 冻结候选（本 spike 一次跑完即写进文档；失败不静默重跑）
PROMPT = "colored cube"
SEEDS = (11, 22, 33)
FRAMES_PER_SEED = 10
CONF_THRESH = 0.25
HIT_IOU = 0.30          # 最佳魔方候选 vs GT 掩码 IoU ≥ 此值计命中（仅评估）
CLOSED_OVERLAP_MAX = 0.50  # YOLOE 候选与闭集并集 IoU 超此值 → 视为已被闭集认领，剔除
MIN_REMAIN_PX = 40
CLOSED_CONF = 0.25
DEVICE = 0
HARD_STOP_TOPK = 3
HARD_STOP_HITS = 27
HARD_STOP_P95_MS = 50.0


def _log(fp, msg: str):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fp:
        fp.write(line + "\n")
        fp.flush()


def _percentile(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    ys = sorted(xs)
    if len(ys) == 1:
        return float(ys[0])
    k = (len(ys) - 1) * (p / 100.0)
    f = int(np.floor(k))
    c = int(np.ceil(k))
    if f == c:
        return float(ys[f])
    return float(ys[f] + (ys[c] - ys[f]) * (k - f))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.astype(bool)
    bb = b.astype(bool)
    inter = np.logical_and(aa, bb).sum()
    union = np.logical_or(aa, bb).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def best_cube_match(kept_ranked: list[dict], gt_mask: np.ndarray
                    ) -> dict | None:
    """事后评估：在已按 conf 排序的存活候选中，找与 GT 魔方 IoU 最大者。

    kept_ranked[0] 为 conf top-1；返回的 rank 为 1-based。GT 不改变排序。
    """
    if not kept_ranked or gt_mask is None or not np.any(gt_mask):
        return None
    best = None
    for rank, c in enumerate(kept_ranked, start=1):
        mask = c.get("mask")
        if mask is None:
            continue
        iou = _iou(mask, gt_mask)
        if best is None or iou > best["iou"]:
            best = {
                "rank": rank,
                "conf": float(c["conf"]),
                "iou": float(iou),
                "bbox": c.get("bbox"),
                "remain_px": c.get("remain_px"),
            }
    return best


def topk_hit(best: dict | None, k: int, iou_thresh: float = HIT_IOU) -> bool:
    """最佳魔方候选 IoU 达标且 conf 序 rank ≤ k。"""
    return bool(best is not None and best["iou"] >= iou_thresh and best["rank"] <= k)


def evidence_offline(log) -> dict:
    """断网可启动依据：本地权重 + 本地 CLIP；加载期阻断出站 socket。"""
    clip_path = None
    try:
        import clip as _clip
        clip_path = str(Path(_clip.__file__).resolve())
    except Exception as e:  # noqa: BLE001
        clip_path = f"IMPORT_FAIL:{e!r}"

    real_socket = socket.socket

    class _BlockedSocket(real_socket):  # type: ignore[misc,valid-type]
        def connect(self, *a, **k):  # noqa: ANN001
            raise OSError("OVD-00-R offline probe: outbound blocked")

        def connect_ex(self, *a, **k):  # noqa: ANN001
            raise OSError("OVD-00-R offline probe: outbound blocked")

    t0 = time.perf_counter()
    socket.socket = _BlockedSocket  # type: ignore[misc]
    err = None
    try:
        from ultralytics import YOLO
        m = YOLO(str(YOLOE_WEIGHTS))
        pe = m.get_text_pe([PROMPT])
        m.set_classes([PROMPT], pe)
        ok = True
    except Exception as e:  # noqa: BLE001
        ok = False
        err = repr(e)
        m = None
        pe = None
    finally:
        socket.socket = real_socket  # type: ignore[misc]
    ms = (time.perf_counter() - t0) * 1000
    info = {
        "weights_path": str(YOLOE_WEIGHTS),
        "weights_exists": YOLOE_WEIGHTS.is_file(),
        "weights_bytes": YOLOE_WEIGHTS.stat().st_size if YOLOE_WEIGHTS.is_file() else 0,
        "clip_package": clip_path,
        "outbound_blocked_during_load": True,
        "load_ok_offline": ok,
        "load_error": err,
        "offline_load_ms": round(ms, 1),
    }
    _log(log, f"offline_probe ok={ok} ms={ms:.1f} err={err}")
    return info, m, pe


def warmup(model, pe, log) -> dict:
    """一次启动预热：文本 PE 已在 offline 探针完成；这里做一次空图预测。"""
    if pe is not None:
        model.set_classes([PROMPT], pe)
    else:
        model.set_classes([PROMPT])
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    dummy[200:280, 280:360] = (40, 180, 220)
    bgr = cv2.cvtColor(dummy, cv2.COLOR_RGB2BGR)
    t0 = time.perf_counter()
    model.predict(bgr, conf=0.01, verbose=False, device=DEVICE, max_det=30)
    ms = (time.perf_counter() - t0) * 1000
    _log(log, f"warmup_predict_ms={ms:.1f}")
    return {"warmup_predict_ms": round(ms, 1), "prompt": PROMPT}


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
    E = sensor.camera.get_extrinsic_matrix()
    E = np.asarray(E[0].cpu() if hasattr(E, "cpu") else E[0], dtype=np.float64)
    K = sensor.camera.get_intrinsic_matrix()
    K = np.asarray(K[0].cpu() if hasattr(K, "cpu") else K[0], dtype=np.float64)
    return rgb, depth_m, seg, E, K


def rubiks_gt_mask(base, seg: np.ndarray) -> np.ndarray:
    """评估专用：由 segmentation_id_map 取 rubiks_01 掩码。选框路径不得调用此结果。"""
    out = np.zeros(seg.shape[:2], dtype=np.uint8)
    for seg_id, obj in base.segmentation_id_map.items():
        if getattr(obj, "name", None) == "rubiks_01":
            out[seg == int(seg_id)] = 255
    return out


def closed_union_mask(closed_model, rgb: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """闭集 YOLO → 并集掩码（已认领区域）。"""
    h, w = rgb.shape[:2]
    union = np.zeros((h, w), dtype=np.uint8)
    meta: list[dict] = []
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    results = closed_model.predict(
        bgr, conf=CLOSED_CONF, verbose=False, device=DEVICE, max_det=30)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return union, meta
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
        union = np.maximum(union, mask_u8)
        ys, xs = np.nonzero(mask_u8)
        bbox = None
        if len(xs):
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        meta.append({"class": cname, "conf": round(conf, 4), "bbox": bbox,
                     "pixels": int(mask_u8.sum() // 255)})
    return union, meta


def yoloe_candidates(ovd_model, rgb: np.ndarray, closed_union: np.ndarray
                     ) -> tuple[list[dict], float]:
    """YOLOE 推理 → 扣除闭集区域后的候选列表（按 conf 降序）。返回 (cands, infer_ms)。"""
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    t0 = time.perf_counter()
    results = ovd_model.predict(
        bgr, conf=0.01, verbose=False, device=DEVICE, max_det=30)
    infer_ms = (time.perf_counter() - t0) * 1000
    cands: list[dict] = []
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return cands, infer_ms
    r = results[0]
    closed_bool = closed_union > 0
    for i in range(len(r.boxes)):
        conf = float(r.boxes.conf[i].cpu().numpy())
        if r.masks is None:
            continue
        mask_small = r.masks.data[i].cpu().numpy()
        mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
        raw = (mask > 0.5).astype(np.uint8) * 255
        overlap = _iou(raw, closed_union)
        remain = raw.copy()
        remain[closed_bool] = 0
        remain_px = int(remain.sum() // 255)
        rejected = overlap >= CLOSED_OVERLAP_MAX or remain_px < MIN_REMAIN_PX
        ys, xs = np.nonzero(remain if not rejected else raw)
        bbox = None
        if len(xs):
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        cands.append({
            "conf": conf,
            "overlap_closed": round(overlap, 4),
            "remain_px": remain_px,
            "rejected_closed": rejected,
            "bbox": bbox,
            "mask": None if rejected else remain,
            "raw_mask": raw,
        })
    cands.sort(key=lambda c: c["conf"], reverse=True)
    return cands, infer_ms


def select_top1(cands: list[dict]) -> tuple[str, dict | None, list[dict], list[dict]]:
    """确定性选框：闭集扣除后 conf≥阈值 的最高分；不看仿真实例 ID。

    返回 (status, top1, brief, kept_ranked)。kept_ranked 已按 conf 降序，供事后 IoU。
    """
    kept = [c for c in cands if not c["rejected_closed"] and c["conf"] >= CONF_THRESH]
    brief = [{
        "conf": round(c["conf"], 4),
        "overlap_closed": c["overlap_closed"],
        "remain_px": c["remain_px"],
        "rejected_closed": c["rejected_closed"],
        "bbox": c["bbox"],
        "above_thresh": c["conf"] >= CONF_THRESH and not c["rejected_closed"],
    } for c in cands]
    if not kept:
        return "NOT_FOUND", None, brief, []
    return "CANDIDATE", kept[0], brief, kept


def annotate_eval(rgb, closed_union, top_mask, gt_mask, status: str,
                  best: dict | None = None) -> np.ndarray:
    """诊断可视化：闭集区 / GT 魔方 / top-1 候选；另画 GT 轮廓与框。"""
    vis = rgb.copy()
    overlay = vis.copy()
    overlay[closed_union > 0] = (40, 40, 200)
    if gt_mask is not None and gt_mask.any():
        overlay[gt_mask > 0] = (40, 200, 40)
    if top_mask is not None and top_mask.any():
        overlay[top_mask > 0] = (220, 180, 40)
    out = cv2.addWeighted(overlay, 0.45, vis, 0.55, 0)
    if gt_mask is not None and gt_mask.any():
        m = (gt_mask > 0).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (0, 255, 0), 2)
        ys, xs = np.nonzero(m)
        cv2.rectangle(out, (int(xs.min()), int(ys.min())),
                      (int(xs.max()), int(ys.max())), (0, 255, 0), 2)
    label = status
    if best is not None:
        label = (f"{status} best@r{best['rank']} "
                 f"conf={best['conf']:.2f} iou={best['iou']:.2f}")
    cv2.putText(out, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 2, cv2.LINE_AA)
    return out


def annotate_gt_only(rgb, gt_mask, seed: int) -> np.ndarray:
    """三 seed 联系图用：仅 RGB + GT 魔方轮廓/框，证明可辨认、无臂遮挡。"""
    out = rgb.copy()
    if gt_mask is not None and gt_mask.any():
        m = (gt_mask > 0).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (0, 255, 0), 2)
        ys, xs = np.nonzero(m)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(out, f"seed={seed} GT rubiks", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(out, f"px={int(m.sum() // 255)}", (12, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        cv2.putText(out, f"seed={seed} GT EMPTY", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    return out


def run() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "ovd-00-r.log"
    frames_path = OUT_DIR / "frames.jsonl"
    summary_path = OUT_DIR / "summary.json"

    with log_path.open("w") as log, frames_path.open("w") as frames_fp:
        _log(log, "=== OVD-00-R spike start ===")
        _log(log, f"prompt={PROMPT!r} conf_thresh={CONF_THRESH} hit_iou={HIT_IOU}")
        _log(log, f"gate=best_cube_in_top{HARD_STOP_TOPK} >= {HARD_STOP_HITS}/30")
        _log(log, f"seeds={SEEDS} frames_per_seed={FRAMES_PER_SEED}")
        _log(log, f"yoloe={YOLOE_WEIGHTS} closed={CLOSED_WEIGHTS}")

        if not YOLOE_WEIGHTS.is_file():
            _log(log, f"FAIL: missing local YOLOE weights: {YOLOE_WEIGHTS}")
            return 2
        if not CLOSED_WEIGHTS.is_file():
            _log(log, "FAIL: missing desk_v4/best.pt")
            return 2

        offline_info, ovd_model, pe = evidence_offline(log)
        if not offline_info["load_ok_offline"] or ovd_model is None:
            summary = {
                "verdict": "FAIL",
                "reason": "offline_load_failed",
                "offline": offline_info,
            }
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
            _log(log, "FAIL stop: cannot load YOLOE offline")
            return 1

        warm = warmup(ovd_model, pe, log)

        from ultralytics import YOLO
        closed_model = YOLO(str(CLOSED_WEIGHTS))
        _ = closed_model.predict(
            np.zeros((480, 640, 3), dtype=np.uint8),
            conf=CLOSED_CONF, verbose=False, device=DEVICE, max_det=30)

        from lingxi.scene.registry import build_scene
        from lingxi.simulation.desk_scene import GUEST_LAYOUT

        records: list[dict] = []
        hot_ms: list[float] = []
        best_ious: list[float] = []
        n_top1 = n_top2 = n_top3 = 0
        n_miss = 0
        n_not_found = 0
        n_top1_legacy_wrong = 0  # 诊断：conf top-1 非魔方（不构成失败）
        used_sim_id_for_selection = False
        contact_panels: dict[int, np.ndarray] = {}

        try:
            for seed in SEEDS:
                _log(log, f"-- seed={seed} --")
                # desk_v4 最终 front_camera 域；guest 开。
                # 注意：random_layout=True + guest 会因 OBJECT_LAYOUT 缺 rubiks_01 KeyError
                # → 用 spawn_noise + 帧级 yaw 微扰（本卡仅改 GUEST_LAYOUT 摆位）。
                spec, env, session = build_scene(
                    "desk", seed=seed, guest_object=True, spawn_noise=0.03)
                base = env.unwrapped
                assert base.guest_object is True

                for fi in range(FRAMES_PER_SEED):
                    frame_seed = int(seed) * 100 + int(fi)
                    env.reset(seed=frame_seed)
                    if hasattr(session, "world") and session.world is not None:
                        session.world.reset()
                    rng = np.random.default_rng(frame_seed)
                    layout = base._active_layout()
                    for oid, actor in base.objects.items():
                        if oid not in layout:
                            continue
                        if "bin" in oid:
                            continue
                        z, q = base._sample_object_pose(oid, rng)
                        xy = np.asarray(layout[oid], dtype=np.float64)
                        xy = xy + rng.uniform(-0.025, 0.025, size=2)
                        xyz = torch.tensor([[xy[0], xy[1], z]], dtype=torch.float32)
                        quat = torch.tensor([q], dtype=torch.float32)
                        actor.set_pose(Pose.create_from_pq(xyz, quat))
                    session.settle(12)
                    rgb, depth_m, seg, E, K = capture_rgbd_seg(env, "front_camera")
                    closed_u, closed_meta = closed_union_mask(closed_model, rgb)
                    cands, infer_ms = yoloe_candidates(ovd_model, rgb, closed_u)
                    hot_ms.append(infer_ms)
                    status, top, brief, kept = select_top1(cands)

                    # —— 以下仅评估：真值掩码；绝不回写选框 ——
                    gt = rubiks_gt_mask(base, seg)
                    gt_px = int(gt.sum() // 255)
                    # 门控：存活候选 remain 掩码 vs GT（与 OVD-01 可用掩码一致）
                    best = best_cube_match(kept, gt)
                    if best is not None:
                        best_ious.append(best["iou"])
                    # 诊断：全量候选 raw 掩码最佳匹配（含被闭集剔除者；不进门控）
                    best_raw = None
                    for rank_all, c in enumerate(cands, start=1):
                        raw = c.get("raw_mask")
                        if raw is None or gt_px == 0:
                            continue
                        iou_raw = _iou(raw, gt)
                        if best_raw is None or iou_raw > best_raw["iou"]:
                            best_raw = {
                                "rank_all": rank_all,
                                "conf": float(c["conf"]),
                                "iou": float(iou_raw),
                                "rejected_closed": bool(c["rejected_closed"]),
                                "remain_px": c["remain_px"],
                                "overlap_closed": c["overlap_closed"],
                                "above_thresh": (
                                    c["conf"] >= CONF_THRESH
                                    and not c["rejected_closed"]
                                ),
                            }

                    hit1 = topk_hit(best, 1)
                    hit2 = topk_hit(best, 2)
                    hit3 = topk_hit(best, 3)
                    if hit1:
                        n_top1 += 1
                    if hit2:
                        n_top2 += 1
                    if hit3:
                        n_top3 += 1
                    else:
                        n_miss += 1

                    if status == "NOT_FOUND":
                        n_not_found += 1
                        decision = "NOT_FOUND"
                    elif hit3:
                        decision = "HIT_TOP3"
                    else:
                        decision = "MISS_TOP3"

                    # 诊断：conf top-1 是否碰巧是魔方（黄盒 top1 不算失败）
                    top_conf = None
                    top_bbox = None
                    top_mask = None
                    top1_is_cube = False
                    if status == "CANDIDATE" and top is not None:
                        top_mask = top["mask"]
                        top_conf = float(top["conf"])
                        top_bbox = top["bbox"]
                        top1_iou = _iou(top_mask, gt) if gt_px > 0 else 0.0
                        top1_is_cube = top1_iou >= HIT_IOU
                        if not top1_is_cube:
                            n_top1_legacy_wrong += 1

                    rec = {
                        "seed": seed,
                        "frame": fi,
                        "frame_seed": frame_seed,
                        "decision": decision,
                        "top_conf": None if top_conf is None else round(top_conf, 4),
                        "top_bbox": top_bbox,
                        "top1_is_cube": top1_is_cube,
                        "best_cube": None if best is None else {
                            "rank": best["rank"],
                            "conf": round(best["conf"], 4),
                            "iou": round(best["iou"], 4),
                            "bbox": best["bbox"],
                            "remain_px": best["remain_px"],
                        },
                        "best_raw_cube_diag": None if best_raw is None else {
                            "rank_all": best_raw["rank_all"],
                            "conf": round(best_raw["conf"], 4),
                            "iou": round(best_raw["iou"], 4),
                            "rejected_closed": best_raw["rejected_closed"],
                            "remain_px": best_raw["remain_px"],
                            "overlap_closed": best_raw["overlap_closed"],
                            "above_thresh": best_raw["above_thresh"],
                        },
                        "hit_top1": hit1,
                        "hit_top2": hit2,
                        "hit_top3": hit3,
                        "gt_pixels": gt_px,
                        "infer_ms": round(infer_ms, 3),
                        "closed_dets": closed_meta,
                        "candidates": brief,
                        "selection_uses_sim_id": False,
                        "camera": "front_camera",
                        "rgb_shape": list(rgb.shape),
                    }
                    records.append(rec)
                    frames_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    frames_fp.flush()
                    _log(
                        log,
                        f"seed={seed} f={fi} {decision} "
                        f"best_rank={None if best is None else best['rank']} "
                        f"best_conf={None if best is None else round(best['conf'], 3)} "
                        f"best_iou={None if best is None else round(best['iou'], 3)} "
                        f"raw_rank={None if best_raw is None else best_raw['rank_all']} "
                        f"raw_iou={None if best_raw is None else round(best_raw['iou'], 3)} "
                        f"raw_rej={None if best_raw is None else best_raw['rejected_closed']} "
                        f"top1_conf={top_conf} top1_cube={top1_is_cube} "
                        f"ms={infer_ms:.2f} closed={len(closed_meta)} "
                        f"kept={len(kept)}",
                    )

                    if fi == 0:
                        prev = annotate_eval(
                            rgb, closed_u, top_mask, gt, decision, best=best)
                        cv2.imwrite(
                            str(OUT_DIR / f"preview_seed{seed}.png"),
                            cv2.cvtColor(prev, cv2.COLOR_RGB2BGR),
                        )
                        contact_panels[seed] = annotate_gt_only(rgb, gt, seed)

                env.close()

        except Exception:
            _log(log, "EXCEPTION:\n" + traceback.format_exc())
            raise

        # 三 seed 联系图（GT 轮廓/框）
        contact_path = OUT_DIR / "contact_gt_seeds.png"
        if len(contact_panels) == len(SEEDS):
            sheet = np.concatenate([contact_panels[s] for s in SEEDS], axis=1)
            cv2.imwrite(str(contact_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
            _log(log, f"contact_sheet → {contact_path}")

        p95 = _percentile(hot_ms, 95)
        iou_mean = float(statistics.mean(best_ious)) if best_ious else None
        iou_p10 = _percentile(best_ious, 10)
        total = len(records)
        reason = None
        verdict = "PASS"
        if used_sim_id_for_selection:
            verdict, reason = "FAIL", "selection_depends_on_sim_instance_id"
        elif n_top3 < HARD_STOP_HITS:
            verdict, reason = (
                "FAIL",
                f"best_cube_in_top{HARD_STOP_TOPK} {n_top3}/{total} "
                f"< {HARD_STOP_HITS}/30 (IoU>={HIT_IOU})",
            )
        elif p95 is not None and p95 > HARD_STOP_P95_MS:
            verdict, reason = "FAIL", f"hot_p95_ms {p95:.2f} > {HARD_STOP_P95_MS}"

        # 可见性留档：三 seed 首帧 GT 像素
        gt_px_seed0 = {
            str(r["seed"]): r["gt_pixels"]
            for r in records if r["frame"] == 0
        }
        raw_ious = [
            r["best_raw_cube_diag"]["iou"]
            for r in records
            if r.get("best_raw_cube_diag") is not None
        ]
        raw_rank_le3 = sum(
            1 for r in records
            if r.get("best_raw_cube_diag")
            and r["best_raw_cube_diag"]["iou"] >= HIT_IOU
            and r["best_raw_cube_diag"]["rank_all"] <= HARD_STOP_TOPK
        )
        raw_rejected_good = sum(
            1 for r in records
            if r.get("best_raw_cube_diag")
            and r["best_raw_cube_diag"]["iou"] >= HIT_IOU
            and r["best_raw_cube_diag"]["rejected_closed"]
        )

        summary = {
            "card": "OVD-00-R",
            "verdict": verdict,
            "reason": reason,
            "prompt": PROMPT,
            "conf_thresh": CONF_THRESH,
            "hit_iou_thresh": HIT_IOU,
            "hard_stop_topk": HARD_STOP_TOPK,
            "closed_overlap_max": CLOSED_OVERLAP_MAX,
            "seeds": list(SEEDS),
            "frames_per_seed": FRAMES_PER_SEED,
            "total_frames": total,
            "top1_hits": n_top1,
            "top2_hits": n_top2,
            "top3_hits": n_top3,
            "top3_misses": n_miss,
            "not_found_frames": n_not_found,
            "top1_hit_rate": None if total == 0 else round(n_top1 / total, 4),
            "top2_hit_rate": None if total == 0 else round(n_top2 / total, 4),
            "top3_hit_rate": None if total == 0 else round(n_top3 / total, 4),
            "legacy_top1_non_cube_frames": n_top1_legacy_wrong,
            "legacy_note": (
                "conf top-1 非魔方（如黄盒）仅诊断；验收看 best_cube 是否在 top-3"
            ),
            "hot_infer_ms": {
                "n": len(hot_ms),
                "mean": None if not hot_ms else round(float(statistics.mean(hot_ms)), 3),
                "p50": _percentile(hot_ms, 50),
                "p95": p95,
                "max": None if not hot_ms else round(max(hot_ms), 3),
            },
            "best_cube_iou_vs_gt_eval_only": {
                "n": len(best_ious),
                "mean": None if iou_mean is None else round(iou_mean, 4),
                "p10": None if iou_p10 is None else round(iou_p10, 4),
                "note": "门控用存活候选 remain 掩码 IoU；不进入 ENROLL 训练标签；不参与候选排序",
            },
            "best_raw_cube_diag_only": {
                "n": len(raw_ious),
                "mean_iou": (
                    None if not raw_ious
                    else round(float(statistics.mean(raw_ious)), 4)),
                "raw_iou_ge_thresh_and_rank_all_le3": raw_rank_le3,
                "raw_iou_ge_thresh_but_closed_rejected": raw_rejected_good,
                "note": (
                    "诊断用：全量 YOLOE raw 掩码 vs GT；含被闭集剔除者；"
                    "不进验收门。用于区分「YOLOE 看不见」vs「闭集误扣/排名靠后」"
                ),
            },
            "gt_pixels_seed_frame0": gt_px_seed0,
            "guest_layout": {"rubiks_01": list(GUEST_LAYOUT["rubiks_01"])},
            "warmup": warm,
            "offline": offline_info,
            "closed_weights": str(CLOSED_WEIGHTS),
            "yoloe_weights": str(YOLOE_WEIGHTS),
            "domain": {
                "scene": "desk",
                "desk_model": "desk_v4",
                "camera": "front_camera",
                "guest_object": True,
                "random_layout": False,
                "spawn_noise": 0.03,
                "frame_yaw_jitter": True,
                "note": (
                    "OVD-00-R 仅调整 GUEST_LAYOUT[rubiks_01]→镜头近景左侧；"
                    "未改 front_camera/主布局/材质/依赖；"
                    "random_layout+guest 仍会 KeyError，改用 spawn_noise+帧级微扰"
                ),
            },
            "selection_policy": (
                "YOLOE text prompt → subtract closed-set mask union → "
                "rank by conf; GT rubiks mask never used for ranking; "
                "post-hoc best-IoU candidate rank/conf/IoU for gate"
            ),
            "acceptance_gate": (
                f"best_cube_match rank≤{HARD_STOP_TOPK} and IoU≥{HIT_IOU} "
                f"on ≥{HARD_STOP_HITS}/30 frames; hot p95≤{HARD_STOP_P95_MS}ms; "
                "offline load OK; selection independent of sim instance id"
            ),
            "artifacts": {
                "log": str(log_path),
                "frames": str(frames_path),
                "summary": str(summary_path),
                "previews": [str(OUT_DIR / f"preview_seed{s}.png") for s in SEEDS],
                "contact_gt_seeds": str(contact_path),
            },
        }
        for k in ("p50", "p95"):
            v = summary["hot_infer_ms"][k]
            if v is not None:
                summary["hot_infer_ms"][k] = round(float(v), 3)

        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        _log(log, f"VERDICT={verdict} reason={reason}")
        _log(
            log,
            f"top1/2/3={n_top1}/{n_top2}/{n_top3} of {total} "
            f"miss={n_miss} not_found={n_not_found} "
            f"legacy_top1_non_cube={n_top1_legacy_wrong}",
        )
        _log(log, f"hot_p95_ms={p95} best_iou_mean={iou_mean} best_iou_p10={iou_p10}")
        _log(log, f"summary → {summary_path}")
        return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    try:
        sys.exit(run())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
