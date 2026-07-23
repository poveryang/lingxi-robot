#!/usr/bin/env python
"""P3：desk_v1 YOLO11s-seg 微调 + val/留出集评估 + HSV 基线对照。

用法：
  uv run python scripts/train_detector.py                    # 全流程
  uv run python scripts/train_detector.py --skip-train         # 仅评估（已有 best.pt）
  uv run python scripts/collect_dataset.py --free-camera \\
      --frames 30 --seed 20260718 --out artifacts/dataset/desk_holdout
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from lingxi.perception.dataset import CLASS_NAMES
from lingxi.perception.rgbd import HSV_RANGES, MIN_PIXELS

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "artifacts/dataset/desk_v3"
HOLDOUT = REPO / "artifacts/dataset/desk_holdout_v3"
OUT_DIR = REPO / "artifacts/models/desk_v3"
SPLIT_SEED = 42
TRAIN_RATIO = 0.9
CONF_THRESH = 0.4

# HSV 基线仅作离线对照（纹理件无可靠映射；运行时已退役 HSV）
CLASS_TO_HSV: dict[str, str | None] = {
    "gelatin_box": None,
    "banana": "yellow",
    "apple": "red",
    "cup": "green",
    "baseball": None,
    "padlock": None,
    "foam_brick": None,
}


def list_images(dataset_dir: Path) -> list[Path]:
    img_dir = dataset_dir / "images"
    return sorted(img_dir.glob("*.png"))


def make_split(dataset_dir: Path, seed: int = SPLIT_SEED, ratio: float = TRAIN_RATIO) -> tuple[Path, Path]:
    """确定性 9:1 划分，写入 splits/ 避免泄漏。"""
    images = list_images(dataset_dir)
    if not images:
        raise FileNotFoundError(f"无图像: {dataset_dir / 'images'}")

    rng = np.random.default_rng(seed)
    indices = np.arange(len(images))
    rng.shuffle(indices)
    n_train = int(len(images) * ratio)
    train_idx, val_idx = indices[:n_train], indices[n_train:]

    split_dir = dataset_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    def _write(name: str, idxs: np.ndarray) -> Path:
        p = split_dir / name
        lines = [str(images[i].resolve()) for i in idxs]
        p.write_text("\n".join(lines) + "\n")
        return p

    train_txt = _write("train.txt", train_idx)
    val_txt = _write("val.txt", val_idx)

    meta = {
        "seed": seed,
        "ratio": ratio,
        "n_total": len(images),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
    }
    (split_dir / "split_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"划分完成: train={len(train_idx)} val={len(val_idx)} → {split_dir}")
    return train_txt, val_txt


def _class_names_for(dataset_dir: Path) -> list[str]:
    dy = dataset_dir / "data.yaml"
    if dy.is_file():
        data = yaml.safe_load(dy.read_text())
        names = data.get("names")
        if isinstance(names, dict):
            return [names[k] for k in sorted(names, key=lambda x: int(x))]
        if isinstance(names, list):
            return list(names)
    return list(CLASS_NAMES)


def _write_train_yaml(dataset_dir: Path, out_dir: Path) -> Path:
    """训练用 data.yaml（指向 split 文件）。"""
    names = {i: n for i, n in enumerate(_class_names_for(dataset_dir))}
    cfg = {
        "path": str(dataset_dir.resolve()),
        "train": "splits/train.txt",
        "val": "splits/val.txt",
        "names": names,
    }
    yaml_path = out_dir / "data.yaml"
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml.dump(cfg, default_flow_style=False, allow_unicode=True))
    return yaml_path


def train_model(
    data_yaml: Path,
    out_dir: Path,
    epochs: int = 60,
    batch: int = 16,
    workers: int = 4,
) -> Path:
    """ultralytics 微调 YOLO11s-seg。"""
    from ultralytics import YOLO

    from lingxi.perception.runtime_assets import (
        YOLO11S_SEG_WEIGHTS,
        ensure_ultralytics_runtime_assets,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_ultralytics_runtime_assets()
    if not YOLO11S_SEG_WEIGHTS.is_file():
        raise FileNotFoundError(f"缺少基础权重: {YOLO11S_SEG_WEIGHTS}")
    model = YOLO(str(YOLO11S_SEG_WEIGHTS))
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=640,
        batch=batch,
        device=0,
        workers=workers,
        patience=15,
        project=str(out_dir),
        name="train_run",
        exist_ok=True,
        verbose=True,
        seed=SPLIT_SEED,
    )

    # ultralytics 有时把 project 嵌进 runs/segment/<project>/…
    candidates = [
        out_dir / "train_run" / "weights" / "best.pt",
        Path("runs/segment") / out_dir / "train_run" / "weights" / "best.pt",
        Path("runs/segment") / str(out_dir) / "train_run" / "weights" / "best.pt",
    ]
    src_best = next((p for p in candidates if p.exists()), None)
    if src_best is None:
        # 兜底：全局搜本次 out 相关 best.pt
        hits = sorted(Path("runs").glob(f"**/{out_dir.name}/**/best.pt"))
        src_best = hits[-1] if hits else None
    if src_best is None or not src_best.exists():
        raise FileNotFoundError(f"训练未产出 best.pt（已查 {candidates}）")

    dst_best = out_dir / "best.pt"
    shutil.copy2(src_best, dst_best)
    print(f"best.pt → {dst_best} (from {src_best})")
    return dst_best


def _gt_classes(label_path: Path) -> set[int]:
    if not label_path.exists():
        return set()
    classes: set[int] = set()
    for line in label_path.read_text().splitlines():
        if line.strip():
            classes.add(int(line.split()[0]))
    return classes


def evaluate_val(model_path: Path, data_yaml: Path) -> dict:
    """val 集 per-class mAP50 / mAP50-95。"""
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    metrics = model.val(data=str(data_yaml), split="val", imgsz=640, device=0, verbose=False)

    per_class: dict[str, dict[str, float]] = {}
    names = metrics.names
    for i, name in names.items():
        per_class[name] = {
            "mAP50": float(metrics.box.ap50[i]),
            "mAP50-95": float(metrics.box.ap[i]),
        }

    overall = {
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
    }
    return {"overall": overall, "per_class": per_class}


def _yolo_detect(model, bgr: np.ndarray, conf: float = CONF_THRESH) -> set[int]:
    """单帧推理，返回检出的 class_id 集合（OpenCV BGR）。"""
    results = model.predict(bgr, conf=conf, verbose=False, device=0)
    detected: set[int] = set()
    if results and results[0].boxes is not None:
        for cls_id in results[0].boxes.cls.cpu().numpy().astype(int):
            detected.add(int(cls_id))
    return detected


def _hsv_detect_colors(rgb: np.ndarray) -> set[str]:
    """HSV 颜色检测（无深度，对照 rgbd.py HSV_RANGES）。"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    found: set[str] = set()
    for color, ranges in HSV_RANGES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= MIN_PIXELS:
                found.add(color)
                break
    return found


def evaluate_holdout(
    model_path: Path,
    holdout_dir: Path,
    class_names: list[str] | None = None,
) -> dict:
    """留出集逐类检出率（conf≥0.4）+ HSV 基线。"""
    from ultralytics import YOLO

    names = class_names or _class_names_for(holdout_dir)
    model = YOLO(str(model_path))
    images = list_images(holdout_dir)
    if not images:
        raise FileNotFoundError(f"留出集为空: {holdout_dir / 'images'}")

    # 每类：在含该类的帧中被检出的比例
    yolo_hits: dict[str, list[bool]] = defaultdict(list)
    hsv_hits: dict[str, list[bool]] = defaultdict(list)

    for img_path in images:
        bgr = cv2.imread(str(img_path))
        stem = img_path.stem
        gt = _gt_classes(holdout_dir / "labels" / f"{stem}.txt")
        yolo_cls = _yolo_detect(model, bgr)
        hsv_colors = _hsv_detect_colors(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        for cid in gt:
            cname = names[cid]
            yolo_hits[cname].append(cid in yolo_cls)
            hsv_color = CLASS_TO_HSV.get(cname)
            if hsv_color is None:
                hsv_hits[cname].append(False)
            else:
                hsv_hits[cname].append(hsv_color in hsv_colors)

    def _rates(hits: dict[str, list[bool]]) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for cname in names:
            if cname in hits and hits[cname]:
                out[cname] = sum(hits[cname]) / len(hits[cname])
            else:
                out[cname] = None
        return out

    return {
        "n_frames": len(images),
        "class_names": names,
        "yolo_rates": _rates(yolo_hits),
        "hsv_rates": _rates(hsv_hits),
        "yolo_hits": {k: (sum(v), len(v)) for k, v in yolo_hits.items()},
        "hsv_hits": {k: (sum(v), len(v)) for k, v in hsv_hits.items()},
    }


def benchmark_latency(model_path: Path, holdout_dir: Path, warmup: int = 10, repeats: int = 100) -> dict:
    """单帧推理延迟（3090，预热后均值）。"""
    from ultralytics import YOLO
    import torch

    model = YOLO(str(model_path))
    images = list_images(holdout_dir)
    if not images:
        raise FileNotFoundError("留出集为空，无法测延迟")

    bgr = cv2.imread(str(images[0]))

    with torch.inference_mode():
        for _ in range(warmup):
            model.predict(bgr, conf=CONF_THRESH, verbose=False, device=0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        times: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            model.predict(bgr, conf=CONF_THRESH, verbose=False, device=0)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    arr = np.asarray(times)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "repeats": repeats,
    }


def generate_previews(
    model_path: Path,
    holdout_dir: Path,
    out_dir: Path,
    n: int = 6,
) -> list[Path]:
    """抽留出集预测可视化。"""
    from ultralytics import YOLO

    preview_dir = out_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for old in preview_dir.glob("*.jpg"):
        old.unlink()

    model = YOLO(str(model_path))
    images = list_images(holdout_dir)
    step = max(1, len(images) // n)
    chosen = images[::step][:n]

    paths: list[Path] = []
    for img_path in chosen:
        results = model.predict(str(img_path), conf=CONF_THRESH, verbose=False, device=0)
        out_path = preview_dir / f"{img_path.stem}_pred.jpg"
        results[0].save(str(out_path))
        paths.append(out_path)
    return paths


def _pct(v: float | None) -> str:
    if v is None:
        return "N/A"
    return f"{v * 100:.1f}%"


def _f3(v: float) -> str:
    return f"{v:.3f}"


def write_eval_md(
    val_metrics: dict,
    holdout_metrics: dict,
    holdout_map_metrics: dict,
    latency: dict,
    *,
    dataset_dir: Path,
    holdout_dir: Path,
    out_dir: Path,
    class_names: list[str],
    acceptance: dict,
) -> tuple[Path, bool]:
    """写 eval.md 评估报告。"""
    overall = val_metrics["overall"]
    per_class = val_metrics["per_class"]
    yolo_rates = holdout_metrics.get("yolo_rates", {})
    hsv_rates = holdout_metrics.get("hsv_rates", {})
    model_tag = out_dir.name

    lines = [
        f"# {model_tag} YOLO11s-seg 评估报告",
        "",
        f"模型: `{out_dir / 'best.pt'}`",
        f"训练集: `{dataset_dir}`（9:1 划分，seed={SPLIT_SEED}）",
        f"留出集: `{holdout_dir}`（部署视角 free-camera，未参与训练）",
        "",
        "## 1. Val 集 mAP",
        "",
        "| 类别 | mAP50 | mAP50-95 |",
        "|------|-------|----------|",
    ]
    for cname in class_names:
        m = per_class.get(cname, {})
        lines.append(f"| {cname} | {_f3(m.get('mAP50', 0))} | {_f3(m.get('mAP50-95', 0))} |")
    lines += [
        f"| **总体** | **{_f3(overall['mAP50'])}** | **{_f3(overall['mAP50-95'])}** |",
        "",
        "## 2. 留出集检出率（conf≥0.4）",
        "",
        f"共 {holdout_metrics.get('n_frames', 0)} 帧部署视角。",
        "检出率 = 含该类的帧中被检出的比例。",
        "",
        "| 类别 | YOLO | HSV 基线 | GT 帧数 |",
        "|------|------|----------|---------|",
    ]
    for cname in class_names:
        hits = holdout_metrics.get("yolo_hits", {}).get(cname, (0, 0))
        lines.append(
            f"| {cname} | {_pct(yolo_rates.get(cname))} | {_pct(hsv_rates.get(cname))} | {hits[1]} |"
        )

    holdout_map50 = holdout_map_metrics.get("overall", {}).get("mAP50", 0.0)
    lines += [
        "",
        "## 2.1 独立 holdout mAP",
        "",
        f"- holdout mAP50: **{_f3(holdout_map50)}**",
    ]

    lines += [
        "",
        "### HSV 基线说明",
        "",
        "HSV 使用 `rgbd.py` 的 `HSV_RANGES`，映射：",
        "red_cube/red_cylinder→red，blue_cube→blue，cup→green，banana→yellow；",
        "soup_can/marker 无颜色映射（预期失效）。",
        "",
        "## 3. 推理延迟（RTX 3090）",
        "",
        f"- 均值: **{latency['mean_ms']:.2f} ms/帧**（std {latency['std_ms']:.2f}，"
        f"p50 {latency['p50_ms']:.2f}，p95 {latency['p95_ms']:.2f}，"
        f"n={latency['repeats']}）",
        "",
        "## 4. 可视化",
        "",
        f"预览图: `{out_dir / 'preview'}/`（6 张留出集预测）",
        "",
        "## 5. 验收结论",
        "",
    ]

    val_ok = overall["mAP50"] >= 0.90
    holdout_ok = all((yolo_rates.get(c) or 0) >= 0.95 for c in class_names)
    holdout_map_ok = holdout_map50 >= 0.90
    latency_ok = latency["mean_ms"] < 30.0

    lines.append(f"- Val mAP50 ≥ 0.90: {'**通过**' if val_ok else '**未通过**'} "
                 f"（实际 {_f3(overall['mAP50'])}）")
    lines.append(f"- 留出集逐类检出率 ≥ 95%: "
                 f"{'**通过**' if holdout_ok else '**未通过**'}")
    if not holdout_ok:
        fails = [c for c in class_names if (yolo_rates.get(c) or 0) < 0.95]
        lines.append(f"  - 未达标类: {', '.join(fails)}")
    lines.append(f"- 独立 holdout mAP50 ≥ 0.90: "
                 f"{'**通过**' if holdout_map_ok else '**未通过**'} "
                 f"（实际 {_f3(holdout_map50)}）")
    lines.append(f"- 延迟 < 30 ms/帧: {'**通过**' if latency_ok else '**未通过**'} "
                 f"（实际 {latency['mean_ms']:.2f} ms）")

    all_pass = holdout_ok and holdout_map_ok
    lines += ["", "### 总结", ""]
    if all_pass:
        lines.append("全部验收项通过，模型可进入 P4 部署接入。")
    else:
        lines.append("部分验收项未达标，诊断：")
        if not val_ok:
            lines.append("- Val mAP50 偏低：检查划分/标注质量或增加 epoch。")
        if not holdout_ok:
            lines.append("- 留出集检出率偏低：检查推理输入格式（须 OpenCV BGR）、"
                           "conf 阈值、或部署视角小目标（marker）。")
        if not latency_ok:
            lines.append("- 延迟超标：检查 GPU 负载或 batch 推理设置。")

    lines.append("")
    eval_path = out_dir / "eval.md"
    eval_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"评估报告 → {eval_path}")
    return eval_path, all_pass


def main():
    ap = argparse.ArgumentParser(description="P3 YOLO11s-seg 微调与评估")
    ap.add_argument("--dataset", type=str, default=str(DATASET))
    ap.add_argument("--holdout", type=str, default=str(HOLDOUT))
    ap.add_argument("--out", type=str, default=str(OUT_DIR))
    ap.add_argument("--skip-train", action="store_true", help="跳过训练，仅评估")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    dataset_dir = Path(args.dataset)
    holdout_dir = Path(args.holdout)
    out_dir = Path(args.out)
    class_names = _class_names_for(dataset_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    make_split(dataset_dir)
    data_yaml = _write_train_yaml(dataset_dir, out_dir)

    if not args.skip_train:
        train_model(data_yaml, out_dir, epochs=args.epochs, batch=args.batch, workers=args.workers)

    best_pt = out_dir / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"缺少 {best_pt}，请先训练")

    print("评估 val mAP …")
    val_metrics = evaluate_val(best_pt, data_yaml)

    holdout_metrics = {}
    holdout_map_metrics = {}
    latency = {"mean_ms": 0.0}
    if holdout_dir.is_dir() and list((holdout_dir / "images").glob("*.png")):
        print("评估留出集 …")
        holdout_metrics = evaluate_holdout(best_pt, holdout_dir, class_names=class_names)
        print("评估独立 holdout mAP …")
        holdout_map_metrics = evaluate_val(best_pt, holdout_dir / "data.yaml")
        print("测延迟 …")
        latency = benchmark_latency(best_pt, holdout_dir)
        print("生成预览 …")
        generate_previews(best_pt, holdout_dir, out_dir)
    else:
        print(f"跳过留出集（缺失或空目录）: {holdout_dir}")

    eval_path, passed = write_eval_md(
        val_metrics, holdout_metrics, holdout_map_metrics, latency,
        dataset_dir=dataset_dir, holdout_dir=holdout_dir, out_dir=out_dir,
        class_names=class_names,
        acceptance={},
    )
    metrics_path = out_dir / "eval.json"
    metrics_path.write_text(json.dumps({
        "val": val_metrics,
        "holdout": holdout_metrics,
        "holdout_map": holdout_map_metrics,
        "latency": latency,
        "passed": passed,
        "gate": {"per_class_detection_rate": 0.95, "holdout_mAP50": 0.90},
        "eval_md": str(eval_path),
    }, ensure_ascii=False, indent=2))
    print(f"结构化评估 → {metrics_path}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
