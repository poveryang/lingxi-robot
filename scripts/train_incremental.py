#!/usr/bin/env python
"""TRAIN-LITE：从 desk_v4/best.pt 增量微调 + holdout 质量门。

用法（正式训练由后续卡触发，本卡只提供脚本与纯测）：
  uv run python scripts/train_incremental.py \\
    --work-dir artifacts/incremental/rubiks_job \\
    --epochs 30 --device 0

禁止：退回 yolo11s-seg.pt；失败自动换 seed/epoch 重跑。
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from lingxi.perception.incremental_training import (  # noqa: E402
    DEFAULT_BASE_WEIGHTS,
    DEFAULT_BASELINE_EVAL,
    FINAL_CLASS_ORDER,
    TrainingStatusStore,
    assert_base_weights_allowed,
    atomic_write_json,
    evaluate_quality_gates,
    load_baseline_old_map50,
    pending_weights_activatable,
    prepare_incremental_dataset,
)

DEFAULT_OLD_TRAIN = REPO / "artifacts/dataset/desk_v4_train"
DEFAULT_OLD_HOLDOUT = REPO / "artifacts/dataset/desk_v4_holdout"
DEFAULT_ENROLL = REPO / "artifacts/dataset/enroll_rubiks"
DEFAULT_OUT = REPO / "artifacts/models/desk_v4_rubiks"
CONF_THRESH = 0.4
DEPLOYMENT_DISPLAY_CONF = 0.90


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="desk_v4 → +rubiks 增量训练")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument(
        "--weights",
        type=str,
        default=str(REPO / DEFAULT_BASE_WEIGHTS),
        help="必须是 desk_v4/best.pt",
    )
    ap.add_argument("--old-train", type=str, default=str(DEFAULT_OLD_TRAIN))
    ap.add_argument("--old-holdout", type=str, default=str(DEFAULT_OLD_HOLDOUT))
    ap.add_argument("--enroll", type=str, default=str(DEFAULT_ENROLL))
    ap.add_argument("--baseline-eval", type=str, default=str(REPO / DEFAULT_BASELINE_EVAL))
    ap.add_argument("--work-dir", type=str, default=str(REPO / "artifacts/incremental"))
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--job-id", type=str, default="desk_v4_rubiks")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument(
        "--prepare-only",
        action="store_true",
        help="仅准备数据与 YAML，不启动训练（供测试/排障）",
    )
    return ap


def _fail(
    store: TrainingStatusStore,
    *,
    error: str,
    result_extra: dict | None = None,
    started: float | None = None,
) -> int:
    elapsed = (time.time() - started) if started is not None else 0.0
    store.write_progress(
        state="failed",
        stage="failed",
        message="failed",
        error=error,
        elapsed_s=elapsed,
        eta_s=0.0,
    )
    payload = {
        "passed": False,
        "error": error,
        "class_order": list(FINAL_CLASS_ORDER),
        "train_wall_s": None,
        "total_wall_s": elapsed,
        "rubiks_detection_rate": None,
        "old_map50": None,
        "baseline_old_map50": None,
        "weights_path": None,
        "retried": False,
    }
    if result_extra:
        payload.update(result_extra)
    store.write_result(payload)
    return 1


def _gt_classes(label_path: Path) -> set[int]:
    if not label_path.is_file():
        return set()
    out: set[int] = set()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.add(int(line.split()[0]))
    return out


def evaluate_rubiks_detection_rate(
    model,
    holdout_dir: Path,
    *,
    class_id: int = 5,
    conf: float = CONF_THRESH,
    device: str | int = 0,
    stem_prefix: str | None = None,
) -> float:
    """新类独立 holdout 检出率：含 GT class_id 的帧中被检出的比例。"""
    import cv2

    images = sorted((holdout_dir / "images").glob("*.png"))
    images += sorted((holdout_dir / "images").glob("*.jpg"))
    if stem_prefix:
        images = [p for p in images if p.stem.startswith(stem_prefix)]
    if not images:
        raise FileNotFoundError(
            f"rubiks holdout 为空: {holdout_dir} prefix={stem_prefix!r}"
        )
    hits: list[bool] = []
    for img_path in images:
        gt = _gt_classes(holdout_dir / "labels" / f"{img_path.stem}.txt")
        if class_id not in gt:
            continue
        bgr = cv2.imread(str(img_path))
        results = model.predict(bgr, conf=conf, verbose=False, device=device)
        detected: set[int] = set()
        if results and results[0].boxes is not None:
            for cls_id in results[0].boxes.cls.cpu().numpy().astype(int):
                detected.add(int(cls_id))
        hits.append(class_id in detected)
    if not hits:
        raise RuntimeError("rubiks holdout 无含目标类的帧")
    return sum(hits) / len(hits)


def evaluate_front_class_confidence(
    model,
    holdout_dir: Path,
    *,
    device: str | int = 0,
    threshold: float = DEPLOYMENT_DISPLAY_CONF,
) -> dict[str, dict[str, float]]:
    """固定前置 holdout 的逐类展示置信度门，不以整体 mAP 掩盖单类变黄。"""
    import cv2
    import numpy as np

    images = sorted((holdout_dir / "images").glob("front_*.png"))
    images += sorted((holdout_dir / "images").glob("front_*.jpg"))
    if not images:
        raise FileNotFoundError(f"固定前置 holdout 为空: {holdout_dir}")
    scores: dict[int, list[float]] = {i: [] for i in range(len(FINAL_CLASS_ORDER))}
    for img_path in images:
        expected = _gt_classes(holdout_dir / "labels" / f"{img_path.stem}.txt")
        bgr = cv2.imread(str(img_path))
        results = model.predict(bgr, conf=0.01, verbose=False, device=device)
        best: dict[int, float] = {}
        if results and results[0].boxes is not None:
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy().astype(float)
            for cid, conf in zip(classes, confs):
                best[int(cid)] = max(best.get(int(cid), 0.0), float(conf))
        for cid in expected:
            if cid in scores:
                scores[cid].append(best.get(cid, 0.0))
    metrics: dict[str, dict[str, float]] = {}
    for cid, values in scores.items():
        if not values:
            raise RuntimeError(
                f"固定前置 holdout 未标注类别 {cid}:{FINAL_CLASS_ORDER[cid]}"
            )
        arr = np.asarray(values, dtype=np.float64)
        metrics[FINAL_CLASS_ORDER[cid]] = {
            "n": int(len(arr)),
            "median_conf": float(np.median(arr)),
            "p10_conf": float(np.percentile(arr, 10)),
            "display_pass_rate": float(np.mean(arr >= float(threshold))),
        }
    return metrics


def evaluate_old_map50(
    model,
    data_yaml: Path,
    *,
    device: str | int = 0,
    old_class_ids: range | list[int] | None = None,
) -> float:
    """旧 5 类 holdout overall mAP50（对 0..4 取平均，忽略新类）。"""
    metrics = model.val(data=str(data_yaml), split="val", imgsz=640, device=device, verbose=False)
    ids = list(old_class_ids) if old_class_ids is not None else list(range(5))
    aps: list[float] = []
    for i in ids:
        aps.append(float(metrics.box.ap50[i]))
    if not aps:
        raise RuntimeError("old holdout mAP50 无有效类别")
    return sum(aps) / len(aps)


def run_training(
    *,
    data_yaml: Path,
    weights: Path,
    out_dir: Path,
    store: TrainingStatusStore,
    epochs: int,
    batch: int,
    workers: int,
    device: str,
    seed: int,
    imgsz: int,
    yolo_cls=None,
) -> Path:
    """从 desk_v4 权重微调；epoch callback 原子写 progress.json。"""
    from ultralytics import YOLO

    weights = assert_base_weights_allowed(weights)
    YOLOClass = yolo_cls or YOLO
    model = YOLOClass(str(weights))

    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    def on_fit_epoch_end(trainer) -> None:
        ep = int(getattr(trainer, "epoch", 0)) + 1  # ultralytics 0-based
        elapsed = time.time() - started
        store.write_progress(
            state="training",
            stage="training",
            epoch=ep,
            epochs=epochs,
            elapsed_s=elapsed,
            message=f"epoch {ep}/{epochs}",
            error=None,
        )

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    store.write_progress(
        state="training",
        stage="training",
        epoch=0,
        epochs=epochs,
        elapsed_s=0.0,
        message="training started",
        error=None,
    )
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        patience=max(8, epochs // 2),
        project=str(out_dir),
        name="train_run",
        exist_ok=True,
        verbose=True,
        seed=seed,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.1,
        cos_lr=True,
        freeze=10,
    )

    candidates = [
        out_dir / "train_run" / "weights" / "best.pt",
        Path("runs/segment") / out_dir.name / "train_run" / "weights" / "best.pt",
    ]
    src_best = next((p for p in candidates if p.exists()), None)
    if src_best is None:
        hits = sorted(Path("runs").glob(f"**/{out_dir.name}/**/best.pt")) if Path("runs").exists() else []
        src_best = hits[-1] if hits else None
    if src_best is None or not src_best.exists():
        raise FileNotFoundError(f"训练未产出 best.pt（已查 {candidates}）")

    dst_best = out_dir / "best.pt"
    shutil.copy2(src_best, dst_best)
    return dst_best


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    store = TrainingStatusStore(out_dir / "progress.json", out_dir / "result.json")
    t0 = time.time()
    train_wall_s: float | None = None

    try:
        weights = assert_base_weights_allowed(args.weights)
    except Exception as exc:  # noqa: BLE001 — 顶层落盘失败原文
        return _fail(store, error=f"{type(exc).__name__}: {exc}", started=t0)

    try:
        store.write_progress(
            state="preparing",
            stage="preparing",
            epoch=0,
            epochs=int(args.epochs),
            message="preparing dataset",
            error=None,
            elapsed_s=0.0,
        )
        manifest = prepare_incremental_dataset(
            work_dir=args.work_dir,
            old_train_dir=args.old_train,
            old_holdout_dir=args.old_holdout,
            enroll_dir=args.enroll,
            base_weights=weights,
            seed=int(args.seed),
            job_id=args.job_id,
        )
        atomic_manifest = out_dir / "prepare_manifest.json"
        atomic_write_json(atomic_manifest, manifest)
        if args.prepare_only:
            store.write_progress(
                state="idle",
                stage="prepare_only",
                message="prepare-only done",
                elapsed_s=time.time() - t0,
            )
            store.write_result(
                {
                    "passed": False,
                    "prepare_only": True,
                    "error": None,
                    "class_order": list(FINAL_CLASS_ORDER),
                    "manifest_path": str(atomic_manifest),
                    "retried": False,
                }
            )
            return 0
    except Exception as exc:  # noqa: BLE001
        return _fail(
            store,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            started=t0,
        )

    try:
        t_train = time.time()
        best_pt = run_training(
            data_yaml=Path(manifest["paths"]["data_train_yaml"]),
            weights=weights,
            out_dir=out_dir,
            store=store,
            epochs=int(args.epochs),
            batch=int(args.batch),
            workers=int(args.workers),
            device=str(args.device),
            seed=int(args.seed),
            imgsz=int(args.imgsz),
        )
        train_wall_s = time.time() - t_train
    except Exception as exc:  # noqa: BLE001
        # 失败原文保留，不自动重试
        return _fail(
            store,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            result_extra={"retried": False, "train_wall_s": train_wall_s},
            started=t0,
        )

    try:
        store.write_progress(
            state="evaluating",
            stage="evaluating",
            epoch=int(args.epochs),
            epochs=int(args.epochs),
            elapsed_s=time.time() - t0,
            message="evaluating holdouts",
            error=None,
        )
        from ultralytics import YOLO

        model = YOLO(str(best_pt))
        rubiks_front_rate = evaluate_rubiks_detection_rate(
            model,
            Path(manifest["paths"]["rubiks_holdout_dir"]),
            device=args.device,
            stem_prefix="front_",
        )
        rubiks_wrist_rate = evaluate_rubiks_detection_rate(
            model,
            Path(manifest["paths"]["rubiks_holdout_dir"]),
            device=args.device,
            stem_prefix="wrist_",
        )
        old_map50 = evaluate_old_map50(
            model,
            Path(manifest["paths"]["data_old_holdout_yaml"]),
            device=args.device,
        )
        baseline = load_baseline_old_map50(args.baseline_eval)
        gate = evaluate_quality_gates(
            # 主质量门就是实际部署使用的固定前置相机，不再用腕部结果代替。
            rubiks_detection_rate=rubiks_front_rate,
            old_map50=old_map50,
            baseline_old_map50=baseline,
        )
        failures = list(gate.failures)
        if rubiks_wrist_rate < 0.90:
            failures.append(
                f"rubiks wrist detection_rate {rubiks_wrist_rate:.4f} < gate 0.90"
            )
        front_class_confidence = evaluate_front_class_confidence(
            model,
            Path(manifest["paths"]["rubiks_holdout_dir"]),
            device=args.device,
        )
        for class_name, metrics in front_class_confidence.items():
            if metrics["display_pass_rate"] < 0.90:
                failures.append(
                    f"front {class_name} display>=0.90 rate "
                    f"{metrics['display_pass_rate']:.4f} < gate 0.90 "
                    f"(median={metrics['median_conf']:.4f})"
                )
        passed = bool(
            gate.passed and rubiks_wrist_rate >= 0.90 and not failures
        )
        total_wall = time.time() - t0
        result = {
            "passed": passed,
            "train_wall_s": train_wall_s,
            "total_wall_s": total_wall,
            "rubiks_detection_rate": gate.rubiks_detection_rate,
            "rubiks_front_detection_rate": rubiks_front_rate,
            "rubiks_wrist_detection_rate": rubiks_wrist_rate,
            "front_class_confidence": front_class_confidence,
            "old_map50": gate.old_map50,
            "baseline_old_map50": gate.baseline_old_map50,
            "old_map50_drop": gate.old_map50_drop,
            "weights_path": str(best_pt.resolve()),
            "class_order": list(FINAL_CLASS_ORDER),
            "failures": failures,
            "error": None if passed else "; ".join(failures),
            "retried": False,
            "pending": pending_weights_activatable(
                {
                    "passed": passed,
                    "class_order": list(FINAL_CLASS_ORDER),
                    "weights_path": str(best_pt.resolve()),
                },
                weights_path=best_pt,
            ),
        }
        store.write_result(result)
        if passed:
            store.write_progress(
                state="passed",
                stage="passed",
                epoch=int(args.epochs),
                epochs=int(args.epochs),
                elapsed_s=total_wall,
                eta_s=0.0,
                message="quality gates passed",
                error=None,
            )
            return 0
        return _fail(
            store,
            error=result["error"] or "quality gates failed",
            result_extra=result,
            started=t0,
        )
    except Exception as exc:  # noqa: BLE001
        return _fail(
            store,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            result_extra={
                "retried": False,
                "train_wall_s": train_wall_s,
                "weights_path": str(best_pt) if "best_pt" in locals() else None,
            },
            started=t0,
        )


if __name__ == "__main__":
    raise SystemExit(main())
