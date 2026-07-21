"""感知 v2 数据集工具：仿真实例分割 → YOLO-seg 标注 + 可视化/统计。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# desk_v4 闭集 5 类（盘子可感知但不可抓；不含客座魔方）
CLASS_NAMES = [
    "gelatin_box",
    "banana",
    "apple",
    "potted_meat_can",
    "plate",
]

ACTOR_TO_CLASS = {
    "gelatin_box_01": 0,
    "banana_01": 1,
    "apple_01": 2,
    "safe_can_01": 3,
    "plate_01": 4,
}

# 流水线闭集：v1=挂锁+泡棉（当前权重）；v2=挂锁+夹钳（正式重训后切换）
CONVEYOR_CLASS_NAMES = ["padlock", "foam_brick"]
CONVEYOR_ACTOR_TO_CLASS = {
    **{f"part_padlock_{i:02d}": 0 for i in (1, 2, 3)},
    **{f"part_foam_brick_{i:02d}": 1 for i in (1, 2, 3)},
}

CONVEYOR_V2_CLASS_NAMES = ["padlock", "clamp"]
CONVEYOR_V2_ACTOR_TO_CLASS = {
    **{f"part_padlock_{i:02d}": 0 for i in range(1, 6)},
    **{f"part_clamp_{i:02d}": 1 for i in range(1, 6)},
}

_CLASS_BGR = [
    (40, 40, 220),
    (40, 200, 220),
    (80, 180, 80),
    (60, 180, 60),
    (180, 80, 180),
    (200, 160, 40),
]

MIN_MASK_PIXELS = 30
MIN_POLYGON_POINTS = 3


def build_actor_seg_lookup(segmentation_id_map: dict,
                           actor_to_class: dict | None = None) -> dict[int, int]:
    mapping = actor_to_class if actor_to_class is not None else ACTOR_TO_CLASS
    out: dict[int, int] = {}
    for seg_id, obj in segmentation_id_map.items():
        name = getattr(obj, "name", None)
        if name in mapping:
            out[int(seg_id)] = mapping[name]
    return out


def mask_to_yolo_polygons(
    seg: np.ndarray,
    seg_to_class: dict[int, int],
    min_pixels: int = MIN_MASK_PIXELS,
) -> list[str]:
    if seg.ndim == 3:
        seg = seg[..., 0]
    h, w = seg.shape
    lines: list[str] = []
    for seg_id, class_id in seg_to_class.items():
        mask = (seg == seg_id).astype(np.uint8)
        if int(mask.sum()) < min_pixels:
            continue
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < min_pixels:
                continue
            eps = 0.002 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, eps, True)
            if len(approx) < MIN_POLYGON_POINTS:
                continue
            pts = approx.reshape(-1, 2).astype(np.float64)
            pts[:, 0] /= w
            pts[:, 1] /= h
            pts = np.clip(pts, 0.0, 1.0)
            coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)
            lines.append(f"{class_id} {coords}")
    return lines


def count_instances(lines: list[str], class_names: list[str] | None = None) -> Counter:
    names = class_names or CLASS_NAMES
    c: Counter = Counter()
    for line in lines:
        cid = int(line.split()[0])
        if 0 <= cid < len(names):
            c[names[cid]] += 1
    return c


def overlay_masks(
    rgb: np.ndarray,
    seg: np.ndarray,
    seg_to_class: dict[int, int],
    class_names: list[str] | None = None,
    alpha: float = 0.45,
) -> np.ndarray:
    names = class_names or CLASS_NAMES
    if seg.ndim == 3:
        seg = seg[..., 0]
    out = rgb.copy()
    color_layer = out.copy()
    for seg_id, class_id in seg_to_class.items():
        mask = seg == seg_id
        if not mask.any():
            continue
        bgr = _CLASS_BGR[class_id % len(_CLASS_BGR)]
        color_layer[mask] = (bgr[2], bgr[1], bgr[0])
        ys, xs = np.nonzero(mask)
        m8 = mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (bgr[2], bgr[1], bgr[0]), 2)
        cx, cy = int(xs.mean()), int(ys.mean())
        label = names[class_id] if class_id < len(names) else str(class_id)
        cv2.putText(
            out, label, (cx - 20, max(12, cy - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return cv2.addWeighted(color_layer, alpha, out, 1 - alpha, 0)


def write_yolo_sample(
    out_dir: Path,
    stem: str,
    rgb: np.ndarray,
    lines: list[str],
    overlay: np.ndarray | None = None,
) -> None:
    out_dir = Path(out_dir)
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as iio
    iio.imwrite(img_dir / f"{stem}.png", rgb)
    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    if overlay is not None:
        ov_dir = out_dir / "overlays"
        ov_dir.mkdir(parents=True, exist_ok=True)
        iio.imwrite(ov_dir / f"{stem}.png", overlay)


def contact_sheet(
    image_paths: list[Path],
    out_path: Path,
    cols: int = 5,
    thumb: tuple[int, int] = (160, 120),
) -> None:
    import imageio.v2 as iio
    if not image_paths:
        return
    thumbs = []
    for p in image_paths:
        im = iio.imread(p)
        if im.ndim == 2:
            im = np.stack([im] * 3, axis=-1)
        thumbs.append(cv2.resize(im, thumb))
    cols = max(1, min(cols, len(thumbs)))
    rows = (len(thumbs) + cols - 1) // cols
    canvas = np.zeros((rows * thumb[1], cols * thumb[0], 3), dtype=np.uint8)
    for i, t in enumerate(thumbs):
        r, c = divmod(i, cols)
        canvas[r * thumb[1]:(r + 1) * thumb[1], c * thumb[0]:(c + 1) * thumb[0]] = t
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(out_path, canvas)


def write_data_yaml(out_dir: Path, class_names: list[str] | None = None) -> None:
    out_dir = Path(out_dir)
    names_list = class_names or CLASS_NAMES
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(names_list))
    text = (
        f"path: {out_dir.resolve()}\n"
        f"train: images\n"
        f"val: images\n"
        f"names:\n{names}\n"
    )
    (out_dir / "data.yaml").write_text(text)


def summarize_stats(
    out_dir: Path,
    class_counts: Counter,
    distances: list[float],
    elevations_deg: list[float],
    n_frames: int,
    n_attempts: int,
    n_ik_ok: int,
    azimuths_deg: list[float] | None = None,
    class_names: list[str] | None = None,
) -> dict:
    names = class_names or CLASS_NAMES
    dist = np.asarray(distances, dtype=np.float64) if distances else np.array([])
    elev = np.asarray(elevations_deg, dtype=np.float64) if elevations_deg else np.array([])
    azim = np.asarray(azimuths_deg, dtype=np.float64) if azimuths_deg else np.array([])

    def _hist(arr, edges):
        if arr.size == 0:
            return {"edges": edges, "counts": [0] * (len(edges) - 1)}
        counts, _ = np.histogram(arr, bins=edges)
        return {"edges": list(edges), "counts": [int(x) for x in counts]}

    stats = {
        "n_frames": n_frames,
        "n_attempts": n_attempts,
        "n_ik_ok": n_ik_ok,
        "ik_success_rate": (n_ik_ok / n_attempts) if n_attempts else 0.0,
        "instances_per_class": {k: int(class_counts.get(k, 0)) for k in names},
        "class_names": names,
        "distance_m": _hist(dist, [0.3, 0.45, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3]),
        "elevation_deg": _hist(elev, [20, 30, 40, 50, 60, 70, 80]),
        "azimuth_deg": {
            "histogram_45deg": _hist(azim, list(range(-180, 181, 45))),
        },
    }
    if dist.size:
        stats["distance_m"].update(
            mean=float(dist.mean()), min=float(dist.min()), max=float(dist.max()))
    if elev.size:
        stats["elevation_deg"].update(
            mean=float(elev.mean()), min=float(elev.min()), max=float(elev.max()))
    if azim.size:
        stats["azimuth_deg"].update(
            mean=float(azim.mean()), min=float(azim.min()), max=float(azim.max()))
    (Path(out_dir) / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False))
    return stats
