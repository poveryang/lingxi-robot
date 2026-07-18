"""感知 v2 数据集工具：仿真实例分割 → YOLO-seg 标注 + 可视化/统计。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# 桌面 7 类（流水线零件另批）
CLASS_NAMES = [
    "red_cube",
    "blue_cube",
    "red_cylinder",
    "cup",
    "banana",
    "soup_can",
    "marker",
]

ACTOR_TO_CLASS = {
    "red_cube_01": 0,
    "blue_cube_01": 1,
    "red_cylinder_01": 2,
    "cup_01": 3,
    "banana_01": 4,
    "soup_can_01": 5,
    "marker_01": 6,
}

# 叠加可视化调色板（BGR）
_CLASS_BGR = [
    (40, 40, 220),    # red_cube
    (220, 120, 40),   # blue_cube
    (40, 80, 200),    # red_cylinder
    (60, 180, 60),    # cup
    (40, 200, 220),   # banana
    (180, 80, 180),   # soup_can
    (200, 160, 40),   # marker
]

MIN_MASK_PIXELS = 30
MIN_POLYGON_POINTS = 3


def build_actor_seg_lookup(segmentation_id_map: dict) -> dict[int, int]:
    """segmentation_id → YOLO class_id（仅 7 个可抓物；其余忽略）。"""
    out: dict[int, int] = {}
    for seg_id, obj in segmentation_id_map.items():
        name = getattr(obj, "name", None)
        if name in ACTOR_TO_CLASS:
            out[int(seg_id)] = ACTOR_TO_CLASS[name]
    return out


def mask_to_yolo_polygons(
    seg: np.ndarray,
    seg_to_class: dict[int, int],
    min_pixels: int = MIN_MASK_PIXELS,
) -> list[str]:
    """实例分割图 → YOLO-seg 文本行（归一化多边形）。

    seg: (H, W) 或 (H, W, 1) int，像素值为 SAPIEN segmentation id。
    """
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
            # 适度简化，避免超长多边形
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


def count_instances(lines: list[str]) -> Counter:
    c: Counter = Counter()
    for line in lines:
        cid = int(line.split()[0])
        c[CLASS_NAMES[cid]] += 1
    return c


def overlay_masks(
    rgb: np.ndarray,
    seg: np.ndarray,
    seg_to_class: dict[int, int],
    alpha: float = 0.45,
) -> np.ndarray:
    """RGB + 半透明类色掩码 + 轮廓。"""
    if seg.ndim == 3:
        seg = seg[..., 0]
    out = rgb.copy()
    color_layer = out.copy()
    for seg_id, class_id in seg_to_class.items():
        mask = seg == seg_id
        if not mask.any():
            continue
        bgr = _CLASS_BGR[class_id % len(_CLASS_BGR)]
        # rgb 图用 RGB 序
        color_layer[mask] = (bgr[2], bgr[1], bgr[0])
        ys, xs = np.nonzero(mask)
        # 轮廓：形态学边界
        m8 = mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (bgr[2], bgr[1], bgr[0]), 2)
        # 类名标签（掩码质心）
        cx, cy = int(xs.mean()), int(ys.mean())
        cv2.putText(
            out, CLASS_NAMES[class_id], (cx - 20, max(12, cy - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA,
        )
    blended = cv2.addWeighted(color_layer, alpha, out, 1 - alpha, 0)
    return blended


def write_yolo_sample(
    out_dir: Path,
    stem: str,
    rgb: np.ndarray,
    lines: list[str],
    overlay: np.ndarray | None = None,
) -> None:
    """写入 images/{stem}.png、labels/{stem}.txt，可选 overlays/。"""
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
    """拼图快览。"""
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


def write_data_yaml(out_dir: Path) -> None:
    out_dir = Path(out_dir)
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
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
) -> dict:
    """写 stats.json 并返回字典。"""
    dist = np.asarray(distances, dtype=np.float64) if distances else np.array([])
    elev = np.asarray(elevations_deg, dtype=np.float64) if elevations_deg else np.array([])
    azim = np.asarray(azimuths_deg, dtype=np.float64) if azimuths_deg else np.array([])

    def _hist(arr, edges):
        if arr.size == 0:
            return {"edges": edges, "counts": [0] * (len(edges) - 1)}
        counts, _ = np.histogram(arr, bins=edges)
        return {"edges": list(edges), "counts": [int(x) for x in counts]}

    # 方位：[-180,180) → 8 个 45° 扇区
    azim_edges = list(range(-180, 181, 45))
    stats = {
        "n_frames": n_frames,
        "n_attempts": n_attempts,
        "n_ik_ok": n_ik_ok,
        "ik_success_rate": (n_ik_ok / n_attempts) if n_attempts else 0.0,
        "instances_per_class": {k: int(class_counts.get(k, 0)) for k in CLASS_NAMES},
        "distance_m": {
            "mean": float(dist.mean()) if dist.size else None,
            "min": float(dist.min()) if dist.size else None,
            "max": float(dist.max()) if dist.size else None,
            "histogram": _hist(dist, [0.3, 0.45, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3]),
        },
        "elevation_deg": {
            "mean": float(elev.mean()) if elev.size else None,
            "min": float(elev.min()) if elev.size else None,
            "max": float(elev.max()) if elev.size else None,
            "histogram": _hist(elev, [20, 30, 40, 50, 60, 70, 80]),
        },
        "azimuth_deg": {
            "mean": float(azim.mean()) if azim.size else None,
            "min": float(azim.min()) if azim.size else None,
            "max": float(azim.max()) if azim.size else None,
            "histogram_45deg": _hist(azim, azim_edges),
        },
        "class_names": CLASS_NAMES,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    return stats
