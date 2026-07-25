"""PACKAGE 腕拍图像工具：NG 叠标、存图、照片墙。"""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio.v2 as iio
import numpy as np

DEFAULT_ROI_REL_XYXY = (0.36, 0.30, 0.64, 0.70)


def overlay_ng_text(image_rgb: np.ndarray, *, is_ng: bool) -> np.ndarray:
    """在 RGB 图像上叠加红色 NG 文本；OK 图保持原样。"""
    if not is_ng:
        return image_rgb.copy()
    out = image_rgb.copy()
    h, w = out.shape[:2]
    scale = max(0.8, min(w, h) / 240.0)
    thickness = max(2, int(round(scale * 2)))
    org = (int(0.04 * w), int(0.14 * h))
    # 先黑描边再红字，确保背景复杂时可读。
    cv2.putText(
        out,
        "NG",
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        "NG",
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 0, 0),
        thickness,
        cv2.LINE_AA,
    )
    return out


def default_roi_rect(
    image_shape: tuple[int, int, int] | tuple[int, int],
    *,
    rel_xyxy: tuple[float, float, float, float] = DEFAULT_ROI_REL_XYXY,
) -> tuple[int, int, int, int]:
    """给定图像尺寸返回固定中心 ROI 框（像素坐标）。"""
    h, w = int(image_shape[0]), int(image_shape[1])
    x1 = int(round(rel_xyxy[0] * w))
    y1 = int(round(rel_xyxy[1] * h))
    x2 = int(round(rel_xyxy[2] * w))
    y2 = int(round(rel_xyxy[3] * h))
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 1, min(w - 1, x2))
    y2 = max(y1 + 1, min(h - 1, y2))
    return (x1, y1, x2, y2)


def overlay_roi_box(
    image_rgb: np.ndarray,
    *,
    roi_xyxy: tuple[int, int, int, int] | None = None,
    color_rgb: tuple[int, int, int] = (255, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """叠加 ROI 矩形框（纯标注，无识别语义）。"""
    out = image_rgb.copy()
    x1, y1, x2, y2 = roi_xyxy or default_roi_rect(out.shape)
    cv2.rectangle(
        out,
        (int(x1), int(y1)),
        (int(x2), int(y2)),
        color_rgb,
        int(max(1, thickness)),
        cv2.LINE_AA,
    )
    return out


def save_package_photo(
    image_rgb: np.ndarray,
    run_dir: Path | str,
    object_id: str,
    *,
    is_ng: bool,
    roi_xyxy: tuple[int, int, int, int] | None = None,
) -> Path:
    """保存单张腕拍图（NG 自动叠标），返回文件路径。"""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "ng" if is_ng else "ok"
    path = out_dir / f"{object_id}_{tag}.png"
    out = overlay_roi_box(image_rgb, roi_xyxy=roi_xyxy)
    out = overlay_ng_text(out, is_ng=is_ng)
    iio.imwrite(path, out)
    return path


def build_photo_wall(
    image_paths: list[Path | str],
    out_path: Path | str,
    *,
    n_cols: int = 5,
) -> Path:
    """把多张图片拼成一张照片墙。"""
    if not image_paths:
        raise ValueError("image_paths 不能为空")
    imgs = [iio.imread(Path(p)) for p in image_paths]
    h = min(int(im.shape[0]) for im in imgs)
    w = min(int(im.shape[1]) for im in imgs)
    resized = [
        cv2.resize(np.asarray(im, dtype=np.uint8), (w, h), interpolation=cv2.INTER_AREA)
        for im in imgs
    ]
    rows = []
    for i in range(0, len(resized), n_cols):
        chunk = resized[i : i + n_cols]
        if len(chunk) < n_cols:
            blank = np.zeros((h, w, 3), dtype=np.uint8)
            chunk = chunk + [blank] * (n_cols - len(chunk))
        rows.append(np.concatenate(chunk, axis=1))
    wall = np.concatenate(rows, axis=0)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(out, wall)
    return out
