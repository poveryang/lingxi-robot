"""PILLBOX 腕拍图像工具：NG 叠标、存图、照片墙。"""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio.v2 as iio
import numpy as np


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


def save_pillbox_photo(
    image_rgb: np.ndarray,
    run_dir: Path | str,
    object_id: str,
    *,
    is_ng: bool,
) -> Path:
    """保存单张腕拍图（NG 自动叠标），返回文件路径。"""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "ng" if is_ng else "ok"
    path = out_dir / f"{object_id}_{tag}.png"
    out = overlay_ng_text(image_rgb, is_ng=is_ng)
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
