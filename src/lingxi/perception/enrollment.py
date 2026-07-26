"""ENROLL-CAP-01：桌面单 guest（魔方）腕部多视角采集 + 影子重建反标。

纯函数可单测；机器人动作只在所有者线程由 ``run_enrollment`` 调用。
UI / 主线程只读 ``EnrollmentProgress`` 带锁快照，绝不直接 render/RGBD/env.step。
"""

from __future__ import annotations

import json
import math
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

# --------------- 名称 / slug 白名单（防路径穿越） ---------------

# 展示名 → 程序侧 slug；UI/用户说法必须经此表，禁止任意路径片段
ENROLL_NAME_ALIASES: dict[str, str] = {
    "魔方": "rubiks",
    "彩色方块": "rubiks",
    "方块": "rubiks",
    "rubiks": "rubiks",
    "rubik": "rubiks",
    "cube": "rubiks",
    "星际魔方": "star_rubiks",
    "star_rubiks": "star_rubiks",
    "彩色魔方": "color_rubiks",
    "color_rubiks": "color_rubiks",
}

_SLUG_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_FORBIDDEN_SLUG_PARTS = ("..", "/", "\\", "\x00")


def sanitize_enroll_slug(name: str | None, *, default: str = "rubiks") -> str:
    """把用户说法映射到白名单 slug；拒绝路径穿越与未知名。"""
    raw = (name or "").strip()
    if not raw:
        return default
    if any(p in raw for p in _FORBIDDEN_SLUG_PARTS):
        raise ValueError(f"非法采集名称（路径穿越风险）: {name!r}")
    key = raw.lower() if raw.isascii() else raw
    if key in ENROLL_NAME_ALIASES:
        slug = ENROLL_NAME_ALIASES[key]
    elif raw in ENROLL_NAME_ALIASES:
        slug = ENROLL_NAME_ALIASES[raw]
    else:
        # 仅允许已注册 slug 字面量
        slug = key if key in set(ENROLL_NAME_ALIASES.values()) else ""
        if not slug:
            raise ValueError(
                f"未注册的采集名称 {name!r}；允许: {sorted(set(ENROLL_NAME_ALIASES))}"
            )
    if not _SLUG_RE.match(slug):
        raise ValueError(f"非法 slug: {slug!r}")
    if any(p in slug for p in _FORBIDDEN_SLUG_PARTS):
        raise ValueError(f"非法 slug: {slug!r}")
    return slug


def enroll_dataset_dir(root: Path | str, slug: str) -> Path:
    """``artifacts/dataset/enroll_<slug>/``；slug 必须已 sanitize。"""
    slug = sanitize_enroll_slug(slug)
    out = Path(root) / f"enroll_{slug}"
    # 二次防穿越：解析后必须仍在 root 下
    root_r = Path(root).resolve()
    out_r = out.resolve()
    if root_r not in out_r.parents and out_r != root_r:
        raise ValueError(f"路径逃逸: {out}")
    return out


def archive_enroll_dataset(root: Path | str, slug: str) -> Path | None:
    """可恢复地归档现有采集目录；无数据返回 None，绝不直接删除。"""
    out_dir = enroll_dataset_dir(root, slug)
    if not out_dir.exists() or not any(out_dir.iterdir()):
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup_dir = out_dir.with_name(f"{out_dir.name}.backup_{stamp}")
    suffix = 1
    while backup_dir.exists():
        backup_dir = out_dir.with_name(f"{out_dir.name}.backup_{stamp}_{suffix}")
        suffix += 1
    shutil.move(str(out_dir), str(backup_dir))
    return backup_dir


# --------------- 几何 / 影子管线纯函数 ---------------

DESK_PLANE_Z = 0.0
DESK_PLANE_EPS = 0.008
VOLUME_EXPAND = 1.15
RECON_IOU_MEAN_GATE = 0.85
RECON_IOU_P10_GATE = 0.70
MIN_MASK_PX = 40

# 预标定安全腕部视点：(azim_deg, elev_deg, dist_m)，相对目标
# 偏向 -x/+y 可达半球，避开基座后方死区
SAFE_WRIST_VIEWS: list[tuple[float, float, float]] = [
    (110.0, 48.0, 0.44),
    (145.0, 55.0, 0.40),
    (175.0, 52.0, 0.38),
    (-155.0, 55.0, 0.40),
    (-120.0, 48.0, 0.44),
]

TARGET_OBJECT_ID = "rubiks_01"
# 采集数据直接使用最终 6 类编号。固定前置全景不能只标魔方，否则画面中
# 未标注的旧物体会被训练器当成背景，造成盘子等旧类置信度下降。
ENROLL_CLASS_NAMES = [
    "gelatin_box", "banana", "apple", "potted_meat_can", "plate", "rubiks",
]
ENROLL_OBJECT_CLASS_IDS = {
    "gelatin_box_01": 0,
    "banana_01": 1,
    "apple_01": 2,
    "safe_can_01": 3,
    "plate_01": 4,
    "rubiks_01": 5,
}
RUBIKS_CLASS_ID = 5
ENROLL_ACTOR_TO_CLASS = {TARGET_OBJECT_ID: 0}


@dataclass
class OccupancyVolume:
    """世界系轴对齐占据体积（中心 + 半尺寸，已膨胀）。"""
    center: np.ndarray  # (3,)
    half_extents: np.ndarray  # (3,)

    def contains(self, pts: np.ndarray) -> np.ndarray:
        if pts.size == 0:
            return np.zeros((0,), dtype=bool)
        d = np.abs(pts - self.center[None, :])
        return np.all(d <= self.half_extents[None, :], axis=1)

    def to_dict(self) -> dict:
        return {
            "center": [float(x) for x in self.center],
            "half_extents": [float(x) for x in self.half_extents],
        }


def estimate_occupancy_volume(
    depth_m: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    E: np.ndarray,
    *,
    expand: float = VOLUME_EXPAND,
    desk_z: float = DESK_PLANE_Z,
    desk_eps: float = DESK_PLANE_EPS,
) -> OccupancyVolume | None:
    """初始掩码+深度 → 世界系占据体积（桌面平面剔除后）。"""
    from lingxi.perception.rgbd import world_points_from_mask

    pts = world_points_from_mask(depth_m, K, E, mask)
    if len(pts) < 16:
        return None
    pts = pts[pts[:, 2] > desk_z + desk_eps]
    if len(pts) < 16:
        return None
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) * float(expand)
    half = np.maximum(half, np.array([0.02, 0.02, 0.015], dtype=np.float64))
    return OccupancyVolume(center=center.astype(np.float64),
                           half_extents=half.astype(np.float64))


def depth_crop_mask(
    depth_m: np.ndarray,
    K: np.ndarray,
    E: np.ndarray,
    volume: OccupancyVolume,
    *,
    desk_z: float = DESK_PLANE_Z,
    desk_eps: float = DESK_PLANE_EPS,
    min_depth: float = 0.05,
) -> np.ndarray:
    """深度反投影 → 体积内 ∩ 桌面上方 → 回投 2D 掩码。"""
    h, w = depth_m.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    z = depth_m.astype(np.float64)
    valid = z > min_depth
    if not valid.any():
        return np.zeros((h, w), dtype=np.uint8)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    X = (xs - cx) * z / fx
    Y = (ys - cy) * z / fy
    cam = np.stack([X, Y, z], axis=-1)  # (H,W,3)
    R, t = E[:3, :3], E[:3, 3]
    # world = (pc - t) @ R   （与 rgbd.world_points_from_mask 一致）
    world = (cam - t) @ R
    inside = volume.contains(world.reshape(-1, 3)).reshape(h, w)
    above = world[:, :, 2] > (desk_z + desk_eps)
    out = (valid & inside & above).astype(np.uint8) * 255
    return out


def fuse_point_clouds(clouds: list[np.ndarray],
                      *, max_points: int = 80_000) -> np.ndarray:
    """多视角世界系点云拼接（FK 已知外参，零配准）。

    支持 ``(N,3)`` XYZ 或 ``(N,6)`` XYZRGB（RGB 0..255）；混合输入时缺色列填灰。
    """
    parts_raw = [c for c in clouds if c is not None and len(c) > 0]
    if not parts_raw:
        return np.empty((0, 3), dtype=np.float64)
    parts: list[np.ndarray] = []
    want6 = any(np.asarray(c).ndim == 2 and np.asarray(c).shape[1] >= 6
                for c in parts_raw)
    for c in parts_raw:
        arr = np.asarray(c, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 3:
            continue
        if want6:
            if arr.shape[1] >= 6:
                parts.append(arr[:, :6])
            else:
                pad = np.full((len(arr), 3), 120.0, dtype=np.float64)
                parts.append(np.concatenate([arr[:, :3], pad], axis=1))
        else:
            parts.append(arr[:, :3])
    if not parts:
        return np.empty((0, 6 if want6 else 3), dtype=np.float64)
    fused = np.concatenate(parts, axis=0)
    if len(fused) > max_points:
        idx = np.linspace(0, len(fused) - 1, max_points).astype(np.int64)
        fused = fused[idx]
    return fused.astype(np.float64)


# REQ-08 样式 F：密桌面「地毯」+ 青色目标；抬高非目标物用略深木色区分
_LIVE_TARGET_RGB = (40, 220, 255)
_LIVE_DESK_RGB = (180, 150, 110)
_LIVE_PROP_RGB = (120, 95, 75)  # 桌面以上的邻物（非目标）


def colored_world_points_from_masks(
    depth_m: np.ndarray,
    K: np.ndarray,
    E: np.ndarray,
    target_mask: np.ndarray,
    *,
    background_mask: np.ndarray | None = None,
    min_depth: float = 0.05,
    target_rgb: tuple[int, int, int] = _LIVE_TARGET_RGB,
    background_rgb: tuple[int, int, int] = _LIVE_DESK_RGB,
    prop_rgb: tuple[int, int, int] = _LIVE_PROP_RGB,
    desk_z_max: float = 0.025,
    max_target_points: int = 40_000,
    max_background_points: int = 70_000,
) -> np.ndarray:
    """目标 + 背景反投影为 ``(N,6)`` XYZRGB（样式 F：密木色桌面 + 青目标）。"""
    from lingxi.perception.rgbd import world_points_from_mask

    tgt = world_points_from_mask(depth_m, K, E, target_mask, min_depth=min_depth)
    if len(tgt) > max_target_points:
        idx = np.linspace(0, len(tgt) - 1, max_target_points).astype(np.int64)
        tgt = tgt[idx]
    chunks: list[np.ndarray] = []
    if len(tgt) > 0:
        cols = np.tile(np.asarray(target_rgb, dtype=np.float64), (len(tgt), 1))
        # 轻微噪声避免「塑料块」感
        cols = np.clip(cols + np.random.default_rng(0).normal(0, 6, cols.shape), 0, 255)
        chunks.append(np.concatenate([tgt, cols], axis=1))
    if background_mask is not None:
        bg = world_points_from_mask(
            depth_m, K, E, background_mask, min_depth=min_depth)
        if len(bg) > max_background_points:
            idx = np.linspace(0, len(bg) - 1, max_background_points).astype(np.int64)
            bg = bg[idx]
        if len(bg) > 0:
            desk = bg[:, 2] <= float(desk_z_max)
            cols = np.empty((len(bg), 3), dtype=np.float64)
            cols[desk] = np.asarray(background_rgb, dtype=np.float64)
            cols[~desk] = np.asarray(prop_rgb, dtype=np.float64)
            # 木纹噪声
            rng = np.random.default_rng(1)
            cols = np.clip(cols + rng.normal(0, 10, cols.shape), 0, 255)
            chunks.append(np.concatenate([bg, cols], axis=1))
    if not chunks:
        return np.empty((0, 6), dtype=np.float64)
    return np.concatenate(chunks, axis=0)


def background_mask_excluding(
    depth_m: np.ndarray,
    target_mask: np.ndarray,
    *,
    robot_mask: np.ndarray | None = None,
    min_depth: float = 0.05,
) -> np.ndarray:
    """有效深度且非目标、非机械臂的背景掩码。"""
    out = ((depth_m > min_depth) & (target_mask == 0)).astype(np.uint8) * 255
    if robot_mask is not None:
        out[robot_mask > 0] = 0
    return out


def robot_mask_from_seg(seg: np.ndarray, robot_seg_ids: set[int] | None) -> np.ndarray:
    if seg.ndim == 3:
        seg = seg[..., 0]
    out = np.zeros(seg.shape[:2], dtype=np.uint8)
    if not robot_seg_ids:
        return out
    for rid in robot_seg_ids:
        out[seg == int(rid)] = 255
    return out


def render_cloud_from_camera(
    points: np.ndarray,
    K: np.ndarray,
    E: np.ndarray,
    image_shape: tuple[int, int],
    *,
    colors: np.ndarray | None = None,
    size: tuple[int, int] = (384, 384),
    z_buffer_eps: float = 0.004,
    max_render_points: int = 28_000,
    bg_rgb: tuple[int, int, int] = (11, 15, 20),
) -> np.ndarray:
    """用腕相机 K/E 把世界系着色点云投成预览图（z-buffer 消隐）。

    ``points`` 可为 ``(N,3)`` 或 ``(N,6)``；``image_shape`` 为产生该 K 的原图 (H,W)。
    """
    del z_buffer_eps  # 保留参数兼容；当前用远→近覆盖近似消隐
    out_h, out_w = int(size[0]), int(size[1])
    img = np.empty((out_h, out_w, 3), dtype=np.uint8)
    img[:] = np.asarray(bg_rgb, dtype=np.uint8)
    if points is None:
        return img
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        return img
    xyz = pts[:, :3]
    if colors is not None:
        cols = np.asarray(colors, dtype=np.float64)
        if cols.shape[0] != len(xyz):
            cols = np.full((len(xyz), 3), 40.0, dtype=np.float64)
        else:
            cols = cols[:, :3]
    elif pts.shape[1] >= 6:
        cols = pts[:, 3:6]
    else:
        cols = np.full((len(xyz), 3), 40.0, dtype=np.float64)

    if len(xyz) > max_render_points:
        idx = np.linspace(0, len(xyz) - 1, max_render_points).astype(np.int64)
        xyz, cols = xyz[idx], cols[idx]

    h, w = int(image_shape[0]), int(image_shape[1])
    if h < 8 or w < 8:
        return img
    R, t = E[:3, :3], E[:3, 3]
    pc = xyz @ R.T + t
    z = pc[:, 2]
    keep = z > 0.05
    pc, z, cols = pc[keep], z[keep], cols[keep]
    if len(pc) == 0:
        return img
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    u = (pc[:, 0] * fx / z + cx).astype(np.int32)
    v = (pc[:, 1] * fy / z + cy).astype(np.int32)
    inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z, cols = u[inb], v[inb], z[inb], cols[inb]
    if len(u) == 0:
        return img

    # 远→近写入，近处覆盖；比逐像素 Python 比较更快
    order = np.argsort(-z)
    u, v, cols = u[order], v[order], cols[order]
    canvas = np.empty((h, w, 3), dtype=np.uint8)
    canvas[:] = np.asarray(bg_rgb, dtype=np.uint8)
    # 近处后写覆盖远处
    canvas[v, u] = np.clip(cols, 0, 255).astype(np.uint8)
    # 轻微膨胀减轻稀疏孔洞
    canvas = cv2.dilate(canvas, np.ones((2, 2), np.uint8), iterations=1)
    if (h, w) != (out_h, out_w):
        canvas = cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(canvas)


def project_points_hidden_surface(
    points_w: np.ndarray,
    K: np.ndarray,
    E: np.ndarray,
    image_shape: tuple[int, int],
    *,
    z_buffer_eps: float = 0.004,
) -> np.ndarray:
    """融合点云投影回 2D，带简易 z-buffer 隐藏面消除。"""
    h, w = image_shape
    mask = np.zeros((h, w), dtype=np.uint8)
    if points_w is None or len(points_w) == 0:
        return mask
    R, t = E[:3, :3], E[:3, 3]
    # cam = R @ world.T + t  的逆：从 world_points_from_mask 反推
    # world = (pc - t) @ R  ⇒  pc = world @ R.T + t
    pc = points_w @ R.T + t
    z = pc[:, 2]
    keep = z > 0.05
    pc = pc[keep]
    z = z[keep]
    if len(pc) == 0:
        return mask
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = (pc[:, 0] * fx / z + cx).astype(np.int32)
    v = (pc[:, 1] * fy / z + cy).astype(np.int32)
    inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z = u[inb], v[inb], z[inb]
    zbuf = np.full((h, w), np.inf, dtype=np.float64)
    for ui, vi, zi in zip(u, v, z):
        if zi < zbuf[vi, ui] - z_buffer_eps:
            zbuf[vi, ui] = zi
            mask[vi, ui] = 255
    # 轻微膨胀填孔
    if mask.any():
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    return mask


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.astype(bool)
    bb = b.astype(bool)
    inter = np.logical_and(aa, bb).sum()
    union = np.logical_or(aa, bb).sum()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter) / float(union)


def mask_center(mask: np.ndarray) -> tuple[float, float] | None:
    m = mask.astype(bool)
    if not m.any():
        return None
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean())


def center_error_px(a: np.ndarray, b: np.ndarray) -> float | None:
    ca, cb = mask_center(a), mask_center(b)
    if ca is None or cb is None:
        return None
    return float(math.hypot(ca[0] - cb[0], ca[1] - cb[1]))


def quality_gate_recon(
    ious: list[float],
    *,
    mean_gate: float = RECON_IOU_MEAN_GATE,
    p10_gate: float = RECON_IOU_P10_GATE,
) -> tuple[bool, dict]:
    arr = np.asarray(ious, dtype=np.float64)
    if arr.size == 0:
        stats = {"mean": 0.0, "p10": 0.0, "n": 0, "pass": False}
        return False, stats
    mean = float(arr.mean())
    p10 = float(np.percentile(arr, 10))
    ok = mean >= mean_gate and p10 >= p10_gate
    return ok, {"mean": mean, "p10": p10, "n": int(arr.size), "pass": ok,
                "mean_gate": mean_gate, "p10_gate": p10_gate}


def binary_mask_to_yolo_line(mask: np.ndarray, class_id: int = 0,
                             min_pixels: int = MIN_MASK_PX) -> list[str]:
    """单类二值掩码 → YOLO-seg 多边形行（不含机械臂：调用方须已剔除）。"""
    if mask.ndim == 3:
        mask = mask[..., 0]
    h, w = mask.shape
    m = (mask > 0).astype(np.uint8)
    if int(m.sum()) < min_pixels:
        return []
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines: list[str] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_pixels:
            continue
        eps = 0.002 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 3:
            continue
        pts = approx.reshape(-1, 2).astype(np.float64)
        pts[:, 0] /= w
        pts[:, 1] /= h
        pts = np.clip(pts, 0.0, 1.0)
        coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)
        lines.append(f"{class_id} {coords}")
    return lines


def exclude_robot_from_mask(seg: np.ndarray, target_seg_id: int,
                            robot_seg_ids: set[int] | None = None) -> np.ndarray:
    """真值目标掩码：仅保留目标 seg id；显式去掉机械臂/夹爪 id。"""
    if seg.ndim == 3:
        seg = seg[..., 0]
    out = (seg == int(target_seg_id)).astype(np.uint8) * 255
    if robot_seg_ids:
        for rid in robot_seg_ids:
            out[seg == int(rid)] = 0
    return out


def face_up_index(quat_wxyz) -> int:
    """立方体朝上的面索引 0..5（+z,-z,+x,-x,+y,-y 局部轴投影）。"""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)[:4]
    # 局部 +Z 转到世界
    w, x, y, z = q
    # R * [0,0,1]
    up = np.array([
        2 * (x * z + w * y),
        2 * (y * z - w * x),
        1 - 2 * (x * x + y * y),
    ], dtype=np.float64)
    axes = [
        np.array([0, 0, 1.0]),
        np.array([0, 0, -1.0]),
        np.array([1.0, 0, 0]),
        np.array([-1.0, 0, 0]),
        np.array([0, 1.0, 0]),
        np.array([0, -1.0, 0]),
    ]
    dots = [float(np.dot(up, a)) for a in axes]
    return int(np.argmax(dots))


def write_ply_xyz(path: Path, points: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    with path.open("w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        for p in pts:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def render_turntable_views(points: np.ndarray, out_png: Path,
                           out_gif: Path | None = None,
                           size: int = 256, n_views: int = 12) -> list[Path]:
    """简易正交投影转台图（不依赖 open3d）。"""
    import imageio.v2 as iio

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if points is None or len(points) < 8:
        blank = np.zeros((size, size, 3), dtype=np.uint8)
        iio.imwrite(out_png, blank)
        return [out_png]
    pts = points.copy()
    c = pts.mean(axis=0)
    pts -= c
    scale = np.abs(pts).max() + 1e-6
    pts /= scale
    frames = []
    for i in range(n_views):
        ang = 2 * math.pi * i / n_views
        ca, sa = math.cos(ang), math.sin(ang)
        # 绕 z 转，再俯视一点
        x = pts[:, 0] * ca - pts[:, 1] * sa
        y = pts[:, 0] * sa + pts[:, 1] * ca
        z = pts[:, 2]
        elev = 0.35
        u = x
        v = -elev * y + z
        img = np.zeros((size, size, 3), dtype=np.uint8)
        uu = ((u + 1.1) / 2.2 * (size - 1)).astype(np.int32)
        vv = ((1.1 - v) / 2.2 * (size - 1)).astype(np.int32)
        ok = (uu >= 0) & (uu < size) & (vv >= 0) & (vv < size)
        img[vv[ok], uu[ok]] = (40, 200, 255)
        frames.append(img)
    # contact-like strip for PNG
    sheet = np.concatenate(frames[:min(6, len(frames))], axis=1)
    iio.imwrite(out_png, sheet)
    written = [out_png]
    if out_gif is not None:
        out_gif = Path(out_gif)
        try:
            iio.mimsave(out_gif, frames, duration=0.12)
            written.append(out_gif)
        except Exception:  # noqa: BLE001
            pass
    return written


def plot_iou_histogram(ious: list[float], out_path: Path) -> Path:
    """IoU 分布图（matplotlib Agg）。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3))
    arr = np.asarray(ious, dtype=np.float64)
    if arr.size:
        ax.hist(arr, bins=20, range=(0, 1), color="#2a9d8f", edgecolor="white")
        ax.axvline(float(arr.mean()), color="#e76f51", linestyle="--",
                   label=f"mean={arr.mean():.3f}")
        ax.axvline(float(np.percentile(arr, 10)), color="#264653", linestyle=":",
                   label=f"p10={np.percentile(arr, 10):.3f}")
        ax.legend(fontsize=8)
    ax.set_xlabel("recon vs GT IoU")
    ax.set_ylabel("count")
    ax.set_title("Shadow reconstruction quality")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


# --------------- 方案 B：逐视点真实点云预览 ---------------

LIVE_CLOUD_PREVIEW_SIZE = (384, 384)
LIVE_CLOUD_MAX_POINTS = 80_000
LIVE_CLOUD_MIN_POINTS = 8
LIVE_CLOUD_MAX_RENDER_POINTS = 48_000
# 样式 D：非目标区域亮度/饱和度倍率（仍可见，但不抢戏）
_STYLE_D_OUTSIDE_BRIGHTNESS = 0.38
_STYLE_D_OUTSIDE_SATURATION = 0.22
_STYLE_D_GLOW_RGB = (40, 220, 255)
_STYLE_D_GLOW_ALPHA = 0.40


def render_wrist_rgb_target_glow(
    rgb: np.ndarray,
    target_mask: np.ndarray,
    *,
    size: tuple[int, int] = LIVE_CLOUD_PREVIEW_SIZE,
    outside_brightness: float = _STYLE_D_OUTSIDE_BRIGHTNESS,
    outside_saturation: float = _STYLE_D_OUTSIDE_SATURATION,
    glow_rgb: tuple[int, int, int] = _STYLE_D_GLOW_RGB,
    glow_alpha: float = _STYLE_D_GLOW_ALPHA,
    glow_dilate_px: int = 7,
) -> np.ndarray:
    """样式 D：腕部 RGB 为底；目标高亮描边；目标以外压暗去饱和（仍可见）。"""
    img = np.asarray(rgb)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = np.ascontiguousarray(img[..., :3])
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    m = np.asarray(target_mask)
    if m.ndim == 3:
        m = m[..., 0]
    m = (m > 0).astype(np.uint8)
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    outside = m == 0
    hsv[outside, 1] *= float(outside_saturation)
    hsv[outside, 2] *= float(outside_brightness)
    faded = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)

    out = faded.astype(np.float32)
    tgt = m > 0
    out[tgt] = img[tgt].astype(np.float32)

    if glow_dilate_px > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (glow_dilate_px, glow_dilate_px))
        soft = cv2.dilate(m, k, iterations=1)
    else:
        soft = m
    glow = np.asarray(glow_rgb, dtype=np.float32)
    ring = (soft > 0) & (~tgt)
    if ring.any():
        out[ring] = (1.0 - 0.55) * out[ring] + 0.55 * glow
    if tgt.any():
        a = float(glow_alpha)
        out[tgt] = (1.0 - a) * img[tgt].astype(np.float32) + a * glow

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    out_h, out_w = int(size[0]), int(size[1])
    if out_h > 0 and out_w > 0 and (h, w) != (out_h, out_w):
        out_u8 = cv2.resize(out_u8, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(out_u8)
_LIVE_DONE_RGB = (46, 204, 113)      # 完成视点绿
_LIVE_PENDING_RGB = (120, 120, 120)  # 未完成灰
_LIVE_EMPTY_TEXT = "Waiting for a valid view"


def render_live_cloud_preview(
    points: np.ndarray | None,
    planned_views: Sequence[tuple[float, float, float]] | None = None,
    *,
    completed_view_indices: Sequence[int] | set[int] | frozenset | None = None,
    target: np.ndarray | None = None,
    size: tuple[int, int] = LIVE_CLOUD_PREVIEW_SIZE,
) -> np.ndarray:
    """方案 B 纯渲染：真实累计点云为主体 + 外围覆盖轨道视点 → RGB uint8。

    - 深色背景；点云按高度着色，占画面主体。
    - 计划视点画在点云外围：已完成绿色、未完成灰色。
    - 无点/少点时返回明确空态，不伪造物体轮廓。
    - 使用 matplotlib Agg 无窗口后端；调用方拿到副本后即可丢弃返回值外的资源。
    """
    h, w = int(size[0]), int(size[1])
    if h < 32 or w < 32:
        h, w = LIVE_CLOUD_PREVIEW_SIZE
    pts = np.empty((0, 3), dtype=np.float64)
    if points is not None:
        arr = np.asarray(points, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 3 and len(arr) > 0:
            pts = arr[:, :3]
    done = set(int(i) for i in (completed_view_indices or ()))
    tgt = np.asarray(target if target is not None else [0.0, 0.0, 0.05],
                     dtype=np.float64).reshape(3)

    view_xy: list[tuple[float, float, bool]] = []
    if planned_views:
        for i, spec in enumerate(planned_views):
            az, el, dist = float(spec[0]), float(spec[1]), float(spec[2])
            eye, _ = viewpoint_eye_target(tgt, az, el, dist)
            view_xy.append((float(eye[0]), float(eye[1]), i in done))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PathCollection

    fig_w = max(w / 100.0, 2.0)
    fig_h = max(h / 100.0, 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=100)
    fig.patch.set_facecolor("#0b0f14")
    ax.set_facecolor("#0b0f14")
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    has_cloud = len(pts) >= LIVE_CLOUD_MIN_POINTS
    xs: list[float] = []
    ys: list[float] = []

    if has_cloud:
        # 俯视 XY，高度 Z 着色；点云为主体
        c = pts.mean(axis=0)
        local = pts - c
        sc = ax.scatter(
            local[:, 0], local[:, 1],
            c=pts[:, 2], cmap="viridis", s=4.0, linewidths=0, alpha=0.95,
            zorder=2,
        )
        assert isinstance(sc, PathCollection)
        xs.extend(local[:, 0].tolist())
        ys.extend(local[:, 1].tolist())
        origin = c[:2]
    else:
        origin = tgt[:2]
        ax.text(
            0.5, 0.52, _LIVE_EMPTY_TEXT,
            transform=ax.transAxes, ha="center", va="center",
            color="#6b7280", fontsize=11, zorder=1,
        )

    # 覆盖轨道：视点相对目标的 XY，再平移到与点云同一原点
    orbit_xy: list[tuple[float, float, bool]] = []
    for vx, vy, is_done in view_xy:
        lx, ly = vx - float(origin[0]), vy - float(origin[1])
        orbit_xy.append((lx, ly, is_done))
        xs.append(lx)
        ys.append(ly)

    if orbit_xy:
        # 轨道折线（闭合）
        ring = orbit_xy + [orbit_xy[0]]
        ax.plot(
            [p[0] for p in ring], [p[1] for p in ring],
            color="#374151", linewidth=1.0, alpha=0.85, zorder=3,
        )
        for lx, ly, is_done in orbit_xy:
            color = "#2ecc71" if is_done else "#787878"
            ax.scatter(
                [lx], [ly], c=color, s=42, linewidths=0.6,
                edgecolors="#111827", zorder=4,
            )

    if xs and ys:
        pad = 0.04
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        span = max(xmax - xmin, ymax - ymin, 0.08)
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        # 点云主体：略放大视点半径，使轨道落在外围
        half = 0.55 * span + pad
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
    else:
        ax.set_xlim(-0.2, 0.2)
        ax.set_ylim(-0.2, 0.2)

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    rgb = np.ascontiguousarray(buf[:, :, :3])
    plt.close(fig)
    if rgb.shape[0] != h or rgb.shape[1] != w:
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    return rgb.astype(np.uint8, copy=False)


def merge_and_publish_live_cloud(
    store: "EnrollmentStateStore",
    accum: np.ndarray | None,
    new_points: np.ndarray | None,
    *,
    planned_views: Sequence[tuple[float, float, float]],
    completed_view_indices: Sequence[int] | set[int] | frozenset,
    target: np.ndarray,
    views_done: int,
    views_total: int,
    max_points: int = LIVE_CLOUD_MAX_POINTS,
    camera_K: np.ndarray | None = None,
    camera_E: np.ndarray | None = None,
    camera_shape: tuple[int, int] | None = None,
    preview_rgb: np.ndarray | None = None,
    preview_mask: np.ndarray | None = None,
) -> np.ndarray:
    """合并本视点真实点 → 渲染预览 → 写回 store；返回封顶后的累计点云。

    预览优先样式 D（腕 RGB + 目标高亮 + 非目标淡化）；否则回退点云/俯视。
    """
    del camera_K, camera_E, camera_shape  # 样式 D 不依赖投影；保留参数兼容旧调用
    parts: list[np.ndarray] = []
    if accum is not None and len(accum) > 0:
        parts.append(np.asarray(accum, dtype=np.float64))
    if new_points is not None and len(new_points) > 0:
        parts.append(np.asarray(new_points, dtype=np.float64))
    fused = fuse_point_clouds(parts, max_points=max_points)
    if preview_rgb is not None and preview_mask is not None:
        preview = render_wrist_rgb_target_glow(
            preview_rgb, preview_mask, size=LIVE_CLOUD_PREVIEW_SIZE)
    elif len(fused) >= LIVE_CLOUD_MIN_POINTS:
        xyz = fused[:, :3] if fused.ndim == 2 and fused.shape[1] >= 3 else fused
        preview = render_live_cloud_preview(
            xyz,
            planned_views,
            completed_view_indices=completed_view_indices,
            target=target,
        )
    else:
        preview = render_live_cloud_preview(
            None, planned_views,
            completed_view_indices=completed_view_indices, target=target,
        )
    store.update(
        cloud_preview=preview,
        views_done=int(views_done),
        views_total=int(views_total),
    )
    return fused


def viewpoint_eye_target(
    target: np.ndarray,
    azim_deg: float,
    elev_deg: float,
    dist: float,
) -> tuple[np.ndarray, np.ndarray]:
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    direction = np.array([
        math.cos(el) * math.cos(az),
        math.cos(el) * math.sin(az),
        math.sin(el),
    ], dtype=np.float64)
    eye = np.asarray(target, dtype=np.float64) + dist * direction
    return eye, np.asarray(target, dtype=np.float64)


def perturb_view(
    azim: float, elev: float, dist: float, rng: np.random.Generator,
    *, daz: float = 4.0, delv: float = 3.0, dd: float = 0.02,
) -> tuple[float, float, float]:
    return (
        azim + float(rng.uniform(-daz, daz)),
        elev + float(rng.uniform(-delv, delv)),
        dist + float(rng.uniform(-dd, dd)),
    )


# --------------- 进度快照（UI 只读） ---------------

@dataclass
class EnrollmentProgress:
    state: str = "idle"  # idle|running|cancelling|done|failed|cancelled
    slug: str = ""
    display_name: str = ""
    round_idx: int = 0
    n_rounds: int = 0
    view_idx: int = 0
    n_views: int = 0
    views_done: int = 0  # 仅有效视点完成后递增
    views_total: int = 0  # 计划总视点（轮数 × 每轮视点数）
    valid_frames: int = 0
    discarded_frames: int = 0
    holdout_frames: int = 0
    faces_seen: list[int] = field(default_factory=list)
    message: str = ""
    wrist_rgb: Optional[np.ndarray] = None
    cloud_preview: Optional[np.ndarray] = None
    dataset_dir: str = ""
    training_label_source: str = ""
    recon_iou_mean: float | None = None
    wall_s: float = 0.0
    error: str = ""

    def snapshot(self) -> dict:
        return {
            "state": self.state,
            "slug": self.slug,
            "display_name": self.display_name,
            "round_idx": self.round_idx,
            "n_rounds": self.n_rounds,
            "view_idx": self.view_idx,
            "n_views": self.n_views,
            "views_done": self.views_done,
            "views_total": self.views_total,
            "valid_frames": self.valid_frames,
            "discarded_frames": self.discarded_frames,
            "holdout_frames": self.holdout_frames,
            "faces_seen": list(self.faces_seen),
            "n_faces": len(set(self.faces_seen)),
            "message": self.message,
            "dataset_dir": self.dataset_dir,
            "training_label_source": self.training_label_source,
            "recon_iou_mean": self.recon_iou_mean,
            "wall_s": self.wall_s,
            "error": self.error,
            "has_wrist": self.wrist_rgb is not None,
            "has_cloud": self.cloud_preview is not None,
        }


class EnrollmentStateStore:
    """带锁进度；任意线程可读，所有者线程写。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._progress = EnrollmentProgress()

    def update(self, **kwargs):
        with self._lock:
            for k, v in kwargs.items():
                if hasattr(self._progress, k):
                    setattr(self._progress, k, v)

    def get(self) -> dict:
        with self._lock:
            d = self._progress.snapshot()
            return d

    def get_images(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        with self._lock:
            wr = None if self._progress.wrist_rgb is None else self._progress.wrist_rgb.copy()
            cp = None if self._progress.cloud_preview is None else self._progress.cloud_preview.copy()
            return wr, cp

    def reset(self):
        with self._lock:
            self._progress = EnrollmentProgress()


# --------------- 采集主循环（所有者线程） ---------------

@dataclass
class EnrollmentConfig:
    object_id: str = TARGET_OBJECT_ID
    n_views: int = 5
    frames_per_view: int = 4
    n_flip_rounds: int = 2  # 环拍轮数 = 1 + flips；翻面次数
    min_valid: int = 60
    target_valid: int = 80
    holdout_frames: int = 20
    holdout_seeds_base: int = 9000
    max_wall_s: float = 180.0
    shadow_timebox_s: float = 7200.0  # 2h；超时回退 GT
    dataset_root: Path = field(
        default_factory=lambda: Path("artifacts/dataset"))
    micro_perturbs: bool = True


def _hand_to_tcp(base):
    hand = base.agent.robot.links_map["panda_hand"].pose.sp
    tcp = base.agent.tcp.pose.sp
    return hand.inv() * tcp


def _hand_sensor_or_none(env, camera_name: str = "hand_camera"):
    """安全取腕部传感器；无挂载返回 None，不抛错、不真值兜底。"""
    base = getattr(env, "unwrapped", env)
    scene = getattr(base, "scene", None)
    sensors = getattr(scene, "sensors", None) or {}
    if camera_name not in sensors:
        return None, None
    return base, sensors[camera_name]


def capture_hand_rgb(env, camera_name: str = "hand_camera") -> Optional[np.ndarray]:
    """腕部原始 RGB（所有者线程）。仅请求 RGB，无检测/分割/叠加。

    无 ``hand_camera`` 时返回 ``None``。
    """
    base, sensor = _hand_sensor_or_none(env, camera_name)
    if sensor is None:
        return None
    base.scene.update_render()
    sensor.capture()
    obs = sensor.get_obs(rgb=True, depth=False, position=False, segmentation=False)
    rgb = obs["rgb"]
    rgb = np.asarray(rgb[0].cpu() if hasattr(rgb, "cpu") else rgb[0], dtype=np.uint8)
    return rgb


def capture_hand_rgbd_preview(
    env, camera_name: str = "hand_camera"
) -> Optional[np.ndarray]:
    """腕部 RGB-D 竖向预览（上彩色、下深度伪彩），仅所有者线程调用。"""
    base, sensor = _hand_sensor_or_none(env, camera_name)
    if sensor is None:
        return None
    base.scene.update_render()
    sensor.capture()
    obs = sensor.get_obs(rgb=True, depth=True, position=False, segmentation=False)

    def _first_np(value):
        first = value[0]
        return np.asarray(first.cpu() if hasattr(first, "cpu") else first)

    rgb = _first_np(obs["rgb"]).astype(np.uint8)
    depth_m = _first_np(obs["depth"]).squeeze(-1).astype(np.float32) / 1000.0
    from lingxi.perception.rgbd import depth_colormap
    depth_rgb = depth_colormap(depth_m)
    if depth_rgb.shape[:2] != rgb.shape[:2]:
        depth_rgb = cv2.resize(
            depth_rgb, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.concatenate([rgb, depth_rgb.astype(np.uint8)], axis=0)


def _capture_camera_rgbd_seg(env, camera_name: str):
    """指定相机 RGB + 深度 + 分割 + K/E（所有者线程）。"""
    base, sensor = _hand_sensor_or_none(env, camera_name)
    if sensor is None:
        raise KeyError(f"{camera_name} 未挂载")
    base.scene.update_render()
    sensor.capture()
    obs = sensor.get_obs(rgb=True, depth=True, position=False, segmentation=True)
    def to_np(t):
        return np.asarray(t[0].cpu() if hasattr(t, "cpu") else t[0])

    rgb = to_np(obs["rgb"]).astype(np.uint8)
    depth_m = to_np(obs["depth"]).squeeze(-1).astype(np.float32) / 1000.0
    seg = to_np(obs["segmentation"]).astype(np.int32)
    if seg.ndim == 3:
        seg = seg[..., 0]
    E = sensor.camera.get_extrinsic_matrix()
    E = np.asarray(E[0].cpu() if hasattr(E, "cpu") else E[0], dtype=np.float64)
    K = sensor.camera.get_intrinsic_matrix()
    K = np.asarray(K[0].cpu() if hasattr(K, "cpu") else K[0], dtype=np.float64)
    return rgb, depth_m, seg, K, E


def _capture_hand_rgbd_seg(env, camera_name: str = "hand_camera"):
    """腕部 RGB + 深度 + 分割 + K/E（所有者线程）。"""
    return _capture_camera_rgbd_seg(env, camera_name)


def _robot_seg_ids(base) -> set[int]:
    ids: set[int] = set()
    smap = getattr(base, "segmentation_id_map", {}) or {}
    for sid, obj in smap.items():
        name = getattr(obj, "name", "") or ""
        low = name.lower()
        if ("panda" in low or "link" in low or "finger" in low
                or "hand" in low or "gripper" in low or "robot" in low):
            ids.add(int(sid))
    return ids


def _target_seg_id(base, object_id: str) -> int | None:
    smap = getattr(base, "segmentation_id_map", {}) or {}
    for sid, obj in smap.items():
        if getattr(obj, "name", None) == object_id:
            return int(sid)
    return None


def _complete_front_labels(
    base, seg: np.ndarray, robot_ids: set[int]
) -> tuple[list[str], dict[str, int], np.ndarray | None]:
    """固定前置全景的完整 6 类标签；返回行、每类实例数、魔方 mask。"""
    lines: list[str] = []
    counts = {name: 0 for name in ENROLL_CLASS_NAMES}
    rubiks_mask: np.ndarray | None = None
    for object_id, class_id in ENROLL_OBJECT_CLASS_IDS.items():
        sid = _target_seg_id(base, object_id)
        if sid is None:
            continue
        mask = exclude_robot_from_mask(seg, sid, robot_ids)
        if int((mask > 0).sum()) < MIN_MASK_PX:
            continue
        object_lines = binary_mask_to_yolo_line(mask, class_id)
        if not object_lines:
            continue
        lines.extend(object_lines)
        counts[ENROLL_CLASS_NAMES[class_id]] += len(object_lines)
        if object_id == TARGET_OBJECT_ID:
            rubiks_mask = mask
    return lines, counts, rubiks_mask


# 与 desk_scene hand_camera / collect_dataset.CAM_LOCAL 一致
_CAM_LOCAL_P = [0.0464982, -0.0200011, 0.0360011]
_CAM_LOCAL_Q = [0, 0.70710678, 0, 0.70710678]


def _to_sapien_pose(ms_pose):
    import sapien
    p = ms_pose.p
    q = ms_pose.q
    if hasattr(p, "cpu"):
        p = p[0].cpu().numpy()
        q = q[0].cpu().numpy()
    return sapien.Pose(p=np.asarray(p, dtype=np.float64),
                       q=np.asarray(q, dtype=np.float64))


def _cam_world_to_tcp(cam_world, t_hand_tcp):
    import sapien
    cam_local = sapien.Pose(p=_CAM_LOCAL_P, q=_CAM_LOCAL_Q)
    hand_world = cam_world * cam_local.inv()
    return hand_world * t_hand_tcp


def _try_ik_teleport(session, tcp_pose_world, use_planner_fallback: bool = False) -> bool:
    """与 collect_dataset.try_ik_teleport 同源：基座系 IK + set_qpos settle。"""
    import torch

    planner = session.planner.planner
    base = session.base_env
    qpos_full = base.agent.robot.get_qpos()[0].cpu().numpy()
    n_arm = len(planner.joint_vel_limits)
    tcp_base = session.planner.base_pose.inv() * tcp_pose_world
    goal = np.concatenate([np.asarray(tcp_base.p), np.asarray(tcp_base.q)])
    status, results = planner.IK(goal, qpos_full, n_init_qpos=40)
    best = None
    if status == "Success" and results:
        cur = qpos_full[:n_arm]
        best = min(results, key=lambda q: np.linalg.norm(q[:n_arm] - cur))
    elif use_planner_fallback:
        result = session.planner.move_to_pose_with_screw(
            tcp_pose_world, dry_run=True)
        if result == -1:
            result = session.planner.move_to_pose_with_RRTConnect(
                tcp_pose_world, dry_run=True)
        if result != -1:
            best = result["position"][-1]
    if best is None:
        return False
    new_q = qpos_full.copy()
    new_q[:n_arm] = best[:n_arm]
    base.agent.robot.set_qpos(torch.from_numpy(new_q).float().unsqueeze(0))
    session.gripper_state = 1
    session.settle(6)
    return True


def _ik_to_lookat(session, eye, target, t_hand_tcp) -> bool:
    """复用 collect_dataset 相机/IK 口径：look_at → cam→TCP → IK 瞬移。"""
    from mani_skill.utils import sapien_utils
    cam_ms = sapien_utils.look_at(eye.tolist(), target.tolist())
    cam_world = _to_sapien_pose(cam_ms)
    tcp_pose = _cam_world_to_tcp(cam_world, t_hand_tcp)
    return _try_ik_teleport(session, tcp_pose, use_planner_fallback=True)


def _safe_home(session, place_xy: tuple[float, float] | None = None):
    """取消/收尾：若持物则低位放回，再抬到安全高度。"""
    import sapien
    from lingxi.skills.core import CARRY_Z, LIFT_Z
    from lingxi.skills.base import SkillCancelled

    try:
        session.control.checkpoint()
    except SkillCancelled:
        session.control.reset()
    held = session.world.grasped_id()
    try:
        if held is not None:
            actor = session.base_env.objects.get(held)
            if place_xy is None and actor is not None:
                p = actor.pose.sp.p
                place_xy = (float(p[0]), float(p[1]))
            if place_xy is None:
                place_xy = (0.0, 0.15)
            tcp_q = session.base_env.agent.tcp.pose.sp.q
            x, y = place_xy
            session.move_to_pose(sapien.Pose([x, y, CARRY_Z], tcp_q))
            session.move_to_pose(sapien.Pose([x, y, 0.045], tcp_q))
            session.open_gripper()
            session.move_to_pose(sapien.Pose([x, y, LIFT_Z], tcp_q))
            session.settle(20)
        else:
            tcp = session.base_env.agent.tcp.pose.sp
            session.move_to_pose(
                sapien.Pose([float(tcp.p[0]), float(tcp.p[1]), LIFT_Z], tcp.q))
            session.settle(6)
    except Exception:  # noqa: BLE001
        try:
            session.open_gripper()
            session.settle(8)
        except Exception:  # noqa: BLE001
            pass


def _flip_object(session, object_id: str) -> dict:
    """顶抓 → 绕水平轴 90° → 低位释放 settle。失败如实返回。"""
    import sapien
    from lingxi.skills.core import pick, LIFT_Z, CARRY_Z
    from lingxi.skills.base import SkillCancelled

    out = {"success": False, "phase": "start", "skipped": False, "message": ""}
    try:
        session.control.checkpoint()
        actor = session.base_env.objects[object_id]
        home_xy = (float(actor.pose.sp.p[0]), float(actor.pose.sp.p[1]))
        r = pick(session, object_id, max_retries=1)
        out["phase"] = "pick"
        if not r.success:
            out["skipped"] = True
            out["message"] = r.message
            return out
        session.control.checkpoint()
        tcp = session.base_env.agent.tcp.pose.sp
        lift_p = [float(tcp.p[0]), float(tcp.p[1]), max(float(tcp.p[2]), LIFT_Z)]
        # 候选：局部 X/Y 90°、世界 Y 90°（水平轴）；规划失败则 IK 瞬移回退
        rot_cands = [
            ("local_x", sapien.Pose(q=[math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0])),
            ("local_y", sapien.Pose(q=[math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])),
            ("world_y", None),
        ]
        flipped = None
        used = None
        for name, rot in rot_cands:
            if name == "world_y":
                # 世界系绕 Y：R_world * tcp
                ry = sapien.Pose(q=[math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])
                cand = sapien.Pose(p=lift_p, q=(ry * sapien.Pose(q=tcp.q)).q)
            else:
                cand = sapien.Pose(p=lift_p, q=(tcp * rot).q)
            if session.move_to_pose(cand):
                flipped, used = cand, f"plan:{name}"
                break
            if _try_ik_teleport(session, cand, use_planner_fallback=True):
                flipped, used = cand, f"ik:{name}"
                break
        out["phase"] = "rotate"
        if flipped is None:
            out["skipped"] = True
            out["message"] = "翻面旋转规划失败"
            _safe_home(session, home_xy)
            return out
        out["rotate_mode"] = used
        session.control.checkpoint()
        # 低位释放 3–5cm；保持翻后姿态使落桌后朝上面变化
        release = sapien.Pose([home_xy[0], home_xy[1], 0.045], flipped.q)
        over = sapien.Pose([home_xy[0], home_xy[1], CARRY_Z], flipped.q)
        out["phase"] = "release"
        moved = session.move_to_pose(over) or _try_ik_teleport(
            session, over, use_planner_fallback=True)
        if not moved:
            out["skipped"] = True
            out["message"] = "放回上方规划失败"
            _safe_home(session, home_xy)
            return out
        released = session.move_to_pose(release) or _try_ik_teleport(
            session, release, use_planner_fallback=True)
        if not released:
            out["skipped"] = True
            out["message"] = "低位释放规划失败"
            _safe_home(session, home_xy)
            return out
        session.open_gripper()
        session.move_to_pose(over) or _try_ik_teleport(
            session, over, use_planner_fallback=True)
        session.settle(36)
        out["phase"] = "done"
        out["success"] = not session.world.is_grasped(object_id)
        if not out["success"]:
            out["skipped"] = True
            out["message"] = "放回后仍夹持"
            _safe_home(session, home_xy)
        else:
            out["message"] = f"翻面放回成功({used})"
            # 落稳后记录朝上面
            actor2 = session.base_env.objects[object_id]
            out["face_up_after"] = face_up_index(actor2.pose.sp.q)
        return out
    except SkillCancelled:
        out["skipped"] = True
        out["message"] = "cancelled"
        raise


def run_enrollment(
    session,
    *,
    slug: str,
    display_name: str,
    store: EnrollmentStateStore,
    config: EnrollmentConfig | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict:
    """所有者线程入口：环拍→翻面→再环拍→holdout；写出数据集与展品。

    holdout 在同场景内加大视点扰动续拍，不再每帧 ``env.reset``（避免臂反复回位）。
    不开启 session.recording，避免录像缓冲 RSS 回归。
    """
    from lingxi.perception.dataset import (
        contact_sheet,
        write_data_yaml,
        write_yolo_sample,
    )
    from lingxi.perception.rgbd import world_points_from_mask
    from lingxi.skills.base import SkillCancelled
    import imageio.v2 as iio

    cfg = config or EnrollmentConfig()
    slug = sanitize_enroll_slug(slug)
    out_dir = enroll_dataset_dir(cfg.dataset_root, slug)
    t0 = time.monotonic()
    shadow_t0 = t0
    rng = np.random.default_rng(42)

    def _cancelled() -> bool:
        if cancel_check and cancel_check():
            return True
        try:
            session.control.checkpoint()
        except SkillCancelled:
            return True
        return False

    def _wall() -> float:
        return time.monotonic() - t0

    store.update(
        state="running", slug=slug, display_name=display_name,
        dataset_dir=str(out_dir), message="开始采集",
        n_rounds=1 + cfg.n_flip_rounds, n_views=min(cfg.n_views, len(SAFE_WRIST_VIEWS)),
        views_done=0,
        views_total=(1 + cfg.n_flip_rounds) * min(cfg.n_views, len(SAFE_WRIST_VIEWS)),
        valid_frames=0, discarded_frames=0, holdout_frames=0,
        faces_seen=[], wall_s=0.0, error="",
        cloud_preview=None,
    )

    base = session.base_env
    if "hand_camera" not in base.scene.sensors:
        store.update(state="failed", error="hand_camera 未挂载",
                     message="场景未启用腕部相机", wall_s=_wall())
        return {"ok": False, "error": "no_hand_camera", "dataset_dir": str(out_dir)}
    if "front_camera" not in base.scene.sensors:
        store.update(state="failed", error="front_camera 未挂载",
                     message="场景未启用固定前置相机", wall_s=_wall())
        return {"ok": False, "error": "no_front_camera", "dataset_dir": str(out_dir)}

    # 每次主动采集生成全新数据集；旧数据可恢复地改名保存，避免腕部旧样本
    # 被误认为本次固定前置相机部署域数据。绝不移动/修改相机位姿。
    backup_dir = archive_enroll_dataset(cfg.dataset_root, slug)

    # 准备目录
    for sub in ("images", "labels", "overlays", "cameras",
                "holdout/images", "holdout/labels", "holdout/cameras", "model"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    # 确保不录像
    session.recording = False
    session.external_recording = False

    t_hand_tcp = _hand_to_tcp(base)
    robot_ids = _robot_seg_ids(base)
    frames_meta: list[dict] = []
    rounds_meta: list[dict] = []
    recon_ious: list[float] = []
    center_errs: list[float] = []
    face_set: set[int] = set()
    valid = 0
    front_train_n = 0
    front_holdout_n = 0
    front_class_instances = {name: 0 for name in ENROLL_CLASS_NAMES}
    discarded = 0
    stem_i = 0
    overlay_paths: list[Path] = []
    recon_overlay_paths: list[Path] = []
    use_recon_labels = False  # 最终由质量门决定；过程中先存双侧
    shadow_abandoned = False
    shadow_reason = ""
    accum_cloud = np.empty((0, 6), dtype=np.float64)
    views_done = 0
    views_total = (1 + cfg.n_flip_rounds) * min(cfg.n_views, len(SAFE_WRIST_VIEWS))
    last_preview_rgb: np.ndarray | None = None
    last_preview_mask: np.ndarray | None = None

    def save_sample(
        rgb, lines, camera_meta, overlay=None, *, holdout=False, prefix="wrist_"
    ) -> str:
        nonlocal stem_i
        stem = f"{prefix}{stem_i:05d}"
        stem_i += 1
        if holdout:
            root = out_dir / "holdout"
        else:
            root = out_dir
        write_yolo_sample(root, stem, rgb, lines, overlay=overlay)
        (root / "cameras").mkdir(parents=True, exist_ok=True)
        (root / "cameras" / f"{stem}.json").write_text(
            json.dumps(camera_meta, indent=2, ensure_ascii=False))
        if overlay is not None and not holdout:
            overlay_paths.append(root / "overlays" / f"{stem}.png")
        return stem

    try:
        n_views = min(cfg.n_views, len(SAFE_WRIST_VIEWS))
        views = SAFE_WRIST_VIEWS[:n_views]
        n_orbit_rounds = 1 + cfg.n_flip_rounds  # 初始环拍 + 每次翻面后再环拍

        for round_i in range(n_orbit_rounds):
            if _cancelled() or _wall() > cfg.max_wall_s:
                raise SkillCancelled()
            store.update(round_idx=round_i, message=f"环拍第 {round_i + 1}/{n_orbit_rounds} 轮",
                         wall_s=_wall())

            # 物体位姿 / 朝上面
            actor = base.objects[cfg.object_id]
            target = np.asarray(actor.pose.sp.p, dtype=np.float64).copy()
            target[2] = max(float(target[2]), 0.03)
            face = face_up_index(actor.pose.sp.q)
            face_set.add(face)
            store.update(faces_seen=sorted(face_set))

            # 本轮体积：首视点粗估计
            volume: OccupancyVolume | None = None
            round_clouds: list[np.ndarray] = []
            round_frame_ious: list[float] = []
            round_info = {
                "round": round_i, "face_up": face, "flip_before": round_i > 0,
                "views_ok": 0, "frames_ok": 0, "frames_discarded": 0,
                "flip": None,
            }

            for vi, (az0, el0, d0) in enumerate(views):
                if _cancelled() or _wall() > cfg.max_wall_s:
                    raise SkillCancelled()
                store.update(view_idx=vi, message=f"视点 {vi + 1}/{n_views}",
                             wall_s=_wall())
                view_ok = False
                view_live_clouds: list[np.ndarray] = []
                for fi in range(cfg.frames_per_view):
                    if _cancelled():
                        raise SkillCancelled()
                    if cfg.micro_perturbs:
                        az, el, dist = perturb_view(az0, el0, d0, rng)
                    else:
                        az, el, dist = az0, el0, d0
                    eye, tgt = viewpoint_eye_target(target, az, el, dist)
                    if not _ik_to_lookat(session, eye, tgt, t_hand_tcp):
                        discarded += 1
                        store.update(discarded_frames=discarded, wall_s=_wall())
                        continue
                    session.settle(4)
                    session.capture_frame()  # 刷新主画面
                    rgb, depth_m, seg, K, E = _capture_hand_rgbd_seg(session.env)
                    store.update(wrist_rgb=rgb, wall_s=_wall())

                    tid = _target_seg_id(base, cfg.object_id)
                    if tid is None:
                        discarded += 1
                        store.update(discarded_frames=discarded)
                        continue
                    gt_mask = exclude_robot_from_mask(seg, tid, robot_ids)
                    if int((gt_mask > 0).sum()) < MIN_MASK_PX:
                        discarded += 1
                        store.update(discarded_frames=discarded)
                        continue

                    # UI 样式 D：腕 RGB 跟手；目标青光高亮；非目标压暗去饱和仍可见。
                    # 目标 mask 来自仿真分割，与训练标签一致，演示中如实披露。
                    try:
                        preview = render_wrist_rgb_target_glow(
                            rgb, gt_mask, size=LIVE_CLOUD_PREVIEW_SIZE)
                        store.update(cloud_preview=preview)
                        last_preview_rgb = np.ascontiguousarray(rgb[..., :3].copy())
                        last_preview_mask = (gt_mask > 0).astype(np.uint8) * 255
                        # 仍累积目标点云供融合/落盘；预览不再依赖密背景点
                        live_pts = colored_world_points_from_masks(
                            depth_m, K, E, gt_mask, background_mask=None)
                        if len(live_pts) > 0:
                            view_live_clouds.append(live_pts)
                    except Exception:  # 预览失败不影响数据主线
                        pass

                    # 影子管线（可超时放弃）
                    recon_mask = None
                    iou = None
                    if not shadow_abandoned:
                        if time.monotonic() - shadow_t0 > cfg.shadow_timebox_s:
                            shadow_abandoned = True
                            shadow_reason = "shadow_timebox_exceeded"
                        else:
                            try:
                                if volume is None:
                                    volume = estimate_occupancy_volume(
                                        depth_m, gt_mask, K, E)
                                if volume is not None:
                                    crop = depth_crop_mask(depth_m, K, E, volume)
                                    pts = world_points_from_mask(
                                        depth_m, K, E, crop)
                                    if len(pts) > 0:
                                        round_clouds.append(pts)
                                    # 在线粗标：体积裁剪；融合后统一反标
                                    recon_mask = crop
                                    iou = mask_iou(recon_mask, gt_mask)
                                    if iou is not None:
                                        round_frame_ious.append(iou)
                            except Exception as e:  # noqa: BLE001
                                shadow_abandoned = True
                                shadow_reason = f"shadow_error:{e!r}"

                    camera_meta = {
                        "K": K.tolist(),
                        "E": E.tolist(),
                        "tcp_pose": {
                            "p": [float(x) for x in base.agent.tcp.pose.sp.p],
                            "q": [float(x) for x in base.agent.tcp.pose.sp.q],
                        },
                        "object_pose": {
                            "p": [float(x) for x in actor.pose.sp.p],
                            "q": [float(x) for x in actor.pose.sp.q],
                        },
                        "view": {"azim": az, "elev": el, "dist": dist,
                                 "round": round_i, "view_idx": vi, "frame_idx": fi},
                        "face_up": face,
                        "gt_mask_pixels": int((gt_mask > 0).sum()),
                        "recon_iou": iou,
                    }
                    # 训练标签稍后按质量门回写；先存 GT（保证主线可训）
                    gt_lines = binary_mask_to_yolo_line(gt_mask, RUBIKS_CLASS_ID)
                    if not gt_lines:
                        discarded += 1
                        store.update(discarded_frames=discarded)
                        continue
                    overlay = rgb.copy()
                    overlay[gt_mask > 0] = (
                        0.55 * overlay[gt_mask > 0] + np.array([40, 200, 80])
                    ).astype(np.uint8)
                    stem = save_sample(rgb, gt_lines, camera_meta, overlay=overlay)
                    # 并行存一份 recon 候选（若有）
                    if recon_mask is not None and int((recon_mask > 0).sum()) >= MIN_MASK_PX:
                        rdir = out_dir / "model" / "recon_labels_raw"
                        rdir.mkdir(parents=True, exist_ok=True)
                        rlines = binary_mask_to_yolo_line(recon_mask, RUBIKS_CLASS_ID)
                        (rdir / f"{stem}.txt").write_text(
                            "\n".join(rlines) + ("\n" if rlines else ""))
                        ov2 = rgb.copy()
                        ov2[recon_mask > 0] = (
                            0.5 * ov2[recon_mask > 0] + np.array([255, 120, 40])
                        ).astype(np.uint8)
                        ovp = out_dir / "model" / "recon_overlays" / f"{stem}.png"
                        ovp.parent.mkdir(parents=True, exist_ok=True)
                        iio.imwrite(ovp, ov2)
                        recon_overlay_paths.append(ovp)

                    frames_meta.append({
                        "stem": stem, "split": "train", "round": round_i,
                        "view_idx": vi, "face_up": face, "recon_iou": iou,
                        "camera_domain": "desk_hand_camera_moving",
                    })

                    # 同一物体/机械臂状态下，从冻结的固定前置相机补充部署域样本。
                    # 标签来自仿真分割并在 manifest 中明确披露。
                    frgb, _fdepth, fseg, fK, fE = _capture_camera_rgbd_seg(
                        session.env, "front_camera")
                    flines, fcounts, fmask = _complete_front_labels(
                        base, fseg, robot_ids
                    )
                    if flines and fmask is not None:
                        fmeta = {
                            "K": fK.tolist(), "E": fE.tolist(),
                            "camera_domain": "desk_front_camera_fixed_calibration",
                            "camera_pose_changed": False,
                            "label_source": "simulation_gt",
                            "split": "train",
                            "object_pose": camera_meta["object_pose"],
                            "paired_wrist_stem": stem,
                        }
                        fstem = save_sample(
                            frgb, flines, fmeta, prefix="front_"
                        )
                        frames_meta.append({
                            "stem": fstem, "split": "train", "round": round_i,
                            "view_idx": vi, "face_up": face,
                            "camera_domain": "desk_front_camera_fixed_calibration",
                            "label_source": "simulation_gt",
                        })
                        front_train_n += 1
                        for cname, count in fcounts.items():
                            front_class_instances[cname] += count
                    valid += 1
                    view_ok = True
                    store.update(valid_frames=valid, discarded_frames=discarded,
                                 wall_s=_wall())
                    round_info["frames_ok"] += 1
                    if iou is not None:
                        recon_ious.append(iou)
                        ce = center_error_px(recon_mask, gt_mask) if recon_mask is not None else None
                        if ce is not None:
                            center_errs.append(ce)

                if view_ok:
                    round_info["views_ok"] += 1
                    views_done += 1
                    new_live = fuse_point_clouds(view_live_clouds)
                    accum_cloud = merge_and_publish_live_cloud(
                        store,
                        accum_cloud,
                        new_live,
                        planned_views=views,
                        completed_view_indices=range(vi + 1),
                        target=target,
                        views_done=views_done,
                        views_total=views_total,
                        preview_rgb=last_preview_rgb,
                        preview_mask=last_preview_mask,
                    )

            # 轮内融合 + 隐藏面消除反标（若影子仍可用）
            fused = fuse_point_clouds(round_clouds)
            ply_path = out_dir / "model" / f"fused_points_round{round_i}.ply"
            write_ply_xyz(ply_path, fused)
            png = out_dir / "model" / f"turntable_round{round_i}.png"
            gif = out_dir / "model" / f"turntable_round{round_i}.gif"
            render_turntable_views(fused, png, gif)
            # UI 保留逐有效视点累计的真实点云；不再用轮末静态转台图覆盖。

            if (not shadow_abandoned and fused is not None and len(fused) > 32
                    and volume is not None):
                # 对本轮已存帧用融合模型重投影，覆盖 recon_labels_raw
                for fm in frames_meta:
                    if (fm.get("round") != round_i or fm.get("split") != "train"
                            or fm.get("camera_domain") != "desk_hand_camera_moving"):
                        continue
                    cam_p = out_dir / "cameras" / f"{fm['stem']}.json"
                    if not cam_p.exists():
                        continue
                    cam = json.loads(cam_p.read_text())
                    K2 = np.asarray(cam["K"], dtype=np.float64)
                    E2 = np.asarray(cam["E"], dtype=np.float64)
                    img_p = out_dir / "images" / f"{fm['stem']}.png"
                    if not img_p.exists():
                        continue
                    im = iio.imread(img_p)
                    h, w = im.shape[:2]
                    proj = project_points_hidden_surface(fused, K2, E2, (h, w))
                    rdir = out_dir / "model" / "recon_labels_raw"
                    rdir.mkdir(parents=True, exist_ok=True)
                    (rdir / f"{fm['stem']}.txt").write_text(
                        "\n".join(binary_mask_to_yolo_line(
                            proj, RUBIKS_CLASS_ID)) + "\n")

            round_info["volume"] = volume.to_dict() if volume else None
            round_info["fused_points"] = int(len(fused))
            round_info["mean_iou"] = (
                float(np.mean(round_frame_ious)) if round_frame_ious else None)
            rounds_meta.append(round_info)

            # 翻面（最后一轮后不再翻）
            if round_i < cfg.n_flip_rounds:
                store.update(message=f"翻面 {round_i + 1}/{cfg.n_flip_rounds}",
                             wall_s=_wall())
                if _cancelled():
                    raise SkillCancelled()
                flip_res = _flip_object(session, cfg.object_id)
                round_info["flip"] = flip_res
                if flip_res.get("message") == "cancelled":
                    raise SkillCancelled()
                # 翻面后重估朝上
                actor = base.objects[cfg.object_id]
                face_set.add(face_up_index(actor.pose.sp.q))
                store.update(faces_seen=sorted(face_set))
                t_hand_tcp = _hand_to_tcp(base)

            if valid >= cfg.target_valid:
                break

        # Holdout：同场景继续采独立评估帧（加大视点扰动）。
        # 旧实现每帧 env.reset(seed) → 臂回默认位再 IK 对准，末段观感很差；
        # 评估多样性改由视点扰动承担，不再整场复位。
        store.update(message="采集 holdout（同场景续拍）", wall_s=_wall())
        holdout_n = 0
        t_hand_tcp = _hand_to_tcp(base)
        for hi in range(cfg.holdout_frames * 3):  # 允许 IK 失败重试
            if holdout_n >= cfg.holdout_frames:
                break
            if _cancelled() or _wall() > cfg.max_wall_s:
                raise SkillCancelled()
            actor = base.objects[cfg.object_id]
            target = np.asarray(actor.pose.sp.p, dtype=np.float64)
            target[2] = max(float(target[2]), 0.03)
            az, el, dist = SAFE_WRIST_VIEWS[hi % len(SAFE_WRIST_VIEWS)]
            # 比训练环拍更大扰动，拉开 holdout 视角分布
            az, el, dist = perturb_view(
                az, el, dist, rng, daz=14.0, delv=10.0, dd=0.05)
            eye, tgt = viewpoint_eye_target(target, az, el, dist)
            if not _ik_to_lookat(session, eye, tgt, t_hand_tcp):
                continue
            session.settle(4)
            rgb, depth_m, seg, K, E = _capture_hand_rgbd_seg(session.env)
            tid = _target_seg_id(base, cfg.object_id)
            if tid is None:
                store.update(wrist_rgb=rgb)
                continue
            gt_mask = exclude_robot_from_mask(seg, tid, robot_ids)
            try:
                preview = render_wrist_rgb_target_glow(
                    rgb, gt_mask, size=LIVE_CLOUD_PREVIEW_SIZE)
                store.update(wrist_rgb=rgb, cloud_preview=preview)
            except Exception:  # noqa: BLE001
                store.update(wrist_rgb=rgb)
            lines = binary_mask_to_yolo_line(gt_mask, RUBIKS_CLASS_ID)
            if not lines:
                continue
            view_id = cfg.holdout_seeds_base + hi
            cam = {
                "K": K.tolist(), "E": E.tolist(),
                "split": "holdout",
                "seed": view_id,  # 兼容旧字段；现为视点序号而非 env.reset seed
                "holdout_placement": "continuous_no_reset",
                "view": {"azim": az, "elev": el, "dist": dist, "holdout_idx": hi},
                "object_pose": {
                    "p": [float(x) for x in actor.pose.sp.p],
                    "q": [float(x) for x in actor.pose.sp.q],
                },
            }
            stem = save_sample(rgb, lines, cam, holdout=True, prefix="wrist_")
            frames_meta.append({
                "stem": stem, "split": "holdout", "seed": view_id,
                "holdout_placement": "continuous_no_reset",
                "camera_domain": "desk_hand_camera_moving",
            })

            frgb, _fdepth, fseg, fK, fE = _capture_camera_rgbd_seg(
                session.env, "front_camera")
            flines, fcounts, fmask = _complete_front_labels(base, fseg, robot_ids)
            if flines and fmask is not None:
                fcam = {
                    "K": fK.tolist(), "E": fE.tolist(),
                    "split": "holdout", "seed": view_id,
                    "holdout_placement": "continuous_no_reset",
                    "camera_domain": "desk_front_camera_fixed_calibration",
                    "camera_pose_changed": False,
                    "label_source": "simulation_gt",
                    "object_pose": cam["object_pose"],
                    "paired_wrist_stem": stem,
                }
                fstem = save_sample(
                    frgb, flines, fcam, holdout=True, prefix="front_"
                )
                frames_meta.append({
                    "stem": fstem, "split": "holdout", "seed": view_id,
                    "holdout_placement": "continuous_no_reset",
                    "camera_domain": "desk_front_camera_fixed_calibration",
                    "label_source": "simulation_gt",
                })
                front_holdout_n += 1
                for cname, count in fcounts.items():
                    front_class_instances[cname] += count
            holdout_n += 1
            store.update(holdout_frames=holdout_n, wall_s=_wall())
            face_set.add(face_up_index(actor.pose.sp.q))

        # 质量门 → 训练标签来源
        ok_gate, gate_stats = quality_gate_recon(recon_ious)
        if shadow_abandoned:
            ok_gate = False
            gate_stats["abandoned"] = True
            gate_stats["abandon_reason"] = shadow_reason
        training_label_source = "reconstruction" if ok_gate else "simulation_gt"
        fallback = None if ok_gate else "simulation_gt"

        if ok_gate:
            # 用 recon_labels_raw 覆盖 train labels
            raw = out_dir / "model" / "recon_labels_raw"
            for fm in frames_meta:
                if fm.get("split") != "train":
                    continue
                src = raw / f"{fm['stem']}.txt"
                dst = out_dir / "labels" / f"{fm['stem']}.txt"
                if src.exists():
                    dst.write_text(src.read_text())
            use_recon_labels = True
        else:
            use_recon_labels = False

        # 展品
        if recon_overlay_paths:
            step = max(1, len(recon_overlay_paths) // 12)
            contact_sheet(recon_overlay_paths[::step][:12],
                          out_dir / "model" / "recon_mask_contact.jpg", cols=4)
        if overlay_paths:
            step = max(1, len(overlay_paths) // 12)
            contact_sheet(overlay_paths[::step][:12],
                          out_dir / "contact_sheet.jpg", cols=4)
        if recon_ious:
            plot_iou_histogram(recon_ious, out_dir / "model" / "iou_hist.png")

        write_data_yaml(out_dir, class_names=ENROLL_CLASS_NAMES)
        # holdout 独立 yaml 指针
        (out_dir / "holdout" / "README.txt").write_text(
            "Independent holdout split; do not mix into train without TRAIN-LITE rules.\n"
        )

        manifest = {
            "slug": slug,
            "display_name": display_name,
            "object_id": cfg.object_id,
            "valid_frames": valid,
            "discarded_frames": discarded,
            "holdout_frames": holdout_n,
            "front_train_frames": front_train_n,
            "front_holdout_frames": front_holdout_n,
            "faces_seen": sorted(face_set),
            "n_faces": len(face_set),
            "training_label_source": training_label_source,
            "fallback": fallback,
            "recon_quality": gate_stats,
            "center_error_px_mean": (
                float(np.mean(center_errs)) if center_errs else None),
            "wall_clock_s": _wall(),
            "rounds": rounds_meta,
            "shadow_abandoned": shadow_abandoned,
            "shadow_reason": shadow_reason,
            "camera_domain": "mixed_wrist_and_fixed_front",
            "camera_domains": [
                "desk_hand_camera_moving",
                "desk_front_camera_fixed_calibration",
            ],
            "front_camera_fixed": True,
            "front_labels_complete": True,
            "label_schema": "final_6_class_v2",
            "front_class_instances": front_class_instances,
            "label_sources": {
                "wrist": training_label_source,
                "front": "simulation_gt",
            },
            "previous_dataset_backup": str(backup_dir) if backup_dir else None,
            "notes": (
                "GT masks exclude robot/gripper seg ids. "
                "OVD boxes never enter training labels."
            ),
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False))
        (out_dir / "frames.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in frames_meta) + "\n")
        (out_dir / "rounds.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in rounds_meta) + "\n")

        # 收尾回安全位
        _safe_home(session)
        session.capture_frame()

        ok = (valid >= cfg.min_valid and holdout_n >= cfg.holdout_frames)
        msg = (f"采集完成：有效 {valid}，holdout {holdout_n}，"
               f"面 {len(face_set)}，标签={training_label_source}")
        if len(face_set) < 4:
            msg += f"（面覆盖 {len(face_set)}<4，已如实记录）"
        store.update(
            state="done" if ok else "done",
            message=msg,
            valid_frames=valid,
            holdout_frames=holdout_n,
            faces_seen=sorted(face_set),
            training_label_source=training_label_source,
            recon_iou_mean=gate_stats.get("mean"),
            wall_s=_wall(),
            error="" if ok else f"指标未完全达标 valid={valid} holdout={holdout_n}",
        )
        return {
            "ok": ok,
            "manifest": manifest,
            "dataset_dir": str(out_dir),
            "use_recon_labels": use_recon_labels,
        }

    except SkillCancelled:
        store.update(state="cancelling", message="取消中：安全放回…", wall_s=_wall())
        _safe_home(session)
        session.recording = False
        session.capture_frame()
        store.update(state="cancelled", message="已取消并安全放回", wall_s=_wall())
        return {"ok": False, "cancelled": True, "dataset_dir": str(out_dir)}
    except Exception as e:  # noqa: BLE001
        store.update(state="failed", error=repr(e), message=f"采集失败: {e}",
                     wall_s=_wall())
        try:
            _safe_home(session)
            session.recording = False
            session.capture_frame()
        except Exception:  # noqa: BLE001
            pass
        return {"ok": False, "error": repr(e), "dataset_dir": str(out_dir)}
