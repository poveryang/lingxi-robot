"""RGBD 感知管线 v1（零训练，阶段 G）。

流程：手动取流 front_camera（env 为 obs_mode="none"，深度按需 capture，不拖累仿真）
→ HSV 颜色分割 → 连通域 → 掩码点云（内参反投影 + 外参变换到世界系）
→ 顶面带（z 最高 8mm 内的点）质心定位：xy 取顶面质心、z 取 z_max 减半高——
  对正置盒体精确，避免"表面点当中心"的系统偏差
→ 形状判别（桌面场景）：顶面带世界系 xy 长宽比（躺置圆柱 6×4cm vs 方块 4×4cm）。

身份关联（v1 说明）：检测只给"哪里有个什么颜色的东西"，身份（part_red_01 vs 02）
由同色候选与真值位置最近邻关联——定位完全来自感知，关联借助真值；
v2 升级为逐帧跟踪（卡尔曼）后即可脱离真值关联。

线程约束：capture/detect 必须在机器人线程调用（与渲染同约束）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# HSV 分割阈值（OpenCV H∈[0,180)）；场景为纯色物体，阈值宽松即可
HSV_RANGES: dict[str, list[tuple]] = {
    "red": [((0, 120, 70), (8, 255, 255)), ((172, 120, 70), (180, 255, 255))],
    "blue": [((100, 120, 70), (130, 255, 255))],
    "yellow": [((20, 120, 70), (35, 255, 255))],
    "green": [((40, 120, 70), (85, 255, 255))],
}
MIN_PIXELS = 50          # 连通域最小像素（滤噪）
TOP_BAND_M = 0.008       # 顶面带厚度（米）
HALF_HEIGHT_M = 0.02     # 方块半高 = 躺置圆柱半径
CYL_STAND_HALF_M = 0.03  # 立置圆柱半高（desk CYL_HALF_LEN）
CYL_ASPECT = 1.25        # 顶面带 xy 长宽比 > 此值 → 躺置圆柱（3:2 矩形）
FILL_CUBE = 0.88         # 顶面 4mm 网格占空比 < 此值 → 立置圆柱（圆≈0.79，方≈1.0）


@dataclass
class Detection:
    color: str | None
    position: np.ndarray            # 世界系中心估计 (3,)
    shape: str = "cube"
    pixels: int = 0
    bbox: tuple = (0, 0, 0, 0)      # 像素 (x, y, w, h)，标注/UI 用
    confidence: float = 1.0         # 模型置信度；HSV 默认为 1
    class_name: str | None = None   # YOLO 类名（如 gelatin_box）；展示优先于 shape


@dataclass
class PerceptionFrame:
    rgb: np.ndarray                 # (H,W,3) uint8
    depth_m: np.ndarray             # (H,W) float32 米
    detections: list[Detection] = field(default_factory=list)


def world_points_from_mask(depth_m: np.ndarray, K: np.ndarray, E: np.ndarray,
                           mask: np.ndarray, min_depth: float = 0.05) -> np.ndarray:
    """二值/uint8 掩码 + 深度 → 世界系点云 (N,3)。无效深度剔除。"""
    m = (mask > 0) & (depth_m > min_depth)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return np.empty((0, 3), dtype=np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    z = depth_m[ys, xs]
    pc = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], axis=1)
    R, t = E[:3, :3], E[:3, 3]
    return (pc - t) @ R


MAX_OBJ_TOP_M = 0.12   # 场景内物体最高点上限；掩码蹭到机械臂时截断异物像素
                        # （实测：苹果在悬停夹爪下方，掩码含臂像素致 z 虚高 167mm）


def center_from_world_points(pw: np.ndarray, half: float,
                             classify_shape: bool = False) -> tuple[np.ndarray, str, float]:
    """顶面带质心定位。返回 (center, shape, half_used)。"""
    below = pw[pw[:, 2] <= MAX_OBJ_TOP_M]
    if len(below) >= 8:
        pw = below
    z_max = pw[:, 2].max()
    top = pw[pw[:, 2] >= z_max - TOP_BAND_M]
    shape, used_half = "cube", half
    if classify_shape and len(top) >= 12:
        ext = top[:, :2].max(axis=0) - top[:, :2].min(axis=0)
        ratio = max(ext) / max(min(ext), 1e-6)
        cells = {tuple(c) for c in np.floor(top[:, :2] / 0.004).astype(int)}
        grid = ((int(np.ceil(ext[0] / 0.004)) + 1)
                * (int(np.ceil(ext[1] / 0.004)) + 1))
        fill = len(cells) / max(grid, 1)
        if ratio > CYL_ASPECT:
            shape, used_half = "cylinder", HALF_HEIGHT_M
        elif fill < FILL_CUBE:
            shape, used_half = "cylinder", CYL_STAND_HALF_M
    center = np.array([top[:, 0].mean(), top[:, 1].mean(), z_max - used_half])
    return center, shape, used_half


def detection_from_mask(mask: np.ndarray, depth_m: np.ndarray, K: np.ndarray, E: np.ndarray,
                        color: str | None, *, shape: str = "cube", half: float = HALF_HEIGHT_M,
                        classify_shape: bool = False,
                        min_pixels: int = MIN_PIXELS) -> Detection | None:
    """单掩码 → Detection（反投影 + 顶面质心 + 可选形状判别）。"""
    ys, xs = np.nonzero(mask > 0)
    if len(xs) < min_pixels:
        return None
    pw = world_points_from_mask(depth_m, K, E, mask)
    if len(pw) == 0:
        return None
    center, det_shape, _ = center_from_world_points(
        pw, half, classify_shape=classify_shape and shape == "cylinder")
    if not classify_shape or shape != "cylinder":
        det_shape = shape
    x, y, w, h = cv2.boundingRect(np.column_stack([xs, ys]).astype(np.int32))
    return Detection(color=color, position=center, shape=det_shape, pixels=len(xs),
                     bbox=(int(x), int(y), int(w), int(h)))


def capture_rgbd(env, camera_name: str = "front_camera"
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """取 front_camera RGB+深度+外参+内参（机器人线程）。"""
    base = env.unwrapped
    sensor = base.scene.sensors[camera_name]
    base.scene.update_render()
    sensor.capture()
    obs = sensor.get_obs(rgb=True, depth=True, position=False, segmentation=False)
    def to_np(t):
        return np.asarray(t[0].cpu() if hasattr(t, "cpu") else t[0])

    rgb = to_np(obs["rgb"]).astype(np.uint8)
    depth_m = to_np(obs["depth"]).squeeze(-1).astype(np.float32) / 1000.0
    E = sensor.camera.get_extrinsic_matrix()
    E = np.asarray(E[0].cpu() if hasattr(E, "cpu") else E[0], dtype=np.float64)
    K = sensor.camera.get_intrinsic_matrix()
    K = np.asarray(K[0].cpu() if hasattr(K, "cpu") else K[0], dtype=np.float64)
    return rgb, depth_m, E, K


class RGBDPerceptor:
    def __init__(self, env, camera_name: str = "front_camera",
                 classify_shape: bool = False):
        self.env = env
        self.camera_name = camera_name
        self.classify_shape = classify_shape
        base = env.unwrapped
        self.base = base
        self.sensor = base.scene.sensors[camera_name]
        K = self.sensor.camera.get_intrinsic_matrix()
        self.K = np.asarray(K[0].cpu() if hasattr(K, "cpu") else K[0], dtype=np.float64)

    # ---------------- 取流（机器人线程） ----------------
    def capture(self) -> PerceptionFrame:
        rgb, depth_m, E, K = capture_rgbd(self.env, self.camera_name)
        frame = PerceptionFrame(rgb=rgb, depth_m=depth_m)
        frame.detections = self._detect(rgb, depth_m, E, K)
        return frame

    # ---------------- 检测 ----------------
    def _detect(self, rgb, depth_m, E, K) -> list[Detection]:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        out: list[Detection] = []
        for color, ranges in HSV_RANGES.items():
            mask = np.zeros(hsv.shape[:2], np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            mask &= (depth_m > 0.05).astype(np.uint8) * 255
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < MIN_PIXELS:
                    continue
                comp = (labels == i).astype(np.uint8) * 255
                det = detection_from_mask(
                    comp, depth_m, K, E, color,
                    classify_shape=self.classify_shape)
                if det is not None:
                    out.append(det)
        return out


def associate(detections: list[Detection], truth: dict[str, np.ndarray],
              meta: dict[str, dict], max_dist: float = 0.08) -> dict[str, Detection]:
    """同色（+形状）候选与真值位置贪心最近邻关联 → {object_id: Detection}。

    .. deprecated::
        感知 v2 身份由 tracker+binding 提供；本函数仅保留给评估脚本
        ``scripts/perception_report.py`` 做 HSV 基线对照，不参与运行时感知路径。
    """
    assigned: dict[str, Detection] = {}
    used: set[int] = set()
    pairs = []
    for oid, pos in truth.items():
        m = meta.get(oid, {})
        for j, d in enumerate(detections):
            if d.color != m.get("color"):
                continue
            if m.get("shape") and d.shape != m["shape"]:
                continue
            dist = float(np.linalg.norm(d.position[:2] - np.asarray(pos)[:2]))
            if dist <= max_dist:
                pairs.append((dist, oid, j))
    for dist, oid, j in sorted(pairs):
        if oid in assigned or j in used:
            continue
        assigned[oid] = detections[j]
        used.add(j)
    return assigned


_UI_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)
_ui_font_cache: dict[int, object] = {}


def _ui_font(size: int):
    """懒加载中文字体（RGBD 面板）；失败则返回 None 走英文 ASCII 回退。"""
    cached = _ui_font_cache.get(size)
    if cached is not None or size in _ui_font_cache:
        return _ui_font_cache.get(size)
    try:
        from PIL import ImageFont
    except ImportError:
        _ui_font_cache[size] = None
        return None
    for path in _UI_FONT_CANDIDATES:
        try:
            font = ImageFont.truetype(path, size=size)
            _ui_font_cache[size] = font
            return font
        except (OSError, ValueError):
            continue
    _ui_font_cache[size] = None
    return None


def put_text_ui(img: np.ndarray, text: str, org: tuple[int, int],
                *, font_scale: float = 0.45, color=(0, 255, 0),
                thickness: int = 1, outline: tuple | None = None) -> None:
    """UI 标注文字：含非 ASCII 时用 Pillow 中文字体；否则 cv2。"""
    if not text:
        return
    needs_cjk = any(ord(c) > 127 for c in text)
    font = _ui_font(max(12, int(round(16 * font_scale / 0.45)))) if needs_cjk else None
    if font is None:
        if outline is not None:
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        outline, max(thickness + 2, 3), cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    color, thickness, cv2.LINE_AA)
        return
    from PIL import Image, ImageDraw
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    x, y = int(org[0]), int(org[1])
    # PIL 原点在字形左上；cv2 近似基线——上移使观感接近原 putText
    y_top = max(0, y - int(font.size * 0.85))
    if outline is not None:
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (1, 1), (-1, 1), (1, -1)):
            draw.text((x + dx, y_top + dy), text, font=font, fill=outline)
    draw.text((x, y_top), text, font=font, fill=tuple(int(c) for c in color))
    img[:] = np.asarray(pil)


def _default_det_tag(det: Detection, bound_oid: str | None) -> str:
    """无 tags 覆盖时的人可读标签（仍禁止直接暴露下划线内部 ID）。"""
    from lingxi.scene.catalog import detection_display_label
    return detection_display_label(
        det.shape, getattr(det, "confidence", 1.0), bound_oid=bound_oid,
        detector_class=getattr(det, "class_name", None))


def annotate(frame: PerceptionFrame,
             labels: dict[str, Detection] | None = None,
             header: str | None = None,
             tags: dict[int, str] | None = None) -> np.ndarray:
    """RGB + 检测框叠加（UI/报告用）。

    labels: {object_id: Detection} 反查绑定；
    tags: {id(det): 展示文案} 优先（中文/低置信门由调用方经 catalog 生成）。
    conf<0.90：框与文字黄色；≥0.90：原绿色。
    """
    from lingxi.scene.catalog import (
        DETECTION_DISPLAY_CONF,
        DETECTION_HIGH_CONF_COLOR,
        DETECTION_LOW_CONF_COLOR,
    )
    img = frame.rgb.copy()
    if header:
        put_text_ui(img, header, (8, 22), font_scale=0.55,
                    color=(255, 220, 0), thickness=2)
    id_of = {}
    if labels:
        id_of = {id(det): oid for oid, det in labels.items()}
    for d in frame.detections:
        x, y, w, h = d.bbox
        conf = float(getattr(d, "confidence", 1.0) or 1.0)
        color = (DETECTION_LOW_CONF_COLOR if conf < DETECTION_DISPLAY_CONF
                 else DETECTION_HIGH_CONF_COLOR)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        # RGB 侧只标检测身份，空间坐标显示在深度图侧（annotate_depth）
        if tags is not None and id(d) in tags:
            tag = tags[id(d)]
        else:
            tag = _default_det_tag(d, id_of.get(id(d)))
        put_text_ui(img, tag, (x, max(12, y - 6)), font_scale=0.45,
                    color=color, thickness=1)
    return img


def annotate_depth(depth_img: np.ndarray, frame: PerceptionFrame,
                   labels: dict[str, Detection] | None = None,
                   tags: dict[int, str] | None = None) -> np.ndarray:
    """深度伪彩图 + 世界系坐标叠加：每个检测标人可读名与 (x,y,z) 米。
    白字黑描边保证在伪彩背景上可读。"""
    img = depth_img.copy()
    id_of = {id(det): oid for oid, det in (labels or {}).items()}
    for d in frame.detections:
        x, y, w, h = d.bbox
        cx, cy = x + w // 2, y + h // 2
        p = d.position
        if tags is not None and id(d) in tags:
            tag = tags[id(d)]
        else:
            tag = _default_det_tag(d, id_of.get(id(d)))
        lines = (tag, f"({p[0]:+.3f},{p[1]:+.3f},{p[2]:.3f})m")
        for i, text in enumerate(lines):
            org = (max(2, cx - 55), max(14, cy - 6 + i * 15))
            put_text_ui(img, text, org, font_scale=0.42,
                        color=(255, 255, 255), thickness=1,
                        outline=(0, 0, 0))
        cv2.circle(img, (cx, cy), 3, (255, 255, 255), -1)
    return img


def depth_colormap(depth_m: np.ndarray, max_m: float = 2.5) -> np.ndarray:
    """深度伪彩图（UI 展示）。"""
    d = np.clip(depth_m / max_m, 0, 1)
    return cv2.applyColorMap((255 - d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
