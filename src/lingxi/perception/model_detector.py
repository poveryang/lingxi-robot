"""YOLO-seg 检测后端：模型掩码 → 复用 rgbd 反投影/顶面质心管线。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from lingxi.perception.dataset import CLASS_NAMES
from lingxi.perception.rgbd import (
    HALF_HEIGHT_M,
    MIN_PIXELS,
    Detection,
    PerceptionFrame,
    capture_rgbd,
    detection_from_mask,
)

CLASS_NAME_TO_ATTR: dict[str, tuple[str | None, str]] = {
    "gelatin_box": ("red", "box"),
    "banana": ("yellow", "banana"),
    "apple": ("red", "apple"),
    "potted_meat_can": (None, "can"),
    "plate": (None, "plate"),
    "padlock": (None, "padlock"),
    "foam_brick": (None, "foam_brick"),
    "clamp": (None, "clamp"),
    "rubiks": (None, "rubiks"),
}

CLASS_HALF_HEIGHT: dict[str, float] = {
    "gelatin_box": 0.016,
    "banana": 0.019,
    "apple": 0.036,
    "potted_meat_can": 0.041813795,
    "plate": 0.01466962,
    "padlock": 0.025,
    "foam_brick": 0.022,
    "clamp": 0.015,
    "rubiks": 0.029,
}

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "artifacts/models/desk_v4/best.pt"
)
# 执行用高置信；问询用低置信带
CONF_EXEC = 0.4
CONF_LOW_MIN = 0.12
# 低阈值（为低置信问询保留低分框）会让大量候选涌入 NMS，实测触发
# "NMS time limit 2.05s exceeded"。场景至多 7 个对象，30 已远超所需，
# 用 max_det 封顶把 NMS 规模钉死。
MAX_DET = 30


class ModelLoadError(Exception):
    """权重缺失或加载失败。"""


class ModelDetector:
    def __init__(self, env, camera_name: str = "front_camera",
                 classify_shape: bool = False,
                 model_path: Path | str | None = None,
                 conf: float = CONF_EXEC,
                 class_names: list[str] | None = None):
        self.env = env
        self.camera_name = camera_name
        self.classify_shape = classify_shape
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.conf = conf
        self.class_names = class_names or list(CLASS_NAMES)
        self._model = None
        self._load_error: str | None = None
        self.last_low_conf: list[Detection] = []

    @property
    def load_failed(self) -> bool:
        return self._load_error is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _ensure_model(self):
        if self._model is not None:
            return
        if not self.model_path.is_file():
            self._load_error = f"权重缺失: {self.model_path}"
            raise ModelLoadError(self._load_error)
        try:
            from ultralytics import YOLO
            self._model = YOLO(str(self.model_path))
        except Exception as e:  # noqa: BLE001
            self._load_error = repr(e)
            raise ModelLoadError(self._load_error) from e

    def capture(self) -> PerceptionFrame:
        rgb, depth_m, E, K = capture_rgbd(self.env, self.camera_name)
        frame = PerceptionFrame(rgb=rgb, depth_m=depth_m)
        high, low = self.detect_split(rgb, depth_m, E, K)
        frame.detections = high
        self.last_low_conf = low
        return frame

    def detect_split(self, rgb, depth_m, E, K) -> tuple[list[Detection], list[Detection]]:
        """返回 (高置信执行用, 低置信问询用)。"""
        self._ensure_model()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        results = self._model.predict(bgr, conf=CONF_LOW_MIN, verbose=False,
                                      device=0, max_det=MAX_DET)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return [], []
        r = results[0]
        h, w = rgb.shape[:2]
        high, low = [], []
        for i in range(len(r.boxes)):
            conf = float(r.boxes.conf[i].cpu().numpy())
            cls_id = int(r.boxes.cls[i].cpu().numpy())
            names = self.class_names
            if cls_id < 0 or cls_id >= len(names):
                continue
            cname = names[cls_id]
            if cname not in CLASS_NAME_TO_ATTR:
                continue
            color, shape = CLASS_NAME_TO_ATTR[cname]
            half = CLASS_HALF_HEIGHT.get(cname, HALF_HEIGHT_M)
            if r.masks is None:
                continue
            mask_small = r.masks.data[i].cpu().numpy()
            mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
            mask_u8 = (mask > 0.5).astype(np.uint8) * 255
            det = detection_from_mask(
                mask_u8, depth_m, K, E, color,
                shape=shape, half=half,
                classify_shape=False,
                min_pixels=MIN_PIXELS)
            if det is None:
                continue
            det.confidence = conf
            det.class_name = cname
            if conf >= self.conf:
                high.append(det)
            elif conf >= CONF_LOW_MIN:
                low.append(det)
        return high, low

    def detect(self, rgb, depth_m, E, K) -> list:
        high, low = self.detect_split(rgb, depth_m, E, K)
        self.last_low_conf = low
        return high
