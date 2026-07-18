"""YOLO-seg 检测后端（P4）：模型掩码 → 复用 rgbd 反投影/顶面质心管线。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from lingxi.perception.dataset import CLASS_NAMES
from lingxi.perception.rgbd import (
    HALF_HEIGHT_M,
    MIN_PIXELS,
    PerceptionFrame,
    capture_rgbd,
    detection_from_mask,
)

# 类名 → (color, shape)，与 catalog OBJECT_META 一致（associate 按 color+shape 匹配）
CLASS_NAME_TO_ATTR: dict[str, tuple[str | None, str]] = {
    "red_cube": ("red", "cube"),
    "blue_cube": ("blue", "cube"),
    "red_cylinder": ("red", "cylinder"),
    "cup": ("green", "cylinder"),
    "banana": ("yellow", "banana"),
    "soup_can": (None, "can"),
    "marker": (None, "marker"),
}

# z 半高（米）；red_cylinder 由立/躺判别动态决定
CLASS_HALF_HEIGHT: dict[str, float] = {
    "red_cube": 0.02,
    "blue_cube": 0.02,
    "cup": 0.0325,
    "banana": 0.019,
    "soup_can": 0.0515,
    "marker": 0.010,
}

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "artifacts/models/desk_v1/best.pt"
)
CONF_THRESH = 0.4


class ModelLoadError(Exception):
    """权重缺失或加载失败。"""


class ModelDetector:
    """YOLO11s-seg 检测器；懒加载，仅在机器人线程 capture/detect 时调用。"""

    def __init__(self, env, camera_name: str = "front_camera",
                 classify_shape: bool = False,
                 model_path: Path | str | None = None,
                 conf: float = CONF_THRESH):
        self.env = env
        self.camera_name = camera_name
        self.classify_shape = classify_shape
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.conf = conf
        self._model = None
        self._load_error: str | None = None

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
        except Exception as e:  # noqa: BLE001 - 加载失败由上层降级
            self._load_error = repr(e)
            raise ModelLoadError(self._load_error) from e

    def capture(self) -> PerceptionFrame:
        rgb, depth_m, E, K = capture_rgbd(self.env, self.camera_name)
        frame = PerceptionFrame(rgb=rgb, depth_m=depth_m)
        frame.detections = self.detect(rgb, depth_m, E, K)
        return frame

    def detect(self, rgb: np.ndarray, depth_m: np.ndarray,
               E: np.ndarray, K: np.ndarray) -> list:
        self._ensure_model()
        # ultralytics predict 须 BGR（handoff 已知问题）
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        results = self._model.predict(bgr, conf=self.conf, verbose=False, device=0)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []
        r = results[0]
        h, w = rgb.shape[:2]
        out = []
        for i in range(len(r.boxes)):
            cls_id = int(r.boxes.cls[i].cpu().numpy())
            if cls_id < 0 or cls_id >= len(CLASS_NAMES):
                continue
            cname = CLASS_NAMES[cls_id]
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
                classify_shape=self.classify_shape and cname == "red_cylinder",
                min_pixels=MIN_PIXELS)
            if det is not None:
                out.append(det)
        return out
