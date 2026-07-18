"""感知场景图：接口与真值 WorldModel 完全相同，位置来自 RGBD 感知。

- 位置：RGBD 检测（HSV 或 YOLO-seg + 深度反投影，见 rgbd / model_detector）
- 身份：同色（+形状）与真值最近邻关联（v1；v2 换逐帧跟踪后脱离真值）
- 夹爪状态：机器人本体感知（is_grasping）——真实机器人也知道自己的手
- 兜底：某对象未被检测到（被抓/遮挡/场外）→ 该对象回退真值位置（记日志）；
  整帧取流失败 → 全部回退真值，只在首次播报
- 后端：backend="model" 失败（权重/加载/连续 3 帧零检出）自动降级 HSV

线程约束：snapshot()/positions() 触发渲染取流，只能在机器人线程调用
（编排器已保证：监控线程在跑时主线程读带锁缓存）。
"""

from __future__ import annotations

import threading

import numpy as np

from lingxi.perception.model_detector import ModelDetector, ModelLoadError
from lingxi.perception.rgbd import RGBDPerceptor, annotate, associate, depth_colormap
from lingxi.scene.world_model import OBJECT_META, WorldModel

ZERO_DETECT_FALLBACK = 3


class PerceivedWorldModel(WorldModel):
    def __init__(self, env, backend: str = "hsv", classify_shape: bool = False,
                 logger=None, model_path=None):
        super().__init__(env)
        self.logger = logger
        self._requested_backend = backend
        self._active_backend = backend
        self._zero_detect_streak = 0
        self._capture_failed_once = False
        self._viz_lock = threading.Lock()
        self._viz: np.ndarray | None = None
        self._last_fallback_count = 0
        self._hsv = RGBDPerceptor(env, classify_shape=classify_shape)
        self._model: ModelDetector | None = None
        if backend == "model":
            self._model = ModelDetector(env, classify_shape=classify_shape,
                                        model_path=model_path)
            try:
                self._model._ensure_model()
            except ModelLoadError as e:
                self._degrade_to_hsv("model_load_failed", error=str(e))

    def _degrade_to_hsv(self, reason: str, **extra):
        if self._active_backend == "hsv":
            return
        self._active_backend = "hsv"
        self._zero_detect_streak = 0
        if self.logger:
            self.logger.log("perception", reason, backend="hsv", **extra)

    def _perceptor(self):
        if self._active_backend == "model" and self._model is not None:
            return self._model
        return self._hsv

    def _source_label(self) -> str:
        # cv2.putText 无中文字形（中文会渲染成问号）——面板一律英文
        return "YOLO model" if self._active_backend == "model" else "HSV"

    def _viz_header(self) -> str:
        label = self._source_label()
        if self._last_fallback_count:
            return f"{label} | GT-fallback: {self._last_fallback_count}"
        return label

    def positions(self) -> dict[str, np.ndarray]:
        truth = super().positions()
        perceptor = self._perceptor()
        try:
            frame = perceptor.capture()
        except Exception as e:  # noqa: BLE001 - 取流/推理失败
            if self._active_backend == "model":
                self._degrade_to_hsv("model_capture_failed", error=repr(e))
                try:
                    frame = self._hsv.capture()
                except Exception as e2:  # noqa: BLE001
                    if not self._capture_failed_once:
                        self._capture_failed_once = True
                        if self.logger:
                            self.logger.log("perception", "capture_failed", error=repr(e2))
                    return truth
            else:
                if not self._capture_failed_once:
                    self._capture_failed_once = True
                    if self.logger:
                        self.logger.log("perception", "capture_failed", error=repr(e))
                return truth

        if self._active_backend == "model" and len(frame.detections) == 0:
            self._zero_detect_streak += 1
            if self._zero_detect_streak >= ZERO_DETECT_FALLBACK:
                self._degrade_to_hsv("zero_detect_streak",
                                     streak=self._zero_detect_streak)
                frame = self._hsv.capture()
        elif self._active_backend == "model":
            self._zero_detect_streak = 0

        pickable_truth = {oid: p for oid, p in truth.items()
                          if "pickable" in OBJECT_META.get(oid, {}).get("affordances", [])}
        assigned = associate(frame.detections, pickable_truth, OBJECT_META)
        out = dict(truth)
        misses = []
        for oid in pickable_truth:
            det = assigned.get(oid)
            if det is not None:
                out[oid] = det.position
            else:
                misses.append(oid)
        self._last_fallback_count = len(misses)
        if misses and self.logger:
            self.logger.log("perception", "fallback", objects=misses,
                            backend=self._source_label())
        with self._viz_lock:
            from lingxi.perception.rgbd import annotate_depth
            self._viz = np.concatenate(
                [annotate(frame, assigned, header=self._viz_header()),
                 annotate_depth(depth_colormap(frame.depth_m), frame, assigned)],
                axis=1)
        return out

    def viz_frame(self) -> np.ndarray | None:
        """UI 传感器面板：左=标注 RGB，右=深度伪彩（横排，与主画面等高）。"""
        with self._viz_lock:
            return None if self._viz is None else self._viz.copy()
