"""感知场景图：接口与真值 WorldModel 完全相同，位置来自 RGBD 感知。

- 位置：检测 → 卡尔曼跟踪 → track 绑定 → 各对象位置（v2，无真值关联）
- 身份：桌面按 (color,shape) 直接绑定；流水线按入料顺序绑定（spawn_events）
- 夹爪状态：机器人本体感知（is_grasping）——被抓对象用真值位置，track 挂起
- 兜底：某对象无 track（被抓/遮挡/场外）→ 该对象回退真值位置（记日志）；
  整帧取流失败 → 全部回退真值，只在首次播报
- 后端：backend="model" 失败（权重/加载/连续 3 帧零检出）自动降级 HSV

线程约束：snapshot()/positions() 触发渲染取流，只能在机器人线程调用
（编排器已保证：监控线程在跑时主线程读带锁缓存）。
"""

from __future__ import annotations

import threading

import numpy as np

from lingxi.perception.binding import TrackBinding, pickable_ids_for_scene
from lingxi.perception.model_detector import ModelDetector, ModelLoadError
from lingxi.perception.rgbd import Detection, RGBDPerceptor, annotate, depth_colormap
from lingxi.perception.tracker import MultiObjectTracker
from lingxi.scene.world_model import OBJECT_META, WorldModel

ZERO_DETECT_FALLBACK = 3


class PerceivedWorldModel(WorldModel):
    def __init__(self, env, backend: str = "hsv", classify_shape: bool = False,
                 scene_key: str = "desk", logger=None, model_path=None):
        super().__init__(env)
        self.logger = logger
        self.scene_key = scene_key
        self._requested_backend = backend
        self._active_backend = backend
        self._zero_detect_streak = 0
        self._capture_failed_once = False
        self._viz_lock = threading.Lock()
        self._viz: np.ndarray | None = None
        self._last_fallback_count = 0
        self._tracker = MultiObjectTracker(allow_multi=(scene_key == "conveyor"))
        self._binding = TrackBinding(scene_key=scene_key)
        self._hsv = RGBDPerceptor(env, classify_shape=classify_shape)
        self._model: ModelDetector | None = None
        if backend == "model":
            self._model = ModelDetector(env, classify_shape=classify_shape,
                                        model_path=model_path)
            try:
                self._model._ensure_model()
            except ModelLoadError as e:
                self._degrade_to_hsv("model_load_failed", error=str(e))

    def reset(self):
        """场景 reset/switch 时清空跟踪与绑定状态。"""
        self._tracker.reset()
        self._binding.reset()
        self._zero_detect_streak = 0
        self._last_fallback_count = 0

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

    def _conveyor_signals(self) -> tuple[list[tuple[int, str]], set[str]]:
        base = self.env
        if hasattr(base, "spawn_events"):
            return base.spawn_events(), base.recycled_parts()
        return [], set()

    def _drop_grasped_track(self, grasped: str):
        """被抓对象改用真值位置；移除其 track，释放后由检测重新 spawn。"""
        self._binding.suspend(grasped)
        if self.scene_key == "conveyor":
            tid = self._binding.conveyor._obj_to_track.pop(grasped, None)
            if tid is not None:
                self._binding.conveyor._track_to_obj.pop(tid, None)
                self._tracker.drop_track(tid)
        else:
            meta = OBJECT_META.get(grasped, {})
            self._tracker.drop_category(meta.get("color"), meta.get("shape", "cube"))

    def positions(self) -> dict[str, np.ndarray]:
        truth = super().positions()
        grasped = self.grasped_id()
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

        pickable = [oid for oid in pickable_ids_for_scene(self.scene_key)
                    if oid in self.env.objects]
        if grasped:
            self._drop_grasped_track(grasped)

        tracks = self._tracker.update(frame.detections)
        spawn_events, recycled = self._conveyor_signals()
        bound = self._binding.apply(
            tracks, spawn_events=spawn_events, recycled=recycled,
            grasped=grasped, meta=OBJECT_META)

        out = dict(truth)
        assigned: dict[str, Detection] = {}
        misses = []
        for oid in pickable:
            if oid == grasped:
                out[oid] = truth[oid]
                if bound.get(oid) and bound[oid].detection:
                    assigned[oid] = bound[oid].detection
                continue
            tr = bound.get(oid)
            if tr is not None:
                out[oid] = tr.position
                det = tr.detection or Detection(
                    color=tr.color, position=tr.position, shape=tr.shape)
                assigned[oid] = det
            else:
                out[oid] = truth[oid]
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
