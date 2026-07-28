"""感知场景图：接口与真值 WorldModel 完全相同，位置来自 RGBD 感知。

- 位置：检测 → 卡尔曼跟踪 → track 绑定 → 各对象位置（v2，无真值关联）
- 身份：桌面按 (color,shape) 直接绑定；流水线按入料顺序绑定（spawn_events）
- 夹爪状态：机器人本体感知（is_grasping）——被抓对象用真值位置，track 挂起
- 兜底：某对象无 track（被抓/遮挡/场外）→ 该对象回退真值位置（记日志）；
  整帧取流失败 → 全部回退真值，只在首次播报
- 后端：backend="model" 失败（权重/加载/连续 3 帧零检出）直接真值兜底（HSV 已退役）

线程约束：snapshot()/positions() 触发渲染取流，只能在机器人线程调用
（编排器已保证：监控线程在跑时主线程读带锁缓存）。
"""

from __future__ import annotations

import threading
import time

import numpy as np

from lingxi.perception.binding import TrackBinding, perceptible_ids_for_scene
from lingxi.perception.model_detector import ModelDetector, ModelLoadError
from lingxi.perception.rgbd import Detection, RGBDPerceptor, annotate, depth_colormap
from lingxi.perception.tracker import (
    MultiObjectTracker,
    dedup_radius_for_queue_gap,
    deduplicate_detections,
)
from lingxi.scene.world_model import OBJECT_META, WorldModel

ZERO_DETECT_FALLBACK = 3
# 相同 miss 集合不刷屏：集合变化立即记；否则每 N 次感知周期最多记一次
FALLBACK_LOG_EVERY = 30
FOV_MARGIN_PX = 4.0


def point_in_camera_fov(position: np.ndarray, extrinsic: np.ndarray,
                        intrinsic: np.ndarray, image_shape: tuple[int, int],
                        margin_px: float = FOV_MARGIN_PX) -> bool:
    """纯几何判断世界系点中心是否落在相机画幅内；不依赖模型输出。"""
    point = np.asarray(position, dtype=np.float64)
    E = np.asarray(extrinsic, dtype=np.float64)
    K = np.asarray(intrinsic, dtype=np.float64)
    camera = E[:3, :3] @ point + E[:3, 3]
    if camera[2] <= 1e-6:
        return False
    pixel = K @ camera
    u, v = pixel[0] / pixel[2], pixel[1] / pixel[2]
    height, width = image_shape
    margin = float(margin_px)
    return bool(-margin <= u < width + margin and -margin <= v < height + margin)


def classify_unbound_kind(*, n_raw: int, n_tracks: int, n_bound: int) -> str:
    """为 object_unbound 打确定性子类标签（仅基于本条计数器）。"""
    if n_raw > n_tracks or n_bound < n_tracks:
        return "detection_gap"
    if n_bound == n_tracks:
        return "identity_underdetermined"
    # 防御性分支：计数器异常时偏向更保守的告警类。
    return "detection_gap"


class PerceivedWorldModel(WorldModel):
    def __init__(self, env, backend: str = "hsv", classify_shape: bool = False,
                 scene_key: str = "desk", logger=None, model_path=None,
                 class_names=None):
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
        self._last_out_of_fov_count = 0
        self._last_fallback_set: frozenset[str] = frozenset()
        self._fallback_log_cooldown = 0
        layout = getattr(self.env, "layout", None)
        ghost_radius = (dedup_radius_for_queue_gap(float(layout.queue_gap))
                        if scene_key == "conveyor" and layout is not None else None)
        self._tracker = MultiObjectTracker(
            allow_multi=(scene_key == "conveyor"), ghost_y_radius=ghost_radius)
        self._binding = TrackBinding(scene_key=scene_key)
        self._hsv = RGBDPerceptor(env, classify_shape=classify_shape)  # 仅离线/显式调试
        self._model: ModelDetector | None = None
        self.last_low_conf: list[Detection] = []
        # raw boxes → track → binding → fallback 证据（抓到≠感知成功）
        self.last_pipeline_evidence: dict = {}
        self.last_stage_timing_ms: dict[str, float] = {}
        self._placed_at_tick: dict[str, int] = {}
        self._last_truth_positions: dict[str, np.ndarray] = {}
        # 仅本次服务中通过训练质量门并激活的 guest；服务重启后重新为空。
        self.learned_guest_ids: set[str] = set()
        if backend == "model":
            self._model = ModelDetector(env, classify_shape=classify_shape,
                                        model_path=model_path,
                                        class_names=class_names)
            try:
                self._model._ensure_model()
            except ModelLoadError as e:
                self._degrade_to_truth("model_load_failed", error=str(e))
        elif backend == "hsv":
            # 兼容旧配置；运行时仍可用，但不作 model 失败降级目标
            pass

    def reset(self):
        """场景 reset/switch 时清空跟踪与绑定状态。"""
        self._tracker.reset()
        self._binding.reset()
        self._zero_detect_streak = 0
        self._last_fallback_count = 0
        self._last_out_of_fov_count = 0
        self._last_fallback_set = frozenset()
        self._fallback_log_cooldown = 0
        self.last_low_conf = []
        self.last_pipeline_evidence = {}
        self.last_stage_timing_ms = {}
        self._placed_at_tick = {}
        self._last_truth_positions = {}

    def replace_model(self, model_path, class_names) -> None:
        """所有者线程：先完整加载新检测器，成功后再原子替换旧引用。

        UI/训练线程不得调用；加载失败时旧模型保持不变。
        """
        if self._requested_backend != "model":
            raise RuntimeError("当前感知后端不是 model，拒绝切换训练权重")
        old = self._model
        camera_name = getattr(old, "camera_name", "front_camera")
        conf = getattr(old, "conf", 0.4)
        replacement = ModelDetector(
            self.env,
            camera_name=camera_name,
            classify_shape=False,
            model_path=model_path,
            conf=conf,
            class_names=list(class_names),
        )
        replacement._ensure_model()
        self._model = replacement
        self._active_backend = "model"
        self.reset()

    def set_learned_guest_ids(self, object_ids) -> None:
        """所有者线程登记已学习客座，使其进入感知绑定与场景快照。"""
        self.learned_guest_ids = {str(x) for x in (object_ids or ()) if x}

    def _degrade_to_truth(self, reason: str, **extra):
        if self._active_backend == "truth":
            return
        self._active_backend = "truth"
        self._zero_detect_streak = 0
        if self.logger:
            self.logger.log(
                "perception", "fallback", backend="groundtruth",
                reason=reason, **extra)

    def _perceptor(self):
        if self._active_backend == "model" and self._model is not None:
            return self._model
        if self._active_backend == "hsv":
            return self._hsv
        return None

    def _source_label(self) -> str:
        if self._active_backend == "model":
            return "YOLO model"
        if self._active_backend == "hsv":
            return "HSV"
        return "groundtruth"

    def _viz_header(self) -> str:
        label = self._source_label()
        if self._last_fallback_count:
            label += f" | GT-fallback: {self._last_fallback_count}"
        if self._last_out_of_fov_count:
            label += f" | FOV-skip: {self._last_out_of_fov_count}"
        return label

    def _conveyor_signals(self) -> tuple[list[tuple[int, str]], set[str]]:
        base = self.env
        if hasattr(base, "spawn_events"):
            return base.spawn_events(), base.recycled_parts()
        return [], set()

    def mark_placed(self, object_id: str):
        """机器人自身动作回执：记录放置 tick，下一次入场事件后自动失效。"""
        if self.scene_key == "conveyor":
            self._placed_at_tick[object_id] = int(getattr(self.env, "_tick", 0))

    def standing_detection_decision(self, object_query, *, exclude: set[str] | None = None):
        """流水线常驻规则的检测直驱决策。

        检测提供抓取几何；最近实体解析只把检测落到 6cm 内的仿真实体上，
        供记账与动作后验使用。真实世界里“看到的那个就是抓的那个”，仿真则
        必须显式解析 actor。身份绑定 PID 仅保留作遥测，不参与这条决策路径。
        """
        if self.scene_key != "conveyor" or self._active_backend != "model":
            return None
        layout = getattr(self.env, "layout", None)
        if layout is None:
            return None
        excluded = set(exclude or ())

        def query_matches(shape: str, meta: dict | None = None) -> bool:
            meta = meta or {}
            return bool(
                (not object_query.shape or shape == object_query.shape)
                and (not object_query.category
                     or meta.get("category", shape) == object_query.category)
                and (not object_query.color or meta.get("color") == object_query.color)
            )

        candidates = []
        for det in self.last_pipeline_evidence.get("tracker_input_detections", []):
            pos = det.get("position", [])
            if len(pos) != 3 or not query_matches(det.get("shape", "")):
                continue
            if abs(float(pos[1]) - float(layout.station_y)) >= 0.12:
                continue
            if abs(float(pos[0]) - float(layout.belt_x_center)) > (
                    float(layout.belt_x_half) + 0.04):
                continue
            candidates.append(det)
        if not candidates:
            return None
        detection = max(candidates, key=lambda det: float(det.get("confidence", 0.0)))
        detected_position = np.asarray(detection["position"], dtype=np.float64)
        off_scene = self._off_scene_parts()
        pid_candidates = []
        for pid, truth_pos in self._last_truth_positions.items():
            meta = OBJECT_META.get(pid, {})
            if (pid in excluded or pid in off_scene
                    or "pickable" not in meta.get("affordances", [])
                    or not query_matches(meta.get("shape", ""), meta)):
                continue
            pid_candidates.append((
                float(np.linalg.norm(np.asarray(truth_pos) - detected_position)),
                pid, np.asarray(truth_pos, dtype=np.float64),
            ))
        if not pid_candidates:
            return None
        error_m, object_id, truth_position = min(pid_candidates, key=lambda item: item[0])
        if error_m > 0.06:
            return None
        return {
            "frame_ts": self.last_pipeline_evidence.get("ts"),
            "perception_source": "model",
            "object_id": object_id,
            "detected_shape": detection.get("shape"),
            "confidence": float(detection.get("confidence", 0.0)),
            "detected_position": [float(v) for v in detected_position],
            "gt_position": [float(v) for v in truth_position],
            "position_error_cm": error_m * 100.0,
        }

    def _off_scene_parts(self) -> set[str]:
        """park / recycled 场外对象：可用真值占位，但不计感知 miss。"""
        base = self.env
        if hasattr(base, "off_scene_parts"):
            return set(base.off_scene_parts())
        if hasattr(base, "recycled_parts"):
            return set(base.recycled_parts())
        return set()

    def _drop_grasped_track(self, grasped: str):
        """被抓对象改用真值位置；桌面按类别丢弃旧 track。"""
        if self.scene_key != "conveyor":
            meta = OBJECT_META.get(grasped, {})
            self._tracker.drop_category(meta.get("color"), meta.get("shape", "cube"))

    def _should_log_fallback(self, miss_set: frozenset[str]) -> bool:
        if miss_set != self._last_fallback_set:
            self._last_fallback_set = miss_set
            self._fallback_log_cooldown = FALLBACK_LOG_EVERY
            return True
        if self._fallback_log_cooldown <= 0:
            self._fallback_log_cooldown = FALLBACK_LOG_EVERY
            return True
        self._fallback_log_cooldown -= 1
        return False

    def positions(self) -> dict[str, np.ndarray]:
        self.last_stage_timing_ms = {}
        world_t0 = time.perf_counter()
        truth = super().positions()
        self._last_truth_positions = {
            oid: np.asarray(pos, dtype=np.float64).copy() for oid, pos in truth.items()}
        grasped = self.grasped_id()
        perceptor = self._perceptor()
        self.last_stage_timing_ms["world_model_update"] = (
            time.perf_counter() - world_t0) * 1000.0
        if perceptor is None:
            self.last_low_conf = []
            self.last_pipeline_evidence = {
                "raw_detections": [], "tracks": [], "bound": [],
                "fallback_misses": [], "off_scene_skipped": [],
                "out_of_fov_skipped": [],
                "grasped": grasped, "perception_ok": None,
            }
            return truth
        try:
            frame = perceptor.capture()
        except Exception as e:  # noqa: BLE001 - 取流/推理失败
            if self._active_backend == "model":
                self._degrade_to_truth("model_capture_failed", error=repr(e))
                return truth
            if not self._capture_failed_once:
                self._capture_failed_once = True
                if self.logger:
                    self.logger.log("perception", "capture_failed", error=repr(e))
            return truth

        # 注意：零检出不降级——空场景（如零件尚在入场途中、桌面已清空）是合法
        # 状态，非模型失效。误把它当失效会在流水线启动时永久降级真值、冻结
        # 感知面板（2026-07-19 实测踩过）。真正的失效只有加载失败（__init__ 处理）
        # 与推理异常（上方 try/except），零检出让其正常流过：tracker 空更新 coast、
        # viz 照常用当前帧重建。
        if self._model is not None and self._active_backend == "model":
            self.last_low_conf = list(getattr(self._model, "last_low_conf", []))
        else:
            self.last_low_conf = []

        scene_t0 = time.perf_counter()
        perceptible = [oid for oid in perceptible_ids_for_scene(self.scene_key)
                       if oid in self.env.objects]
        for oid in sorted(getattr(self, "learned_guest_ids", set())):
            if oid in self.env.objects and oid not in perceptible:
                perceptible.append(oid)
        off_scene = self._off_scene_parts() if self.scene_key == "conveyor" else set()
        if grasped:
            self._drop_grasped_track(grasped)
        scene_update_ms = (time.perf_counter() - scene_t0) * 1000.0

        raw_dets = list(frame.detections)
        layout = getattr(self.env, "layout", None)
        dedup_t0 = time.perf_counter()
        if self.scene_key == "conveyor":
            dedup_radius = dedup_radius_for_queue_gap(
                float(getattr(layout, "queue_gap", 0.16)))
            tracker_dets, dedup_removed = deduplicate_detections(
                raw_dets, dedup_radius)
        else:
            dedup_radius = None
            tracker_dets, dedup_removed = raw_dets, []
        self.last_stage_timing_ms["deduplication"] = (
            time.perf_counter() - dedup_t0) * 1000.0
        tracks = self._tracker.update(tracker_dets)
        spawn_events, recycled = self._conveyor_signals()
        bound = self._binding.apply(
            tracks, spawn_events=spawn_events, recycled=recycled,
            grasped=grasped, meta=OBJECT_META,
            placed_at=self._placed_at_tick,
            current_tick=int(getattr(self.env, "_tick", 0)),
            spawn_y=float(getattr(layout, "spawn_y", -1.35)),
            belt_step=float(getattr(self.env, "belt_step", 0.0009)),
            queue_gap=float(getattr(layout, "queue_gap", 0.16)))

        fov_t0 = time.perf_counter()
        camera_geometry = None
        if self.scene_key == "conveyor":
            try:
                sensor = self.env.scene.sensors["front_camera"]
                E = sensor.camera.get_extrinsic_matrix()
                K = sensor.camera.get_intrinsic_matrix()
                E = np.asarray(E[0].cpu() if hasattr(E, "cpu") else E[0], dtype=np.float64)
                K = np.asarray(K[0].cpu() if hasattr(K, "cpu") else K[0], dtype=np.float64)
                camera_geometry = (E, K, frame.rgb.shape[:2])
            except (AttributeError, KeyError, IndexError, TypeError):
                # 取不到几何时保守计 miss，绝不借模型无检出洗掉漏检。
                camera_geometry = None
        fov_geometry_ms = (time.perf_counter() - fov_t0) * 1000.0

        out = dict(truth)
        assigned: dict[str, Detection] = {}
        misses: list[str] = []
        skipped_off_scene: list[str] = []
        skipped_out_of_fov: list[str] = []
        point_fov_ms = 0.0
        loop_t0 = time.perf_counter()
        for oid in perceptible:
            if oid == grasped:
                # 夹爪真值占位 ≠ 感知检出成功；不计入 miss，也不计入 perception_ok
                out[oid] = truth[oid]
                if bound.get(oid) and bound[oid].detection:
                    assigned[oid] = bound[oid].detection
                continue
            if oid in off_scene:
                out[oid] = truth[oid]
                skipped_off_scene.append(oid)
                continue
            point_fov_t0 = time.perf_counter()
            in_fov = (camera_geometry is None
                      or point_in_camera_fov(truth[oid], *camera_geometry))
            point_elapsed_ms = (time.perf_counter() - point_fov_t0) * 1000.0
            point_fov_ms += point_elapsed_ms
            fov_geometry_ms += point_elapsed_ms
            if not in_fov:
                out[oid] = truth[oid]
                skipped_out_of_fov.append(oid)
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
        loop_ms = (time.perf_counter() - loop_t0) * 1000.0
        scene_update_ms += max(0.0, loop_ms - point_fov_ms)
        self.last_stage_timing_ms["fov_geometry"] = fov_geometry_ms
        self.last_stage_timing_ms["world_model_update"] += scene_update_ms

        miss_set = frozenset(misses)
        self._last_fallback_count = len(misses)
        self._last_out_of_fov_count = len(skipped_out_of_fov)
        if misses and self.logger and self._should_log_fallback(miss_set):
            n_raw = len(raw_dets)
            n_tracker_input = len(tracker_dets)
            n_tracks = len(tracks)
            n_bound = len(bound)
            self.logger.log(
                "perception", "object_unbound", objects=sorted(misses),
                unbound_kind=classify_unbound_kind(
                    n_raw=n_raw, n_tracks=n_tracks, n_bound=n_bound),
                backend=self._source_label(),
                off_scene_skipped=sorted(skipped_off_scene),
                out_of_fov_skipped=sorted(skipped_out_of_fov),
                n_raw=n_raw, n_tracker_input=n_tracker_input,
                n_tracks=n_tracks, n_bound=n_bound,
            )
        elif not misses:
            self._last_fallback_set = frozenset()
            self._fallback_log_cooldown = 0

        evidence_t0 = time.perf_counter()
        self.last_pipeline_evidence = {
            "ts": time.time(),
            "raw_detections": [
                {"color": d.color, "shape": d.shape,
                 "position": [float(x) for x in d.position],
                 "confidence": float(getattr(d, "confidence", 0.0) or 0.0)}
                for d in raw_dets
            ],
            "tracker_input_detections": [
                {"color": d.color, "shape": d.shape,
                 "position": [float(x) for x in d.position],
                 "confidence": float(getattr(d, "confidence", 0.0) or 0.0)}
                for d in tracker_dets
            ],
            "dedup_removed": [
                {"color": d.color, "shape": d.shape,
                 "position": [float(x) for x in d.position],
                 "confidence": float(getattr(d, "confidence", 0.0) or 0.0)}
                for d in dedup_removed
            ],
            "dedup_radius": dedup_radius,
            "tracks": [
                {"track_id": t.track_id, "color": t.color, "shape": t.shape,
                 "coasting": bool(t.coasting),
                 "position": [float(x) for x in t.position]}
                for t in tracks
            ],
            "bound": sorted(bound.keys()),
            "fallback_misses": sorted(misses),
            "off_scene_skipped": sorted(skipped_off_scene),
            "out_of_fov_skipped": sorted(skipped_out_of_fov),
            "binding": dict(getattr(self._binding.conveyor, "last_evidence", {}))
            if self.scene_key == "conveyor" else {},
            "grasped": grasped,
            # 抓到物体不能把 miss 算成感知成功
            "perception_ok": len(misses) == 0,
        }
        self.last_stage_timing_ms["evidence_record"] = (
            time.perf_counter() - evidence_t0) * 1000.0
        visualization_t0 = time.perf_counter()
        with self._viz_lock:
            from lingxi.perception.rgbd import annotate_depth
            from lingxi.scene.catalog import (
                detection_display_label,
                display_names_for_ids,
            )
            name_by_oid = display_names_for_ids(list(assigned.keys()))
            id_of = {id(det): oid for oid, det in assigned.items()}
            viz_tags = {
                id(d): detection_display_label(
                    d.shape, getattr(d, "confidence", 1.0),
                    bound_oid=id_of.get(id(d)),
                    name_by_oid=name_by_oid,
                    detector_class=getattr(d, "class_name", None))
                for d in frame.detections
            }
            self._viz = np.concatenate(
                [annotate(frame, assigned, header=self._viz_header(),
                          tags=viz_tags),
                 annotate_depth(depth_colormap(frame.depth_m), frame, assigned,
                                tags=viz_tags)],
                axis=1)
        self.last_stage_timing_ms["visualization"] = (
            time.perf_counter() - visualization_t0) * 1000.0
        return out

    def viz_frame(self) -> np.ndarray | None:
        """UI 传感器面板：左=标注 RGB，右=深度伪彩（横排，与主画面等高）。"""
        with self._viz_lock:
            return None if self._viz is None else self._viz.copy()
