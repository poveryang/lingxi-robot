"""感知场景图：接口与真值 WorldModel 完全相同，位置来自 RGBD 感知。

- 位置：RGBD 检测（HSV 分割 + 深度反投影，见 [[rgbd]] 模块）
- 身份：同色（+形状）与真值最近邻关联（v1；v2 换逐帧跟踪后脱离真值）
- 夹爪状态：机器人本体感知（is_grasping）——真实机器人也知道自己的手
- 兜底：某对象未被检测到（被抓/遮挡/场外）→ 该对象回退真值位置（记日志）；
  整帧取流失败 → 全部回退真值，只在首次播报

线程约束：snapshot()/positions() 触发渲染取流，只能在机器人线程调用
（编排器已保证：监控线程在跑时主线程读带锁缓存）。
"""

from __future__ import annotations

import threading

import numpy as np

from lingxi.perception.rgbd import RGBDPerceptor, annotate, associate, depth_colormap
from lingxi.scene.world_model import OBJECT_META, WorldModel


class PerceivedWorldModel(WorldModel):
    def __init__(self, env, classify_shape: bool = False, logger=None):
        super().__init__(env)
        self.perceptor = RGBDPerceptor(env, classify_shape=classify_shape)
        self.logger = logger
        self._capture_failed_once = False
        self._viz_lock = threading.Lock()
        self._viz: np.ndarray | None = None   # 标注 RGB + 深度伪彩（UI 面板）

    def positions(self) -> dict[str, np.ndarray]:
        truth = super().positions()
        try:
            frame = self.perceptor.capture()
        except Exception as e:  # noqa: BLE001 - 取流失败整帧回退真值
            if not self._capture_failed_once:
                self._capture_failed_once = True
                if self.logger:
                    self.logger.log("perception", "capture_failed", error=repr(e))
            return truth
        pickable_truth = {oid: p for oid, p in truth.items()
                          if "pickable" in OBJECT_META.get(oid, {}).get("affordances", [])}
        assigned = associate(frame.detections, pickable_truth, OBJECT_META)
        out = dict(truth)   # 容器等非检测对象保持真值
        misses = []
        for oid in pickable_truth:
            det = assigned.get(oid)
            if det is not None:
                out[oid] = det.position
            else:
                misses.append(oid)   # 被抓/遮挡/场外 → 真值兜底
        if misses and self.logger:
            self.logger.log("perception", "fallback", objects=misses)
        with self._viz_lock:
            self._viz = np.concatenate(
                [annotate(frame, assigned), depth_colormap(frame.depth_m)], axis=1)
        return out

    def viz_frame(self) -> np.ndarray | None:
        """UI 传感器面板：左=标注 RGB，右=深度伪彩（横排，与主画面等高）。"""
        with self._viz_lock:
            return None if self._viz is None else self._viz.copy()
