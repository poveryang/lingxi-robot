"""RobotSession：可步进的机器人执行会话。

与官方 PandaArmMotionPlanningSolver 的关键区别：
- 规划一律 dry_run 拿到轨迹，由本类逐步执行，每个 sim 步之间是控制点
  （检查暂停/取消），而不是把整条轨迹阻塞式跑完；
- 每步抓取渲染帧进缓冲，任务粒度落盘 mp4（长会话不依赖 RecordEpisode）。
"""

from __future__ import annotations

import contextlib
import io
import threading
import time
from collections import deque
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any, Optional
from uuid import uuid4

import cv2
import numpy as np
import sapien

from mani_skill.examples.motionplanning.panda.motionplanner import (
    PandaArmMotionPlanningSolver,
)
from mani_skill.utils.structs.pose import to_sapien_pose

from lingxi.scene.pose_journal import PoseJournal
from lingxi.scene.world_model import WorldModel
from lingxi.skills.base import ControlHandle
from lingxi.video import (
    DELIVERY_FPS,
    RECORDING_ENCODE_QUEUE_MAX,
    RECORDING_JPEG_QUALITY,
    RECORDING_MAX_BYTES,
    RECORDING_MAX_FRAMES,
)

OPEN, CLOSED = 1, -1

# mplib plan_screw 默认 qpos_step=0.1：近工作空间边缘会走出数百～上千航点，
# 观感极慢（package 场景 OK/NG 盒角实测 screw n≈340–800）。先粗后细。
# 0.25 过粗时流水线持物易抖落；0.15 兼顾速度与稳定性。
_SCREW_QPOS_STEPS = (0.15, 0.12, 0.10)
# 单段轨迹航点软上限；超出则优先换策略 / 降采样，避免单次 place_in 三千步。
_MAX_TRAJ_WAYPOINTS = 220


class JpegFrameBuffer:
    """异步 JPEG 环形缓冲；机器人线程只做有界、非阻塞入队。"""

    def __init__(self, *, max_frames: int = RECORDING_MAX_FRAMES,
                 max_bytes: int = RECORDING_MAX_BYTES,
                 quality: int = RECORDING_JPEG_QUALITY,
                 queue_max: int = RECORDING_ENCODE_QUEUE_MAX):
        if max_frames <= 0 or max_bytes <= 0:
            raise ValueError("recording buffer limits must be positive")
        self.max_frames = max_frames
        self.max_bytes = max_bytes
        self.quality = quality
        self._frames: deque[bytes] = deque()
        self._lock = threading.Lock()
        self._pending: Queue[np.ndarray] = Queue(maxsize=queue_max)
        self._encode_error: Exception | None = None
        self.total_bytes = 0
        self.dropped_frames = 0
        self.evicted_frames = 0
        self._worker = threading.Thread(
            target=self._encode_loop, name="lingxi-video-jpeg", daemon=True)
        self._worker.start()

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)

    def __bool__(self) -> bool:
        return len(self) > 0

    def append(self, frame: np.ndarray) -> None:
        if self._encode_error is not None:
            raise RuntimeError("JPEG recording worker failed") from self._encode_error
        try:
            self._pending.put_nowait(frame)
        except Full:
            with self._lock:
                self.dropped_frames += 1

    def _encode_loop(self) -> None:
        while True:
            try:
                frame = self._pending.get(timeout=1.0)
            except Empty:
                continue
            try:
                ok, encoded = cv2.imencode(
                    ".jpg", frame,
                    [cv2.IMWRITE_JPEG_QUALITY, self.quality],
                )
                if not ok:
                    raise RuntimeError("JPEG recording frame encode failed")
                payload = encoded.tobytes()
                with self._lock:
                    if len(payload) > self.max_bytes:
                        self.dropped_frames += 1
                        continue
                    while self._frames and (
                        len(self._frames) >= self.max_frames
                        or self.total_bytes + len(payload) > self.max_bytes
                    ):
                        self.total_bytes -= len(self._frames.popleft())
                        self.evicted_frames += 1
                    self._frames.append(payload)
                    self.total_bytes += len(payload)
            except Exception as exc:  # noqa: BLE001 - 转交所有者线程显式失败
                self._encode_error = exc
            finally:
                self._pending.task_done()

    def wait_pending(self) -> None:
        self._pending.join()
        if self._encode_error is not None:
            raise RuntimeError("JPEG recording worker failed") from self._encode_error

    def clear(self) -> None:
        self.wait_pending()
        with self._lock:
            self._frames.clear()
            self.total_bytes = 0
            self.dropped_frames = 0
            self.evicted_frames = 0

    def decoded_frames(self):
        """逐帧解码，flush 时不会重新形成 raw 帧列表。"""
        self.wait_pending()
        with self._lock:
            payloads = list(self._frames)
        for payload in payloads:
            frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError("JPEG recording frame decode failed")
            yield frame


class RobotSession:
    def __init__(self, env, capture_every: int = 2):
        self.env = env
        self.base_env = env.unwrapped
        self.planner = PandaArmMotionPlanningSolver(
            env,
            debug=False,
            vis=False,
            base_pose=self.base_env.agent.robot.pose,
            visualize_target_grasp_pose=False,
            print_env_info=False,
        )
        self.world = WorldModel(env)
        self.pose_journal = PoseJournal()
        self.control = ControlHandle()
        self.gripper_state = OPEN
        self.capture_every = capture_every
        # 任务视频帧缓冲。**只在 recording 期间累积**：帧仅供任务视频使用，
        # UI 实时画面读的是单帧 last_frame。常开监控（流水线）会不停步进，
        # 若无差别累积则无人清理 → 实测 128GB OOM 打崩整机（2026-07-19/20 各一次）。
        # JPEG 压缩缓冲以帧数和总字节双重封顶；不保留 raw 历史帧。
        self.recording = False
        # external_recording=True 时，由交付录制器跨多个真实任务统一收口；
        # 编排器不得在每个子任务边界清空或 flush。
        self.external_recording = False
        self._recording_lock = threading.Lock()
        self._recording_next_capture_at = 0.0
        self._recording_interval_s = 1 / DELIVERY_FPS
        self.frames = JpegFrameBuffer()
        self.total_steps = 0
        # 步间监听器（编排器挂载快照刷新等；在机器人线程内调用，可安全读 env）
        self.step_listeners: list = []
        # 运动规划监听器：每次 plan 结束回调 dict（method/n_waypoints/ms/ok…）
        self.motion_listeners: list = []
        # 故障注入队列（失败恢复演示用，如 "grasp_miss"）
        self.fault_queue: list[str] = []
        # UI 只读 latest-frame：短锁交换引用，永不在 UI 线程 render。
        # scene_generation 在切场景/重置时递增，防止旧帧串场。
        self._frame_lock = threading.Lock()
        self.last_frame: Optional[np.ndarray] = None
        self.last_wrist_frame: Optional[np.ndarray] = None
        self.last_front_rgbd_preview: Optional[np.ndarray] = None
        # 腕部帧与 scene_generation 绑定；generation 被外部直接改写时仍可防串场。
        self._wrist_frame_generation: int = -1
        self._front_preview_generation: int = -1
        self.scene_generation: int = 0

    def inject_fault(self, name: str):
        self.fault_queue.append(name)

    def consume_fault(self, name: str) -> bool:
        if name in self.fault_queue:
            self.fault_queue.remove(name)
            return True
        return False

    # ---------------- 底层步进 ----------------
    def _step(self, action: np.ndarray):
        self.control.checkpoint()
        self.env.step(action)
        self.total_steps += 1
        if self.total_steps % self.capture_every == 0:
            self.capture_frame()
        for fn in self.step_listeners:
            fn()

    def bump_scene_generation(self) -> int:
        """切场景/重置时调用：作废旧帧，返回新 generation。仅所有者线程。"""
        with self._frame_lock:
            self.scene_generation += 1
            self.last_frame = None
            self.last_wrist_frame = None
            self.last_front_rgbd_preview = None
            self._wrist_frame_generation = -1
            self._front_preview_generation = -1
            return self.scene_generation

    def capture_frame(self):
        """渲染并发布 latest-frame。仅机器人所有者线程调用（锁外 render）。"""
        frame = self.env.render()
        if hasattr(frame, "cpu"):
            frame = frame.cpu().numpy()
        frame = frame[0] if frame.ndim == 4 else frame
        # 腕部 RGB-D 预览：与主画面同代发布；无检测/分割叠加。
        from lingxi.perception.enrollment import capture_hand_rgbd_preview
        wrist = capture_hand_rgbd_preview(self.env)
        try:
            front_preview = capture_hand_rgbd_preview(self.env, camera_name="front_camera")
        except Exception:  # noqa: BLE001 - 缺失/桩相机能力时降级为空，不影响主链路
            front_preview = None
        if self._recording_due(time.monotonic()):
            self.frames.append(frame)
        with self._frame_lock:
            self.last_frame = frame
            self.last_wrist_frame = wrist
            self.last_front_rgbd_preview = front_preview
            self._wrist_frame_generation = self.scene_generation
            self._front_preview_generation = self.scene_generation
            # generation 与 frame 同锁发布，避免 TOCTOU

    def _recording_due(self, now: float) -> bool:
        """按成片 fps 采样，仿真步进再快也不会把录像加速或挤掉早期任务。"""
        with self._recording_lock:
            if not self.recording or now < self._recording_next_capture_at:
                return False
            self._recording_next_capture_at = now + self._recording_interval_s
            return True

    def start_recording(self, *, external: bool = False) -> None:
        """开始一段新录像；external=True 允许跨多个编排任务连续录制。"""
        with self._recording_lock:
            self.recording = False
        self.frames.clear()
        with self._recording_lock:
            self.external_recording = external
            self._recording_next_capture_at = 0.0
            self.recording = True

    def stop_recording(self) -> None:
        with self._recording_lock:
            self.recording = False
            self.external_recording = False
        self.frames.wait_pending()

    def get_frame_view(self) -> tuple[Optional[np.ndarray], int]:
        """任意线程只读：原子返回 (frame, scene_generation)，不触发 render。"""
        with self._frame_lock:
            return self.last_frame, self.scene_generation

    def get_wrist_frame_view(self) -> tuple[Optional[np.ndarray], int]:
        """任意线程只读：原子返回 (腕部 RGB-D 竖图, generation)，不触发 env。"""
        with self._frame_lock:
            if (
                self.last_wrist_frame is None
                or self._wrist_frame_generation != self.scene_generation
            ):
                return None, self.scene_generation
            return self.last_wrist_frame, self.scene_generation

    def get_front_rgbd_preview_view(self) -> tuple[Optional[np.ndarray], int]:
        """任意线程只读：原子返回 (前置 RGB-D 竖图, generation)，不触发 env。"""
        with self._frame_lock:
            if (
                self.last_front_rgbd_preview is None
                or self._front_preview_generation != self.scene_generation
            ):
                return None, self.scene_generation
            return self.last_front_rgbd_preview, self.scene_generation

    def get_last_frame(self) -> Optional[np.ndarray]:
        """任意线程只读：短锁取最新帧引用（不触发 render）。"""
        frame, _ = self.get_frame_view()
        return frame

    def get_frame_generation(self) -> int:
        _, gen = self.get_frame_view()
        return gen

    def _arm_qpos(self) -> np.ndarray:
        n_arm = len(self.planner.planner.joint_vel_limits)
        return self.base_env.agent.robot.get_qpos()[0, :n_arm].cpu().numpy()

    def _emit_motion(self, record: dict[str, Any]) -> None:
        for fn in self.motion_listeners:
            try:
                fn(record)
            except Exception:  # noqa: BLE001 - 监听器不得打断运动主路径
                pass

    @staticmethod
    def _downsample_traj(result: dict, max_n: int) -> dict:
        pos = result["position"]
        n = int(pos.shape[0])
        if n <= max_n:
            return result
        idx = np.unique(np.linspace(0, n - 1, num=max_n, dtype=int))
        if idx[-1] != n - 1:
            idx = np.append(idx, n - 1)
        out = dict(result)
        out["position"] = pos[idx]
        for key in ("velocity", "acceleration", "time"):
            if key in result and hasattr(result[key], "__getitem__"):
                try:
                    out[key] = result[key][idx]
                except Exception:  # noqa: BLE001
                    pass
        return out

    def plan_to_pose(
        self,
        pose: sapien.Pose,
        *,
        allow_rrt: bool = True,
        max_waypoints: int = _MAX_TRAJ_WAYPOINTS,
    ) -> tuple[Optional[dict], dict[str, Any]]:
        """dry-run 规划到目标 TCP。返回 (result|None, meta)。

        优先粗步长 screw（短轨迹），再细步长，最后 RRT；屏蔽 mplib/ManiSkill
        的 stdout（"screw plan failed" / "IK Failed!…"），改由 meta/监听器上报。
        """
        pose = to_sapien_pose(pose)
        t_pose = self.planner._transform_pose_for_planning(pose)
        goal = np.concatenate([np.asarray(t_pose.p, dtype=float),
                               np.asarray(t_pose.q, dtype=float)])
        qpos = self.planner.robot.get_qpos().cpu().numpy()[0]
        time_step = float(self.planner.base_env.control_timestep)
        use_pc = bool(self.planner.use_point_cloud)
        t0 = time.perf_counter()
        meta: dict[str, Any] = {
            "ok": False,
            "method": None,
            "n_waypoints": 0,
            "qpos_step": None,
            "ms": 0.0,
            "status": "init",
            "downsampled": False,
        }

        best_long: Optional[tuple[dict, str, float]] = None
        with contextlib.redirect_stdout(io.StringIO()):
            for step in _SCREW_QPOS_STEPS:
                result = self.planner.planner.plan_screw(
                    goal,
                    qpos,
                    qpos_step=float(step),
                    time_step=time_step,
                    use_point_cloud=use_pc,
                )
                status = result.get("status", "unknown")
                if status != "Success":
                    meta["status"] = str(status)
                    continue
                n = int(result["position"].shape[0])
                method = f"screw@{step:g}"
                if n <= max_waypoints:
                    meta.update(
                        ok=True, method=method, n_waypoints=n,
                        qpos_step=float(step), status="Success",
                        ms=(time.perf_counter() - t0) * 1000.0,
                    )
                    self._emit_motion(dict(meta))
                    return result, meta
                if best_long is None or n < best_long[0]["position"].shape[0]:
                    best_long = (result, method, float(step))

            if allow_rrt:
                result = self.planner.move_to_pose_with_RRTConnect(
                    pose, dry_run=True)
                if result != -1:
                    n = int(result["position"].shape[0])
                    method = "rrt"
                    if n > max_waypoints:
                        result = self._downsample_traj(result, max_waypoints)
                        meta["downsampled"] = True
                        n = int(result["position"].shape[0])
                    meta.update(
                        ok=True, method=method, n_waypoints=n,
                        status="Success",
                        ms=(time.perf_counter() - t0) * 1000.0,
                    )
                    self._emit_motion(dict(meta))
                    return result, meta
                meta["status"] = "rrt_failed"

        if best_long is not None:
            result, method, step = best_long
            result = self._downsample_traj(result, max_waypoints)
            n = int(result["position"].shape[0])
            meta.update(
                ok=True, method=method, n_waypoints=n, qpos_step=step,
                status="Success", downsampled=True,
                ms=(time.perf_counter() - t0) * 1000.0,
            )
            self._emit_motion(dict(meta))
            return result, meta

        meta["ms"] = (time.perf_counter() - t0) * 1000.0
        self._emit_motion(dict(meta))
        return None, meta

    def pose_reachable(self, pose: sapien.Pose, *, allow_rrt: bool = False) -> bool:
        """盒内选点等预检：默认只用 screw，避免对每个候选跑 RRT。"""
        result, _ = self.plan_to_pose(pose, allow_rrt=allow_rrt)
        return result is not None

    # ---------------- 运动原语（全部可步进） ----------------
    def move_to_pose(self, pose: sapien.Pose, refine_steps: int = 0,
                     slow: int = 1) -> bool:
        """规划并逐步执行到目标 TCP 位姿。返回是否规划成功。

        slow>1：每个轨迹点保持 slow 个仿真步——轻放模式（易碎品）用它把
        下放段真实减速，观感与物理都更稳。"""
        result, _meta = self.plan_to_pose(pose, allow_rrt=True)
        if result is None:
            return False
        n = result["position"].shape[0]
        for i in range(n + refine_steps):
            qpos = result["position"][min(i, n - 1)]
            for _ in range(max(1, slow)):
                self._step(np.hstack([qpos, self.gripper_state]))
        return True

    def set_gripper(self, state: int, t: int = 8):
        self.gripper_state = state
        qpos = self._arm_qpos()
        for _ in range(t):
            self._step(np.hstack([qpos, self.gripper_state]))

    def open_gripper(self, t: int = 8):
        self.set_gripper(OPEN, t=t)

    def close_gripper(self, t: int = 8):
        self.set_gripper(CLOSED, t=t)

    def settle(self, t: int = 12):
        """保持当前位形空转若干步，等物理稳定（放置后必须调用再验证）。"""
        qpos = self._arm_qpos()
        for _ in range(t):
            self._step(np.hstack([qpos, self.gripper_state]))

    def sync_after_reset(self):
        """env.reset() 后必须调用：物理接触缓存是陈旧的（is_grasping 会误报），
        空转几步刷新接触状态，并复位夹爪/控制/缓冲。仅限机器人线程已停止时调用。"""
        self.control.reset()
        self.gripper_state = OPEN
        self.fault_queue.clear()
        if hasattr(self.world, "reset"):
            self.world.reset()
        self.pose_journal.reset()
        self.settle(4)          # 刷新接触缓存，消除 is_grasping 误报
        self.capture_frame()    # 刷新 UI 画面
        self.frames.clear()     # 重置动作不进任务视频
        self.recording = False
        self.external_recording = False

    # ---------------- 视频 ----------------
    def flush_video(self, path: str | Path, fps: int = DELIVERY_FPS) -> Optional[Path]:
        import imageio.v2 as iio

        self.frames.wait_pending()
        if not self.frames:
            return None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.stem}.{uuid4().hex}.mp4")
        try:
            with iio.get_writer(tmp, fps=fps, macro_block_size=1) as writer:
                for frame in self.frames.decoded_frames():
                    writer.append_data(frame)
            tmp.replace(path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        else:
            self.frames.clear()
        return path
