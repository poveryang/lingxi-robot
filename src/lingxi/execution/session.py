"""RobotSession：可步进的机器人执行会话。

与官方 PandaArmMotionPlanningSolver 的关键区别：
- 规划一律 dry_run 拿到轨迹，由本类逐步执行，每个 sim 步之间是控制点
  （检查暂停/取消），而不是把整条轨迹阻塞式跑完；
- 每步抓取渲染帧进缓冲，任务粒度落盘 mp4（长会话不依赖 RecordEpisode）。
"""

from __future__ import annotations

import threading
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import sapien

from mani_skill.examples.motionplanning.panda.motionplanner import (
    PandaArmMotionPlanningSolver,
)

from lingxi.scene.world_model import WorldModel
from lingxi.skills.base import ControlHandle

OPEN, CLOSED = 1, -1
FRAME_BUFFER_MAX = 1500   # 帧缓冲硬上限（防无界增长；见 capture_frame 注释）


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
        self.control = ControlHandle()
        self.gripper_state = OPEN
        self.capture_every = capture_every
        # 任务视频帧缓冲。**只在 recording 期间累积**：帧仅供任务视频使用，
        # UI 实时画面读的是单帧 last_frame。常开监控（流水线）会不停步进，
        # 若无差别累积则无人清理 → 实测 128GB OOM 打崩整机（2026-07-19/20 各一次）。
        # maxlen 是第二道防线：单任务约 200 步≈100 帧，1500 帧（~1.3GB）足够且封顶。
        self.recording = False
        self.frames: deque[np.ndarray] = deque(maxlen=FRAME_BUFFER_MAX)
        self.total_steps = 0
        # 步间监听器（编排器挂载快照刷新等；在机器人线程内调用，可安全读 env）
        self.step_listeners: list = []
        # 故障注入队列（失败恢复演示用，如 "grasp_miss"）
        self.fault_queue: list[str] = []
        # UI 只读 latest-frame：短锁交换引用，永不在 UI 线程 render。
        # scene_generation 在切场景/重置时递增，防止旧帧串场。
        self._frame_lock = threading.Lock()
        self.last_frame: Optional[np.ndarray] = None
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
            return self.scene_generation

    def capture_frame(self):
        """渲染并发布 latest-frame。仅机器人所有者线程调用（锁外 render）。"""
        frame = self.env.render()
        if hasattr(frame, "cpu"):
            frame = frame.cpu().numpy()
        frame = frame[0] if frame.ndim == 4 else frame
        if self.recording:
            self.frames.append(frame)
        with self._frame_lock:
            self.last_frame = frame
            # generation 与 frame 同锁发布，避免 TOCTOU

    def get_frame_view(self) -> tuple[Optional[np.ndarray], int]:
        """任意线程只读：原子返回 (frame, scene_generation)，不触发 render。"""
        with self._frame_lock:
            return self.last_frame, self.scene_generation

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

    # ---------------- 运动原语（全部可步进） ----------------
    def move_to_pose(self, pose: sapien.Pose, refine_steps: int = 0,
                     slow: int = 1) -> bool:
        """规划并逐步执行到目标 TCP 位姿。返回是否规划成功。

        slow>1：每个轨迹点保持 slow 个仿真步——轻放模式（易碎品）用它把
        下放段真实减速，观感与物理都更稳。"""
        result = self.planner.move_to_pose_with_screw(pose, dry_run=True)
        if result == -1:
            result = self.planner.move_to_pose_with_RRTConnect(pose, dry_run=True)
            if result == -1:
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

    def open_gripper(self):
        self.set_gripper(OPEN)

    def close_gripper(self):
        self.set_gripper(CLOSED)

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
        self.settle(4)          # 刷新接触缓存，消除 is_grasping 误报
        self.capture_frame()    # 刷新 UI 画面
        self.frames.clear()     # 重置动作不进任务视频
        self.recording = False

    # ---------------- 视频 ----------------
    def flush_video(self, path: str | Path, fps: int = 30) -> Optional[Path]:
        import imageio.v2 as iio

        if not self.frames:
            return None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        iio.mimwrite(path, list(self.frames), fps=fps, macro_block_size=1)
        self.frames.clear()
        return path
