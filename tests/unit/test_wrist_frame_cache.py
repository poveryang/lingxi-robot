"""UI-LEARN-01-A：腕部相机 latest-frame 缓存与只读边界。"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from lingxi.execution.session import RobotSession
from lingxi.perception.enrollment import capture_hand_rgb, capture_hand_rgbd_preview


class _FakeSensor:
    def __init__(self, rgb: np.ndarray, depth: np.ndarray | None = None):
        self.rgb = rgb
        self.depth = (depth if depth is not None else
                      np.full((*rgb.shape[:2], 1), 500, dtype=np.float32))
        self.capture_calls = 0
        self.get_obs_calls = []

    def capture(self):
        self.capture_calls += 1

    def get_obs(self, **kwargs):
        self.get_obs_calls.append(dict(kwargs))
        out = {"rgb": np.expand_dims(self.rgb, 0)}
        if kwargs.get("depth"):
            out["depth"] = np.expand_dims(self.depth, 0)
        return out


class _FakeEnv:
    def __init__(self, *, sensors: dict | None):
        self.render_calls = 0
        self.update_render_calls = 0
        self._sensors = sensors or {}
        scene = SimpleNamespace(
            sensors=self._sensors,
            update_render=self._update_render,
        )
        self.unwrapped = SimpleNamespace(scene=scene)

    def _update_render(self):
        self.update_render_calls += 1

    def render(self):
        self.render_calls += 1
        return np.full((48, 64, 3), 7, dtype=np.uint8)


def _session_with_env(env) -> RobotSession:
    session = object.__new__(RobotSession)
    session.env = env
    session.base_env = env.unwrapped
    session.recording = False
    session._recording_lock = threading.Lock()
    session._recording_next_capture_at = 0.0
    session._recording_interval_s = 1.0
    session.frames = SimpleNamespace(append=MagicMock())
    session._frame_lock = threading.Lock()
    session.last_frame = None
    session.last_wrist_frame = None
    session._wrist_frame_generation = -1
    session.scene_generation = 0
    return session


def test_capture_hand_rgb_requests_rgb_only_and_none_without_camera():
    wrist = np.full((16, 20, 3), 42, dtype=np.uint8)
    sensor = _FakeSensor(wrist)
    env = _FakeEnv(sensors={"hand_camera": sensor})
    out = capture_hand_rgb(env)
    assert out is not None
    assert out.shape == (16, 20, 3)
    assert sensor.capture_calls == 1
    assert sensor.get_obs_calls == [
        {"rgb": True, "depth": False, "position": False, "segmentation": False}
    ]

    empty = _FakeEnv(sensors={})
    assert capture_hand_rgb(empty) is None


def test_get_wrist_frame_view_does_not_touch_env():
    wrist = np.full((8, 8, 3), 9, dtype=np.uint8)
    env = _FakeEnv(sensors={"hand_camera": _FakeSensor(wrist)})
    session = _session_with_env(env)
    session.capture_frame()
    env.render_calls = 0
    env.update_render_calls = 0
    sensor = env.unwrapped.scene.sensors["hand_camera"]
    sensor.capture_calls = 0
    sensor.get_obs_calls.clear()

    frame, gen = session.get_wrist_frame_view()
    assert frame is not None and gen == 0
    assert env.render_calls == 0
    assert env.update_render_calls == 0
    assert sensor.capture_calls == 0
    assert sensor.get_obs_calls == []


def test_capture_hand_rgbd_preview_stacks_color_and_real_depth():
    wrist = np.full((16, 20, 3), 42, dtype=np.uint8)
    depth = np.linspace(200, 1200, 16 * 20, dtype=np.float32).reshape(16, 20, 1)
    sensor = _FakeSensor(wrist, depth)
    env = _FakeEnv(sensors={"hand_camera": sensor})
    out = capture_hand_rgbd_preview(env)
    assert out is not None and out.shape == (32, 20, 3)
    np.testing.assert_array_equal(out[:16], wrist)
    assert np.unique(out[16:].reshape(-1, 3), axis=0).shape[0] > 1
    assert sensor.get_obs_calls == [
        {"rgb": True, "depth": True, "position": False, "segmentation": False}
    ]


def test_sensor_read_happens_only_on_capture_path():
    wrist = np.full((8, 8, 3), 3, dtype=np.uint8)
    sensor = _FakeSensor(wrist)
    env = _FakeEnv(sensors={"hand_camera": sensor})
    session = _session_with_env(env)
    assert sensor.capture_calls == 0
    session.capture_frame()
    assert env.render_calls == 1
    assert sensor.capture_calls == 1
    main, gen = session.get_frame_view()
    wrist_f, wgen = session.get_wrist_frame_view()
    assert gen == wgen == 0
    assert main is not None and wrist_f is not None
    assert wrist_f.shape == (16, 8, 3)
    np.testing.assert_array_equal(wrist_f[:8], wrist)


def test_capture_frame_does_not_call_detection_models():
    wrist = np.full((8, 8, 3), 1, dtype=np.uint8)
    env = _FakeEnv(sensors={"hand_camera": _FakeSensor(wrist)})
    session = _session_with_env(env)
    # 若误走 YOLO/OVD/分割入口应立刻失败
    banned = [
        "lingxi.perception.model_detector",
        "ultralytics",
        "lingxi.perception.ovd",
    ]
    with patch.dict("sys.modules", {name: MagicMock() for name in banned}):
        session.capture_frame()
    frame, _ = session.get_wrist_frame_view()
    assert frame is not None
    # 原始帧，无叠加文字层（仍是纯 uint8 RGB）
    assert frame.dtype == np.uint8 and frame.ndim == 3


def test_bump_generation_clears_wrist_and_stale_gen_is_none():
    wrist = np.full((8, 8, 3), 5, dtype=np.uint8)
    env = _FakeEnv(sensors={"hand_camera": _FakeSensor(wrist)})
    session = _session_with_env(env)
    session.capture_frame()
    assert session.get_wrist_frame_view()[0] is not None

    new_gen = session.bump_scene_generation()
    frame, gen = session.get_wrist_frame_view()
    assert frame is None and gen == new_gen == 1

    # 外部只抬 generation（模拟 UI reset 路径）时，旧腕部不得串场
    session.capture_frame()
    assert session.get_wrist_frame_view()[0] is not None
    with session._frame_lock:
        session.scene_generation = 9
        session.last_frame = None
    stale, gen2 = session.get_wrist_frame_view()
    assert stale is None and gen2 == 9


def test_no_hand_camera_returns_none_without_error():
    env = _FakeEnv(sensors={"front_camera": object()})
    session = _session_with_env(env)
    session.capture_frame()
    frame, gen = session.get_wrist_frame_view()
    assert frame is None and gen == 0
    assert session.get_frame_view()[0] is not None
