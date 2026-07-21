"""VIDEO-01：集中交付档与压缩录像缓冲。"""

from __future__ import annotations

import cv2
import imageio.v2 as iio
import numpy as np

from lingxi.execution.session import JpegFrameBuffer, RobotSession
from lingxi.video import (
    DELIVERY_FPS,
    RECORDING_FORMAT,
    RECORDING_MAX_BYTES,
    RECORDING_MAX_FRAMES,
    RENDER_SIZE,
    UI_IMAGE_FORMAT,
    UI_TIMER_INTERVAL_S,
)


def test_delivery_profile_is_centralized():
    assert RENDER_SIZE == (960, 720)
    assert DELIVERY_FPS == 25
    assert UI_IMAGE_FORMAT == RECORDING_FORMAT == "jpeg"
    assert UI_TIMER_INTERVAL_S == 0.04
    assert RECORDING_MAX_FRAMES == DELIVERY_FPS * 120
    assert RECORDING_MAX_BYTES == 512 * 1024 * 1024


def test_jpeg_buffer_is_bounded_by_frames_and_bytes():
    frame = np.random.default_rng(0).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert ok
    one_frame_bytes = len(encoded)
    buffer = JpegFrameBuffer(
        max_frames=3, max_bytes=one_frame_bytes * 2 + 64, queue_max=32)

    for _ in range(20):
        buffer.append(frame)
    buffer.wait_pending()

    assert len(buffer) == 2
    assert buffer.total_bytes <= buffer.max_bytes
    assert buffer.dropped_frames == 0
    assert buffer.evicted_frames == 18


def test_flush_video_streams_jpeg_frames(tmp_path):
    # 不构造真实 planner：flush_video 只依赖 frames。
    session = object.__new__(RobotSession)
    session.frames = JpegFrameBuffer(max_frames=10, max_bytes=1_000_000)
    for value in (20, 80, 140):
        session.frames.append(np.full((48, 64, 3), value, dtype=np.uint8))

    path = session.flush_video(tmp_path / "clip.mp4")

    assert path is not None and path.exists()
    assert len(session.frames) == 0
    reader = iio.get_reader(path)
    try:
        assert reader.get_meta_data()["fps"] == DELIVERY_FPS
        decoded = [reader.get_data(i) for i in range(3)]
    finally:
        reader.close()
    assert all(frame.shape == (48, 64, 3) for frame in decoded)


def test_recording_sampler_is_wall_clock_throttled():
    session = object.__new__(RobotSession)
    session.recording = True
    session._recording_lock = __import__("threading").Lock()
    session._recording_interval_s = 0.04
    session._recording_next_capture_at = 0.0

    assert session._recording_due(10.0) is True
    assert session._recording_due(10.039) is False
    assert session._recording_due(10.040) is True
