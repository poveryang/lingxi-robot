"""概念演示：指令匹配与分段播放状态机。"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from lingxi.ui.concept_demo import (
    ConceptVideoPlayer,
    DemoPhase,
    _match_intent,
)


def test_match_intent_lower_and_raise():
    assert _match_intent("把手放下") == "lower"
    assert _match_intent("请把手放下。") == "lower"
    assert _match_intent("把手举起来") == "raise"
    assert _match_intent("举起来") == "raise"
    assert _match_intent("今天天气不错") is None


def _write_dummy_mp4(path: Path, n_frames: int = 30, fps: float = 10.0) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 64, 48
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened()
    for i in range(n_frames):
        # 帧序号编码进亮度，便于肉眼/断言
        val = int(20 + (i / max(n_frames - 1, 1)) * 200)
        frame = np.full((h, w, 3), val, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_concept_player_segments(tmp_path: Path):
    video = tmp_path / "arm.mp4"
    _write_dummy_mp4(video, n_frames=30, fps=10.0)
    cfg = {
        "idle_raised": {"seconds": 0.0},
        "lower": {"start_seconds": 0.0, "end_seconds": 1.0, "reply": "放下"},
        "raise": {"start_seconds": 1.0, "end_seconds": 2.0, "reply": "举起"},
    }
    player = ConceptVideoPlayer(video, cfg)
    try:
        assert player.phase_value() == DemoPhase.IDLE_RAISED.value
        ok, reply = player.request("lower")
        assert ok and reply == "放下"
        # 等放下段播完（约 1s + 余量）
        deadline = time.time() + 3.0
        while time.time() < deadline and player.phase_value() != DemoPhase.IDLE_LOWERED.value:
            time.sleep(0.05)
        assert player.phase_value() == DemoPhase.IDLE_LOWERED.value

        ok, reply = player.request("raise")
        assert ok and reply == "举起"
        deadline = time.time() + 3.0
        while time.time() < deadline and player.phase_value() != DemoPhase.DONE.value:
            time.sleep(0.05)
        assert player.phase_value() == DemoPhase.DONE.value
        frame = player.current_frame()
        assert frame.ndim == 3 and frame.shape[2] == 3
    finally:
        player.close()


def test_concept_player_rejects_wrong_order(tmp_path: Path):
    video = tmp_path / "arm.mp4"
    _write_dummy_mp4(video, n_frames=20, fps=10.0)
    player = ConceptVideoPlayer(
        video,
        {
            "lower": {"start_seconds": 0.0, "end_seconds": 0.5, "reply": "ok"},
            "raise": {"start_seconds": 0.5, "end_seconds": 1.0, "reply": "ok"},
        },
    )
    try:
        ok, msg = player.request("raise")
        assert not ok
        assert "放下" in msg
    finally:
        player.close()
