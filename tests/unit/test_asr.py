"""WhisperASR 预处理：重采样 / 安静增益 / GPU index 钳位。"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from lingxi.voice.asr import (
    UI_LOADING,
    UI_READY,
    UI_UNAVAILABLE,
    WhisperASR,
    maybe_boost_quiet,
    resample_i16_to_f32,
)


def test_asr_ui_status_text_driven_by_load_state():
    asr = WhisperASR()
    assert asr.ui_status() == ""
    asr._load_state = "loading"
    assert asr.ui_status() == UI_LOADING
    asr._load_state = "ready"
    assert asr.ui_status() == UI_READY
    asr._load_state = "failed"
    assert asr.ui_status() == UI_UNAVAILABLE


def test_resample_48k_to_16k_length():
    sr = 48000
    audio = (np.sin(np.linspace(0, 20, sr)) * 10000).astype(np.int16)
    out = resample_i16_to_f32(audio, sr, sr_out=16000)
    assert out.dtype == np.float32
    assert abs(len(out) - 16000) <= 1


def test_maybe_boost_quiet_raises_rms():
    quiet = np.full(1600, 0.005, dtype=np.float32)
    boosted = maybe_boost_quiet(quiet, target_rms=0.08)
    rms = float(np.sqrt(np.mean(np.square(boosted))))
    # 封顶 8×：0.005*8=0.04
    assert rms > float(np.sqrt(np.mean(np.square(quiet)))) * 2


def test_gpu_index_clamped_when_visible_devices_short(monkeypatch):
    import torch

    asr = WhisperASR()
    monkeypatch.setenv("LINGXI_ASR_GPU", "2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert asr._gpu_index() == 0


def test_transcribe_retries_without_vad_on_quiet_fixture(tmp_path, monkeypatch):
    """用偏安静 48k 片段验证：预处理后不应因 VAD 直接空返回（模型可 mock）。"""
    sr = 48000
    t = np.linspace(0, 1.2, int(sr * 1.2), endpoint=False)
    # 低能量但非零的调幅信号（模拟远场麦）
    x = (0.02 * np.sin(2 * np.pi * 180 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)))
    audio = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    path = tmp_path / "quiet48.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(audio.tobytes())

    calls: list[bool] = []

    class _FakeModel:
        def transcribe(self, audio_f32, **kwargs):
            calls.append(bool(kwargs.get("vad_filter")))
            # 第一次 VAD 开 → 空；第二次关 → 出字
            if kwargs.get("vad_filter"):
                return [], None

            class Seg:
                text = "把魔方拿起来"

            return [Seg()], None

    asr = WhisperASR()
    asr._model = _FakeModel()
    asr._device = "cpu"
    asr._device_index = None
    text = asr.transcribe(str(path))
    assert text == "把魔方拿起来"
    assert calls == [True, False]
