"""本地语音：Piper TTS 默认、create_tts 后端切换。"""

from __future__ import annotations

from pathlib import Path

import pytest

from lingxi.voice.tts import EdgeTTS, PiperTTS, create_tts, _DEFAULT_PIPER_MODEL


@pytest.mark.skipif(
    not _DEFAULT_PIPER_MODEL.is_file(),
    reason="Piper 模型未下载到 artifacts/runtime-assets/piper/",
)
def test_piper_synthesize_writes_wav(monkeypatch):
    monkeypatch.setenv("LINGXI_TTS_BACKEND", "piper")
    tts = create_tts()
    assert isinstance(tts, PiperTTS)
    path = tts.synthesize("好的。")
    assert path and Path(path).is_file()
    assert Path(path).suffix == ".wav"
    assert Path(path).stat().st_size > 1000
    Path(path).unlink(missing_ok=True)


def test_create_tts_defaults_to_edge(monkeypatch):
    monkeypatch.delenv("LINGXI_TTS_BACKEND", raising=False)
    assert isinstance(create_tts(), EdgeTTS)


def test_create_tts_piper_backend(monkeypatch):
    monkeypatch.setenv("LINGXI_TTS_BACKEND", "piper")
    assert isinstance(create_tts(), PiperTTS)
