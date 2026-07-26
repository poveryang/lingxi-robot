"""语音播报：默认 edge-tts（音色自然）；可选本地 Piper。

Piper（huayan-medium）更快且全离线，但音色偏机械，演示默认不用。
切换：LINGXI_TTS_BACKEND=piper|edge（默认 edge）。
Piper 模型：artifacts/runtime-assets/piper/zh_CN-huayan-medium.onnx
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
import wave
from pathlib import Path

VOICE = os.environ.get("LINGXI_TTS_VOICE", "zh-CN-XiaoxiaoNeural")
_DEFAULT_PIPER_DIR = (
    Path(__file__).resolve().parents[3] / "artifacts" / "runtime-assets" / "piper"
)
_DEFAULT_PIPER_MODEL = _DEFAULT_PIPER_DIR / "zh_CN-huayan-medium.onnx"
_PIPER_URLS = (
    "https://hf-mirror.com/rhasspy/piper-voices/resolve/main/zh/zh_CN/huayan/medium/"
    "zh_CN-huayan-medium.onnx",
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/zh/zh_CN/huayan/medium/"
    "zh_CN-huayan-medium.onnx",
)


class PiperTTS:
    """本地 ONNX TTS；接口与 EdgeTTS 一致：synthesize(text) → wav 路径。"""

    def __init__(self, logger=None, model_path: str | Path | None = None):
        self.logger = logger
        env_path = os.environ.get("LINGXI_PIPER_MODEL")
        self.model_path = Path(model_path or env_path or _DEFAULT_PIPER_MODEL)
        self._voice = None
        self._lock = threading.Lock()

    def _ensure_model_files(self) -> Path:
        onnx = self.model_path
        cfg = Path(str(onnx) + ".json")  # piper 约定：*.onnx + *.onnx.json
        if onnx.is_file() and cfg.is_file() and onnx.stat().st_size > 1000:
            return onnx
        onnx.parent.mkdir(parents=True, exist_ok=True)
        from urllib.request import urlretrieve

        for base_url in _PIPER_URLS:
            try:
                urlretrieve(base_url, onnx)
                urlretrieve(base_url + ".json", cfg)
                if onnx.is_file() and cfg.is_file():
                    return onnx
            except Exception:  # noqa: BLE001 - 试下一镜像
                continue
        raise FileNotFoundError(
            f"Piper 模型缺失且下载失败: {onnx}（可设置 LINGXI_PIPER_MODEL）"
        )

    def _ensure(self):
        if self._voice is not None:
            return
        with self._lock:
            if self._voice is not None:
                return
            from piper import PiperVoice

            model = self._ensure_model_files()
            # 本机 onnxruntime 无 CUDA EP 时 use_cuda 会失败，回退 CPU（仍远快于出网 TTS）
            use_cuda = os.environ.get("LINGXI_PIPER_CUDA", "0") == "1"
            try:
                self._voice = PiperVoice.load(model, use_cuda=use_cuda)
            except Exception:
                self._voice = PiperVoice.load(model, use_cuda=False)

    def synthesize(self, text: str) -> str | None:
        """文本 → wav 临时文件路径；空文本或失败返回 None。"""
        text = (text or "").strip()
        if not text:
            return None
        import time

        t0 = time.time()
        try:
            self._ensure()
            path = tempfile.mktemp(suffix=".wav")
            with self._lock:
                with wave.open(path, "wb") as wf:
                    self._voice.synthesize_wav(text, wf)
        except Exception as e:  # noqa: BLE001 - 播报失败不影响主流程
            if self.logger:
                self.logger.log("tts", "error", backend="piper", error=repr(e)[:160])
            return None
        if self.logger:
            self.logger.log(
                "tts", "synthesize", backend="piper", chars=len(text),
                latency_ms=int((time.time() - t0) * 1000),
            )
        return path


class EdgeTTS:
    """微软 edge-tts 在线合成（需出网）；保留作回退。"""

    def __init__(self, logger=None):
        self.logger = logger
        self._lock = threading.Lock()

    def synthesize(self, text: str) -> str | None:
        """文本 → mp3 临时文件路径；空文本或失败返回 None。"""
        text = (text or "").strip()
        if not text:
            return None
        import time

        t0 = time.time()
        try:
            path = tempfile.mktemp(suffix=".mp3")
            with self._lock:
                asyncio.new_event_loop().run_until_complete(self._save(text, path))
        except Exception as e:  # noqa: BLE001 - 播报失败不影响主流程
            if self.logger:
                self.logger.log("tts", "error", backend="edge", error=repr(e)[:160])
            return None
        if self.logger:
            self.logger.log(
                "tts", "synthesize", backend="edge", chars=len(text),
                latency_ms=int((time.time() - t0) * 1000),
            )
        return path

    async def _save(self, text: str, path: str):
        import edge_tts

        await edge_tts.Communicate(text, VOICE).save(path)


def create_tts(logger=None):
    """LINGXI_TTS_BACKEND=edge|piper，默认 edge（音色优先）。"""
    backend = (os.environ.get("LINGXI_TTS_BACKEND") or "edge").strip().lower()
    if backend in ("piper", "local"):
        return PiperTTS(logger=logger)
    return EdgeTTS(logger=logger)
