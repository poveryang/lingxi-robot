"""本地语音识别（faster-whisper，GPU 优先）。

选型（2026-07-17 实测）：本地跑 3090 免 key、省网络往返，热启动 ASR ~0.3s；
优于云端流式（延迟是核心指标）。热词偏置修同音误识（灵犀/分拣等）。

默认钉到 GPU 2（LINGXI_ASR_GPU），避开仿真常用的 GPU0 与本地 LLM 的 GPU1。
若 ``CUDA_VISIBLE_DEVICES`` 使可见卡数不足，自动钳到合法 index。
解码默认 beam_size=1，短指令更快。

浏览器麦常为 48 kHz 且偏安静：转写前重采样到 16 kHz；VAD 滤空则自动无 VAD 重试。

线程：模型懒加载后线程安全；转写在 UI 事件线程调用，不碰仿真。
"""

from __future__ import annotations

import os
import threading
import wave
from pathlib import Path

import numpy as np

# 领域热词：偏置解码，修正"灵犀→林希""分拣→分解"等同音误识
HOTWORDS = ("灵犀机器人。场景里有苹果、香蕉、果冻盒、罐头、盘子（也叫易碎盘）、魔方、挂锁、泡棉块、夹钳、"
            "物料盒、废料盒、成品盒、流水线；常用词：分拣、抓取、放到、停止、暂停、继续。")

# 右栏文字态（与本地 LLM 横幅并列；不播报）
UI_READY = "本地语音识别就绪"
UI_LOADING = "本地语音识别加载中…"
UI_UNAVAILABLE = "本地语音识别不可用"


def _read_wav_mono_i16(audio_path: str) -> tuple[np.ndarray, int]:
    with wave.open(audio_path, "rb") as w:
        ch = int(w.getnchannels())
        sr = int(w.getframerate())
        sw = int(w.getsampwidth())
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"只支持 16-bit PCM，got sampwidth={sw}")
    audio = np.frombuffer(raw, dtype=np.int16)
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1).astype(np.int16)
    return audio, sr


def resample_i16_to_f32(audio_i16: np.ndarray, sr_in: int, *, sr_out: int = 16000) -> np.ndarray:
    """int16 单声道 → float32 单声道，线性重采样到 ``sr_out``。"""
    x = np.asarray(audio_i16, dtype=np.float32) / 32768.0
    if sr_in == sr_out or len(x) == 0:
        return x
    n_out = max(1, int(round(len(x) * float(sr_out) / float(sr_in))))
    t_in = np.linspace(0.0, 1.0, num=len(x), endpoint=False)
    t_out = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(t_out, t_in, x).astype(np.float32)


def maybe_boost_quiet(audio_f32: np.ndarray, *, target_rms: float = 0.08) -> np.ndarray:
    """偏安静浏览器麦：适度抬增益，封顶 8×，防削波。"""
    if audio_f32.size == 0:
        return audio_f32
    rms = float(np.sqrt(np.mean(np.square(audio_f32))))
    if rms < 1e-6 or rms >= target_rms:
        return audio_f32
    gain = min(8.0, target_rms / rms)
    return np.clip(audio_f32 * gain, -1.0, 1.0).astype(np.float32)


class WhisperASR:
    def __init__(self, model_size: str = "small", logger=None):
        self.model_size = os.environ.get("LINGXI_ASR_MODEL", model_size)
        self.logger = logger
        self._model = None
        self._lock = threading.Lock()
        self._device = "?"
        self._device_index: int | None = None
        self._load_state = "idle"  # idle|loading|ready|failed
        self._load_error = ""

    def ui_status(self) -> str:
        """右栏文字驱动：按加载态显示，不触发加载。"""
        with self._lock:
            st = self._load_state
        if st == "ready":
            return UI_READY
        if st == "loading":
            return UI_LOADING
        if st == "failed":
            return UI_UNAVAILABLE
        return ""

    def warm_start(self) -> None:
        """后台预热；供 UI 启动时调用，使右栏尽快显示就绪文字。"""
        try:
            self._ensure()
        except Exception:  # noqa: BLE001 - 预热失败仅反映在 ui_status
            pass

    def _gpu_index(self) -> int | None:
        """在可见 CUDA 设备内解析 LINGXI_ASR_GPU；不可见则回退 0。"""
        raw = os.environ.get("LINGXI_ASR_GPU", "2")
        try:
            requested = int(raw)
        except ValueError:
            requested = 2
        try:
            import torch
            n = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        except Exception:  # noqa: BLE001
            n = 0
        if n <= 0:
            return None
        if requested < 0 or requested >= n:
            return 0
        return requested

    def _ensure(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            self._load_state = "loading"
            from faster_whisper import WhisperModel

            gpu_index = self._gpu_index()
            trials: list[tuple[str, str, int | None]] = []
            if gpu_index is not None:
                trials.append(("cuda", "float16", gpu_index))
            trials.append(("cuda", "float16", None))
            trials.append(("cpu", "int8", None))
            last_err: Exception | None = None
            for device, ct, index in trials:
                try:
                    kwargs: dict = {"device": device, "compute_type": ct}
                    if device == "cuda" and index is not None:
                        kwargs["device_index"] = index
                    self._model = WhisperModel(self.model_size, **kwargs)
                    self._device = device
                    self._device_index = index
                    self._load_state = "ready"
                    self._load_error = ""
                    break
                except Exception as e:  # noqa: BLE001 - GPU 不可用回退
                    last_err = e
                    if self.logger and device == "cuda":
                        self.logger.log(
                            "asr", "gpu_fallback",
                            error=repr(e)[:120], tried_index=index,
                        )
            else:
                self._load_state = "failed"
                self._load_error = repr(last_err)
                raise RuntimeError(f"WhisperASR 加载失败: {last_err!r}")

    def _load_audio_f32(self, audio_path: str) -> np.ndarray:
        audio_i16, sr = _read_wav_mono_i16(audio_path)
        audio = resample_i16_to_f32(audio_i16, sr, sr_out=16000)
        return maybe_boost_quiet(audio)

    def _decode(self, audio_f32: np.ndarray, *, beam_size: int, vad_filter: bool) -> str:
        segments, _ = self._model.transcribe(
            audio_f32,
            language="zh",
            initial_prompt=HOTWORDS,
            vad_filter=vad_filter,
            beam_size=beam_size,
            best_of=beam_size,
            condition_on_previous_text=False,
        )
        return "".join(s.text for s in segments).strip()

    def transcribe(self, audio_path: str, *, beam_size: int | None = None) -> str:
        """音频文件 → 中文文本。空/失败返回空串（UI 层不向上抛）。"""
        if not audio_path or not Path(audio_path).is_file():
            return ""
        import time

        self._ensure()
        if beam_size is None:
            try:
                beam_size = max(1, int(os.environ.get("LINGXI_ASR_BEAM", "1")))
            except ValueError:
                beam_size = 1
        t0 = time.time()
        vad_used = True
        try:
            audio_f32 = self._load_audio_f32(audio_path)
            text = self._decode(audio_f32, beam_size=beam_size, vad_filter=True)
            if not text:
                # 浏览器麦偏安静时 Silero VAD 常把整段滤空 → 无 VAD 重试
                vad_used = False
                text = self._decode(audio_f32, beam_size=beam_size, vad_filter=False)
        except Exception as e:  # noqa: BLE001
            if self.logger:
                self.logger.log("asr", "error", error=repr(e)[:160])
            return ""
        if self.logger:
            self.logger.log(
                "asr", "transcribe", text=text,
                latency_ms=int((time.time() - t0) * 1000),
                device=self._device,
                device_index=self._device_index,
                beam_size=beam_size,
                vad_filter=vad_used,
            )
        return text
