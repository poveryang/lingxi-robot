"""本地语音识别（faster-whisper，GPU 优先）。

选型（2026-07-17 实测）：本地跑 3090 免 key、省网络往返，热启动 ASR ~0.3s；
优于云端流式（延迟是核心指标）。热词偏置修同音误识（灵犀/分拣等）。

线程：模型懒加载后线程安全；转写在 UI 事件线程调用，不碰仿真。
"""

from __future__ import annotations

import os
import threading

# 领域热词：偏置解码，修正"灵犀→林希""分拣→分解"等同音误识
HOTWORDS = ("灵犀机器人。场景里有苹果、香蕉、果冻盒、罐头、盘子（也叫易碎盘）、魔方、挂锁、泡棉块、夹钳、"
            "废料盒、成品盒、流水线；常用词：分拣、抓取、放到、停止、暂停、继续。")


class WhisperASR:
    def __init__(self, model_size: str = "small", logger=None):
        self.model_size = os.environ.get("LINGXI_ASR_MODEL", model_size)
        self.logger = logger
        self._model = None
        self._lock = threading.Lock()

    def _ensure(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            from faster_whisper import WhisperModel
            for device, ct in (("cuda", "float16"), ("cpu", "int8")):
                try:
                    self._model = WhisperModel(self.model_size, device=device,
                                               compute_type=ct)
                    self._device = device
                    break
                except Exception as e:  # noqa: BLE001 - GPU 不可用回退 CPU
                    if device == "cpu":
                        raise
                    if self.logger:
                        self.logger.log("asr", "gpu_fallback", error=repr(e)[:120])

    def transcribe(self, audio_path: str) -> str:
        """音频文件 → 中文文本。空/失败返回空串（UI 层不向上抛）。"""
        if not audio_path:
            return ""
        import time
        self._ensure()
        t0 = time.time()
        try:
            segments, _ = self._model.transcribe(
                audio_path, language="zh", initial_prompt=HOTWORDS,
                vad_filter=True)   # VAD 去静音，短指令更快更准
            text = "".join(s.text for s in segments).strip()
        except Exception as e:  # noqa: BLE001
            if self.logger:
                self.logger.log("asr", "error", error=repr(e)[:160])
            return ""
        if self.logger:
            self.logger.log("asr", "transcribe", text=text,
                            latency_ms=int((time.time() - t0) * 1000),
                            device=getattr(self, "_device", "?"))
        return text
