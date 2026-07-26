"""本地语音识别（faster-whisper，GPU 优先）。

选型（2026-07-17 实测）：本地跑 3090 免 key、省网络往返，热启动 ASR ~0.3s；
优于云端流式（延迟是核心指标）。热词偏置修同音误识（灵犀/分拣等）。

默认钉到 GPU 2（LINGXI_ASR_GPU），避开仿真常用的 GPU0 与本地 LLM 的 GPU1。
解码默认 beam_size=1，短指令更快。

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
        self._device = "?"
        self._device_index: int | None = None

    def _gpu_index(self) -> int:
        raw = os.environ.get("LINGXI_ASR_GPU", "2")
        try:
            return max(0, int(raw))
        except ValueError:
            return 2

    def _ensure(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            from faster_whisper import WhisperModel

            gpu_index = self._gpu_index()
            trials = (
                ("cuda", "float16", gpu_index),
                ("cuda", "float16", None),  # 不指定 index 再试一次
                ("cpu", "int8", None),
            )
            last_err: Exception | None = None
            for device, ct, index in trials:
                try:
                    kwargs = {"device": device, "compute_type": ct}
                    if device == "cuda" and index is not None:
                        kwargs["device_index"] = index
                    self._model = WhisperModel(self.model_size, **kwargs)
                    self._device = device
                    self._device_index = index
                    break
                except Exception as e:  # noqa: BLE001 - GPU 不可用回退
                    last_err = e
                    if self.logger and device == "cuda":
                        self.logger.log(
                            "asr", "gpu_fallback",
                            error=repr(e)[:120], tried_index=index,
                        )
            else:
                raise RuntimeError(f"WhisperASR 加载失败: {last_err!r}")

    def transcribe(self, audio_path: str, *, beam_size: int | None = None) -> str:
        """音频文件 → 中文文本。空/失败返回空串（UI 层不向上抛）。"""
        if not audio_path:
            return ""
        import time

        self._ensure()
        if beam_size is None:
            try:
                beam_size = max(1, int(os.environ.get("LINGXI_ASR_BEAM", "1")))
            except ValueError:
                beam_size = 1
        t0 = time.time()
        try:
            segments, _ = self._model.transcribe(
                audio_path,
                language="zh",
                initial_prompt=HOTWORDS,
                vad_filter=True,  # VAD 去静音，短指令更快更准
                beam_size=beam_size,
                best_of=beam_size,
                condition_on_previous_text=False,
            )
            text = "".join(s.text for s in segments).strip()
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
            )
        return text
