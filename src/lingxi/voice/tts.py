"""语音播报（edge-tts，微软免费在线，中文自然、~0.4s）。

台词已按"可直接播报"标准写作（各阶段一贯要求），此处纯合成，无改造。
云端 cosyvoice 音色更好但需 DashScope key——抽象在此，日后可切。
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading

VOICE = os.environ.get("LINGXI_TTS_VOICE", "zh-CN-XiaoxiaoNeural")


class EdgeTTS:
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
            # edge-tts 是 async；UI 事件线程可能已有事件循环，用独立循环隔离
            with self._lock:
                asyncio.new_event_loop().run_until_complete(self._save(text, path))
        except Exception as e:  # noqa: BLE001 - 播报失败不影响主流程
            if self.logger:
                self.logger.log("tts", "error", error=repr(e)[:160])
            return None
        if self.logger:
            self.logger.log("tts", "synthesize", chars=len(text),
                            latency_ms=int((time.time() - t0) * 1000))
        return path

    async def _save(self, text: str, path: str):
        import edge_tts
        await edge_tts.Communicate(text, VOICE).save(path)
