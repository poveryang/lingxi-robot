"""INTERRUPT-01：确定性取消、TTS 停播顺序/幂等、checkpoint 取消延迟。"""

from __future__ import annotations

import threading
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lingxi.dialogue.manager import (
    CANCEL_ACK,
    DialogueManager,
    DialogueState,
    _looks_like_cancel,
)
from lingxi.skills.base import ControlHandle, SkillCancelled


@pytest.mark.parametrize(
    "text",
    ["停", "停止", "等一下", "取消", "先别动", "全部停止", "停止分拣", "算了", "取消刚才的任务"],
)
def test_cancel_keywords_deterministic(text):
    assert _looks_like_cancel(text)


@pytest.mark.parametrize(
    "text",
    ["停止抓挂锁", "别再抓挂锁，改把夹钳放进黄色盒子", "把香蕉放进盒子", "先停一下", "暂停"],
)
def test_cancel_keywords_do_not_false_positive(text):
    assert not _looks_like_cancel(text)


def test_cancel_bypasses_llm_and_clears_clarification():
    dm = DialogueManager(parser=MagicMock())
    dm.state = DialogueState.WAITING_CLARIFICATION
    dm._queue = [object()]  # type: ignore[list-item]
    dm._last_question = "哪一个？"
    turn = dm.handle("停", [])
    dm.parser.parse.assert_not_called()
    assert turn.control == "cancel"
    assert turn.reply == CANCEL_ACK
    assert dm.state == DialogueState.IDLE
    assert dm._queue == []


def test_interrupt_tts_order_idempotent_no_revive():
    """fake TTS + fake orch：停播→取消顺序、幂等、旧音频不复活。"""
    from lingxi.ui import app as ui_app

    app = ui_app.LingxiApp.__new__(ui_app.LingxiApp)
    app.logger = MagicMock()
    app._switching = False
    app._scene_failed = False
    app._switch_lock = threading.Lock()
    app._scene_gen = 1
    app._chat_lock = threading.Lock()
    app.chat_log = []
    app._chat_version = 0
    app._dm_lock = threading.Lock()
    app._interrupt_lock = threading.Lock()
    app._tts_out = deque(["old_a.mp3", "old_b.mp3"])
    app._tts_gen = 0
    app._tts_stop_token = 0
    app._tts_stop_token_sent = 0
    app._last_cancel_metrics = {}
    app._last_reply = ""
    app.dm = SimpleNamespace(clear_ovd=MagicMock())

    cancel_calls = []

    class FakeOrch:
        state = SimpleNamespace(value="executing")

        def cancel(self):
            cancel_calls.append(time.monotonic())
            return True

        def snapshot(self):
            return []

    app.orch = FakeOrch()

    m1 = app.request_interrupt(source="test", publish_ack=True)
    assert m1["cancel_received"] <= m1["tts_stop_dispatched"] <= (
        m1["plan_cancel_requested"] or m1["tts_stop_dispatched"]
    )
    assert m1["ui_ack_published"] is not None
    assert m1["cancel_to_ui_ack_ms"] is not None
    assert list(app._tts_out) == []
    assert app._tts_gen == 1
    assert len(cancel_calls) == 1
    assert any(x["content"] == CANCEL_ACK for x in app.chat_log)

    # VAD 起说：只停 TTS，不 cancel 计划（防空 ASR/噪声误把持物放回原处）
    app._tts_out.append("speaking.mp3")
    m_vad = app.request_interrupt(
        source="vad_speech_start", publish_ack=False, cancel_plan=False)
    assert m_vad["cancel_plan"] is False
    assert m_vad["plan_cancel_requested"] is None
    assert m_vad["plan_cancel_accepted"] is False
    assert list(app._tts_out) == []
    assert len(cancel_calls) == 1

    # 语音插话非取消口令：可 cancel 在途计划，但不得 clear_ovd（保 OVD「是的」）
    app.dm.clear_ovd.reset_mock()
    app.request_interrupt(
        source="vad_utterance", publish_ack=False, cancel_plan=True, clear_ovd=False)
    app.dm.clear_ovd.assert_not_called()
    assert len(cancel_calls) == 2

    # 幂等：再取消不应让旧音频复活
    app._tts_out.append("stale.mp3")
    app.request_interrupt(source="test", publish_ack=False)
    assert list(app._tts_out) == []
    assert app._tts_gen == 4
    assert len(cancel_calls) == 3
    app.dm.clear_ovd.assert_called()
    audio, sig, did = app._tts_stop_payload()
    assert did is True
    assert audio is None
    assert "data-token" in sig
    # 已消费的 stop token 不再重复推送
    _, _, did2 = app._tts_stop_payload()
    assert did2 is False
    # 合成代际保护：打断后旧 gen 不得入队
    gen = app._tts_gen
    app._tts_gen += 1
    with app._interrupt_lock:
        if gen == app._tts_gen:
            app._tts_out.append("should_not")
    assert list(app._tts_out) == []


def test_checkpoint_cancel_latency_fake_runner():
    """仿真公开控制入口：cancel 在 checkpoint 生效，测量 cancel→SkillCancelled。"""
    handle = ControlHandle()
    cancelled_at = {}

    def worker():
        try:
            for _ in range(5000):
                handle.checkpoint()
                time.sleep(0.001)
            cancelled_at["result"] = "completed"
        except SkillCancelled:
            cancelled_at["mono"] = time.monotonic()
            cancelled_at["result"] = "cancelled"

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    time.sleep(0.05)
    req = time.monotonic()
    handle.request_cancel()
    t.join(timeout=2.0)
    assert cancelled_at.get("result") == "cancelled"
    latency_ms = int((cancelled_at["mono"] - req) * 1000)
    assert latency_ms >= 0
    assert latency_ms < 500  # 步间控制点，应远快于 0.5s
    cancelled_at["cancel_to_checkpoint_ms"] = latency_ms
