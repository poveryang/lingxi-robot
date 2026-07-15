"""ControlHandle 暂停/恢复/取消语义的单元测试。"""

import threading
import time

import pytest

from lingxi.skills.base import ControlHandle, SkillCancelled


def test_checkpoint_passes_by_default():
    ControlHandle().checkpoint()  # 不应阻塞或抛异常


def test_cancel_raises():
    h = ControlHandle()
    h.request_cancel()
    with pytest.raises(SkillCancelled):
        h.checkpoint()


def test_pause_blocks_until_resume():
    h = ControlHandle()
    h.request_pause()
    passed = threading.Event()

    def worker():
        h.checkpoint()
        passed.set()

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    time.sleep(0.15)
    assert not passed.is_set(), "暂停期间 checkpoint 不应放行"
    h.resume()
    assert passed.wait(timeout=1.0), "恢复后应立即放行"


def test_cancel_while_paused_raises():
    h = ControlHandle()
    h.request_pause()
    outcome = {}

    def worker():
        try:
            h.checkpoint()
            outcome["result"] = "passed"
        except SkillCancelled:
            outcome["result"] = "cancelled"

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    time.sleep(0.1)
    h.request_cancel()
    t.join(timeout=1.0)
    assert outcome.get("result") == "cancelled"


def test_reset_clears_state():
    h = ControlHandle()
    h.request_cancel()
    h.reset()
    h.checkpoint()  # 不应抛异常
