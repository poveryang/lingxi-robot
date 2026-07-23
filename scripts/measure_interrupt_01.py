#!/usr/bin/env python3
"""INTERRUPT-01：可重复测量（无真实麦克风）——关键词、fake interrupt、checkpoint 延迟。"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "logs" / "interrupt-01"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    # 跑专用单测并捕获摘要
    cmd = [
        str(ROOT / ".venv" / "bin" / "python"), "-m", "pytest", "-q",
        "tests/unit/test_interrupt_01.py",
        "tests/unit/test_control_handle.py",
        "--override-ini", "addopts=",
    ]
    proc = subprocess.run(
        cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    (OUT / "pytest_interrupt.stdout").write_text(proc.stdout, encoding="utf-8")
    (OUT / "pytest_interrupt.stderr").write_text(proc.stderr, encoding="utf-8")

    # 直接测量一组 cancel→ack（进程内）
    sys.path.insert(0, str(ROOT / "src"))
    from collections import deque
    import threading
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from lingxi.ui import app as ui_app
    from lingxi.dialogue.manager import CANCEL_ACK, _looks_like_cancel
    from lingxi.skills.base import ControlHandle, SkillCancelled

    samples = []
    for _ in range(5):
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
        app._tts_out = deque(["x.mp3"])
        app._tts_gen = 0
        app._tts_stop_token = 0
        app._tts_stop_token_sent = 0
        app._last_cancel_metrics = {}
        app._last_reply = ""
        app.dm = SimpleNamespace(clear_ovd=MagicMock())

        class FakeOrch:
            state = SimpleNamespace(value="executing")

            def cancel(self):
                return True

            def snapshot(self):
                return []

        app.orch = FakeOrch()
        m = app.request_interrupt(source="measure", publish_ack=True)
        samples.append({
            "cancel_to_tts_stop_ms": m.get("cancel_to_tts_stop_ms"),
            "cancel_to_plan_req_ms": int(
                (m["plan_cancel_requested"] - m["cancel_received"]) * 1000)
            if m.get("plan_cancel_requested") is not None else None,
            "cancel_to_ui_ack_ms": m.get("cancel_to_ui_ack_ms"),
        })

    # checkpoint 延迟
    handle = ControlHandle()
    done = {}

    def worker():
        try:
            while True:
                handle.checkpoint()
                time.sleep(0.001)
        except SkillCancelled:
            done["mono"] = time.monotonic()

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    time.sleep(0.03)
    req = time.monotonic()
    handle.request_cancel()
    th.join(timeout=2.0)
    checkpoint_ms = int((done["mono"] - req) * 1000) if "mono" in done else None

    keywords = {k: _looks_like_cancel(k) for k in (
        "停", "停止", "等一下", "取消", "先别动", "停止抓挂锁", "暂停")}

    report = {
        "pytest_returncode": proc.returncode,
        "pytest_tail": "\n".join(proc.stdout.strip().splitlines()[-8:]),
        "cancel_keyword_checks": keywords,
        "cancel_ack": CANCEL_ACK,
        "interrupt_samples_ms": samples,
        "checkpoint_cancel_ms": checkpoint_ms,
        "browser_audio_hardware_latency_ms": "unknown",
        "vad_browser_push_without_timer": "unknown",
        "wall_s": round(time.monotonic() - t0, 3),
    }
    (OUT / "measure.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "ok": proc.returncode == 0,
        "checkpoint_cancel_ms": checkpoint_ms,
        "sample0": samples[0] if samples else None,
    }, ensure_ascii=False))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
