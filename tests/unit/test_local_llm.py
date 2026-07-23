"""LOCAL-LLM-02：fake JSONL worker 单元测试（绝不加载 GPU / 真实模型）。"""

from __future__ import annotations

import json
import os
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from lingxi.agent import local_llm as local_mod
from lingxi.agent.llm_client import LLMClient, LLMInvalidResponse, _is_valid_json
from lingxi.agent.local_llm import (
    UI_READY,
    UI_STARTING,
    UI_UNAVAILABLE,
    LocalLLMError,
    LocalLLMService,
    reset_local_llm_service_for_tests,
)


FAKE_WORKER = textwrap.dedent(
    r"""
    import json, os, sys, time

    ready_delay = float(os.environ.get("FAKE_READY_DELAY", "0"))
    mode = os.environ.get("FAKE_WORKER_MODE", "ok")
    if ready_delay:
        time.sleep(ready_delay)
    if mode == "fail_boot":
        print(json.dumps({"type": "fatal", "error": "boot_boom"}), flush=True)
        sys.exit(3)
    print(json.dumps({
        "type": "ready",
        "pid": os.getpid(),
        "gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "model_path": "fake",
    }), flush=True)

    crash_after = os.environ.get("FAKE_CRASH_AFTER_N")
    n = 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("type") == "shutdown":
            break
        if req.get("type") != "generate":
            continue
        n += 1
        if crash_after and n > int(crash_after):
            sys.exit(9)
        rid = req.get("id")
        if mode == "timeout":
            time.sleep(float(os.environ.get("FAKE_TIMEOUT_SLEEP", "5")))
        if mode == "invalid":
            content = "NOT_JSON"
        elif mode == "empty":
            content = ""
        else:
            content = json.dumps({
                "intent": "task",
                "tasks": [{
                    "action": "place_in",
                    "object_query": {"category": "banana"},
                    "target_query": {"position_hint": "right"},
                }],
                "reply_text": "",
            }, ensure_ascii=False)
        gen_delay = float(os.environ.get("FAKE_GEN_DELAY", "0"))
        if gen_delay:
            time.sleep(gen_delay)
        print(json.dumps({
            "type": "result",
            "id": rid,
            "ok": True,
            "content": content,
            "ttft_ms": 12,
            "latency_ms": 34,
        }), flush=True)
    """
).lstrip()


@pytest.fixture(autouse=True)
def _isolate_local_service(tmp_path, monkeypatch):
    reset_local_llm_service_for_tests()
    # Force pytest gate off for these tests; we use fake worker only.
    monkeypatch.setenv("LINGXI_LOCAL_LLM_ALLOW_IN_TESTS", "1")
    monkeypatch.setenv("LINGXI_LLM_BACKEND", "auto")
    monkeypatch.delenv("LINGXI_LOCAL_LLM_DISABLE", raising=False)
    # Fake model dir so should_autostart passes path check
    model_dir = tmp_path / "fake-model"
    model_dir.mkdir()
    monkeypatch.setenv("LINGXI_LOCAL_LLM_MODEL", str(model_dir))
    worker = tmp_path / "fake_worker.py"
    worker.write_text(FAKE_WORKER, encoding="utf-8")
    monkeypatch.setenv("LINGXI_LOCAL_LLM_WORKER", str(worker))
    monkeypatch.setenv("LINGXI_LOCAL_LLM_PYTHON", sys.executable)
    monkeypatch.setenv("LINGXI_LOCAL_LLM_GPU", "1")
    monkeypatch.setenv("LINGXI_LOCAL_LLM_TIMEOUT_S", "2")
    yield
    reset_local_llm_service_for_tests()


def _wait_state(svc: LocalLLMService, want: str, timeout: float = 5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if svc.state == want:
            return
        time.sleep(0.02)
    raise AssertionError(f"want state={want}, got={svc.state}, err={svc.error_summary}")


def test_ready_uses_local_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_WORKER_MODE", "ok")
    logs: list[dict] = []

    class L:
        def log(self, source, kind, **fields):
            logs.append({"source": source, "kind": kind, **fields})

    svc = LocalLLMService(
        model_path=Path(os.environ["LINGXI_LOCAL_LLM_MODEL"]),
        python_bin=Path(sys.executable),
        worker_script=Path(os.environ["LINGXI_LOCAL_LLM_WORKER"]),
        gpu_index="1",
        timeout_s=2.0,
        logger=L(),
        auto_register_atexit=False,
    )
    svc.start_async()
    _wait_state(svc, "ready")
    assert svc.ui_status() == UI_READY
    assert svc.worker_pid is not None

    client = LLMClient(
        logger=L(), local_service=svc, start_local=False,
        cache_dir=tmp_path / "cache",
    )
    # Avoid remote: patch resolve to ensure local path is taken
    raw = client.chat_json([{"role": "user", "content": "把香蕉放进右边的盒子"}])
    assert _is_valid_json(raw)
    data = json.loads(raw)
    assert data["intent"] == "task"
    local_logs = [x for x in logs if x.get("backend") == "local" and x.get("kind") == "chat_json"]
    assert local_logs
    assert "messages" not in local_logs[-1]
    assert local_logs[-1].get("gpu_index") == "1"
    assert local_logs[-1].get("worker_pid") == svc.worker_pid
    # log must not contain secrets
    blob = json.dumps(logs)
    assert "DEEPSEEK" not in blob
    assert "sk-" not in blob
    svc.shutdown()
    assert svc.state == "stopped"


def test_starting_routes_remote(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_READY_DELAY", "3")
    monkeypatch.setenv("LINGXI_LOCAL_LLM_TIMEOUT_S", "1")
    logs: list[dict] = []

    class L:
        def log(self, source, kind, **fields):
            logs.append({"source": source, "kind": kind, **fields})

    svc = LocalLLMService(
        model_path=Path(os.environ["LINGXI_LOCAL_LLM_MODEL"]),
        python_bin=Path(sys.executable),
        worker_script=Path(os.environ["LINGXI_LOCAL_LLM_WORKER"]),
        timeout_s=1.0,
        logger=L(),
        auto_register_atexit=False,
    )
    svc.start_async()
    # Immediately starting
    time.sleep(0.05)
    assert svc.state == "starting"
    assert svc.ui_status() == UI_STARTING

    client = LLMClient(
        logger=L(), local_service=svc, start_local=False,
        cache_dir=tmp_path / "cache", mode="live",
    )
    called = {"n": 0}

    def fake_create(**kwargs):
        called["n"] += 1
        content = json.dumps({"intent": "chitchat", "reply_text": "ok"})

        class Msg:
            pass

        class Choice:
            message = Msg()

        Choice.message.content = content

        class Resp:
            choices = [Choice()]
            model = "deepseek-v4-flash"
            usage = type("U", (), {"total_tokens": 3})()

        return Resp()

    client._client = type("C", (), {"chat": type("Ch", (), {
        "completions": type("Co", (), {"create": staticmethod(fake_create)})()
    })()})()
    out = client.chat_json([{"role": "user", "content": "你好"}])
    assert json.loads(out)["intent"] == "chitchat"
    assert called["n"] == 1
    fb = [x for x in logs if x.get("backend") == "remote_fallback"]
    assert fb
    assert fb[-1].get("fallback_reason") == "local_starting"
    svc.shutdown()


def test_timeout_and_invalid_single_remote_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_WORKER_MODE", "invalid")
    logs: list[dict] = []

    class L:
        def log(self, source, kind, **fields):
            logs.append({"source": source, "kind": kind, **fields})

    svc = LocalLLMService(
        model_path=Path(os.environ["LINGXI_LOCAL_LLM_MODEL"]),
        python_bin=Path(sys.executable),
        worker_script=Path(os.environ["LINGXI_LOCAL_LLM_WORKER"]),
        timeout_s=2.0,
        logger=L(),
        auto_register_atexit=False,
    )
    svc.start_async()
    _wait_state(svc, "ready")
    client = LLMClient(
        logger=L(), local_service=svc, start_local=False,
        cache_dir=tmp_path / "cache",
    )
    calls = {"n": 0}

    def fake_create(**kwargs):
        calls["n"] += 1
        content = json.dumps({"intent": "chitchat", "reply_text": "fallback"})

        class Msg:
            pass

        class Choice:
            message = Msg()

        Choice.message.content = content

        class Resp:
            choices = [Choice()]
            model = "deepseek-v4-flash"
            usage = type("U", (), {"total_tokens": 2})()

        return Resp()

    client._client = type("C", (), {"chat": type("Ch", (), {
        "completions": type("Co", (), {"create": staticmethod(fake_create)})()
    })()})()
    out = client.chat_json([{"role": "user", "content": "x"}])
    assert json.loads(out)["reply_text"] == "fallback"
    assert calls["n"] == 1  # 远端仅一次，无静默重试
    reasons = [x.get("fallback_reason") for x in logs if x.get("backend") == "remote_fallback"]
    assert "invalid_local_json" in reasons
    svc.shutdown()

    # timeout path
    reset_local_llm_service_for_tests()
    monkeypatch.setenv("FAKE_WORKER_MODE", "timeout")
    monkeypatch.setenv("FAKE_TIMEOUT_SLEEP", "3")
    monkeypatch.setenv("LINGXI_LOCAL_LLM_TIMEOUT_S", "0.3")
    logs.clear()
    svc2 = LocalLLMService(
        model_path=Path(os.environ["LINGXI_LOCAL_LLM_MODEL"]),
        python_bin=Path(sys.executable),
        worker_script=Path(os.environ["LINGXI_LOCAL_LLM_WORKER"]),
        timeout_s=0.3,
        logger=L(),
        auto_register_atexit=False,
    )
    svc2.start_async()
    _wait_state(svc2, "ready")
    client2 = LLMClient(
        logger=L(), local_service=svc2, start_local=False,
        cache_dir=tmp_path / "cache2",
    )
    calls["n"] = 0
    client2._client = client._client
    out2 = client2.chat_json([{"role": "user", "content": "y"}])
    assert json.loads(out2)["intent"] == "chitchat"
    assert calls["n"] == 1
    assert any(x.get("fallback_reason") == "timeout" for x in logs)
    svc2.shutdown()


def test_one_controlled_restart_then_stable_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_WORKER_MODE", "ok")
    monkeypatch.setenv("FAKE_CRASH_AFTER_N", "1")
    logs: list[dict] = []

    class L:
        def log(self, source, kind, **fields):
            logs.append({"source": source, "kind": kind, **fields})

    svc = LocalLLMService(
        model_path=Path(os.environ["LINGXI_LOCAL_LLM_MODEL"]),
        python_bin=Path(sys.executable),
        worker_script=Path(os.environ["LINGXI_LOCAL_LLM_WORKER"]),
        timeout_s=2.0,
        logger=L(),
        auto_register_atexit=False,
    )
    svc.start_async()
    _wait_state(svc, "ready")
    # First generate OK
    r1 = svc.generate([{"role": "user", "content": "a"}])
    assert r1.content
    # Second generate triggers worker crash after responding? crash_after=1 means
    # after first request handled, n=1; second request n=2 > 1 → exit before reply.
    with pytest.raises(LocalLLMError):
        svc.generate([{"role": "user", "content": "b"}])
    # Wait for restart (one allowed)
    deadline = time.time() + 5
    while time.time() < deadline:
        if svc.state in ("ready", "failed", "starting"):
            if svc.state == "ready" or svc._restarts_used >= 1:
                break
        time.sleep(0.05)
    assert svc._restarts_used == 1
    # Force another crash cycle: kill and ensure no second restart beyond max
    if svc.is_ready():
        monkeypatch.setenv("FAKE_CRASH_AFTER_N", "0")  # won't affect already-spawned
        # Kill current worker to simulate second crash
        proc = svc._proc
        if proc is not None:
            proc.kill()
            proc.wait(timeout=2)
        deadline = time.time() + 3
        while time.time() < deadline and svc.state == "ready":
            time.sleep(0.05)
        # After second death, restarts_used already 1 → no more restart → failed
        deadline = time.time() + 3
        while time.time() < deadline and svc.state not in ("failed", "stopped", "starting"):
            time.sleep(0.05)
        # If a restart was already in flight from first crash, wait it out then kill again
        if svc.state == "starting":
            _wait_state(svc, "ready", timeout=5)
            proc = svc._proc
            if proc:
                proc.kill()
                proc.wait(timeout=2)
            deadline = time.time() + 3
            while time.time() < deadline and svc.state == "ready":
                time.sleep(0.05)
        assert svc.state == "failed"
        assert svc.ui_status() == UI_UNAVAILABLE
        assert svc._restarts_used >= 1
    svc.shutdown()


def test_shutdown_cleanup(tmp_path, monkeypatch):
    svc = LocalLLMService(
        model_path=Path(os.environ["LINGXI_LOCAL_LLM_MODEL"]),
        python_bin=Path(sys.executable),
        worker_script=Path(os.environ["LINGXI_LOCAL_LLM_WORKER"]),
        auto_register_atexit=False,
    )
    svc.start_async()
    _wait_state(svc, "ready")
    pid = svc.worker_pid
    assert pid
    svc.shutdown()
    assert svc.state == "stopped"
    # process should be gone
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False
    assert not alive


def test_env_backend_selection(tmp_path, monkeypatch):
    monkeypatch.setenv("LINGXI_LLM_BACKEND", "remote")
    svc = LocalLLMService(
        model_path=Path(os.environ["LINGXI_LOCAL_LLM_MODEL"]),
        python_bin=Path(sys.executable),
        worker_script=Path(os.environ["LINGXI_LOCAL_LLM_WORKER"]),
        auto_register_atexit=False,
    )
    assert svc.should_autostart() is False
    svc.start_async()
    time.sleep(0.1)
    assert svc.ui_status() == ""  # remote-only: no banner
    assert not svc.is_ready()

    monkeypatch.setenv("LINGXI_LLM_BACKEND", "local")
    # Missing model → unavailable banner
    reset_local_llm_service_for_tests()
    monkeypatch.setenv("LINGXI_LOCAL_LLM_MODEL", str(tmp_path / "missing"))
    svc2 = LocalLLMService(auto_register_atexit=False)
    svc2.start_async()
    time.sleep(0.05)
    assert svc2.ui_status() == UI_UNAVAILABLE


def test_log_redaction_no_prompt_or_key(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_WORKER_MODE", "ok")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-secret-should-not-log")
    captured: list[dict] = []

    class L:
        def log(self, source, kind, **fields):
            captured.append(fields)

    svc = LocalLLMService(
        model_path=Path(os.environ["LINGXI_LOCAL_LLM_MODEL"]),
        python_bin=Path(sys.executable),
        worker_script=Path(os.environ["LINGXI_LOCAL_LLM_WORKER"]),
        logger=L(),
        auto_register_atexit=False,
    )
    svc.start_async()
    _wait_state(svc, "ready")
    client = LLMClient(
        logger=L(), local_service=svc, start_local=False, cache_dir=tmp_path / "c"
    )
    client.chat_json([{"role": "user", "content": "把香蕉放进右边的盒子 SECRET_PROMPT"}])
    blob = json.dumps(captured, ensure_ascii=False)
    assert "SECRET_PROMPT" not in blob
    assert "sk-secret-should-not-log" not in blob
    assert "messages" not in blob
    # child env scrubbed: worker should not have key (checked via no leak in logs)
    svc.shutdown()
