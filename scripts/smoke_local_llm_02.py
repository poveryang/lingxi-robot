#!/usr/bin/env python3
"""LOCAL-LLM-02 real smoke (GPU1 worker + optional UI boot).

Does not modify project .venv / torch. Does not open extra TCP ports beyond UI.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lingxi.agent.llm_client import LLMClient  # noqa: E402
from lingxi.agent.local_llm import (  # noqa: E402
    LocalLLMService,
    reset_local_llm_service_for_tests,
)
from lingxi.agent.parser import IntentParser  # noqa: E402


OUT = REPO / "artifacts" / "logs" / "local-llm-02"
FIXTURE = REPO / "tests" / "fixtures" / "local_llm_eval.json"
CASE_IDS = [
    "01_place_banana_right",
    "02_red_ambiguous",
    "05_on_table_last",
    "07_place_next_to",
    "14_teach_fragile",
]


def gpu_mem() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}
    rows = {}
    for line in out.strip().splitlines():
        idx, used, total = [x.strip() for x in line.split(",")]
        rows[int(idx)] = {"used_mib": int(used), "total_mib": int(total)}
    return rows


def listen_ports() -> list[str]:
    try:
        out = subprocess.check_output(["ss", "-tlnp"], text=True)
    except Exception:
        return []
    ports = []
    for line in out.splitlines():
        if "LISTEN" not in line:
            continue
        for token in line.split():
            if ":" in token and token.rsplit(":", 1)[-1].isdigit():
                ports.append(token.rsplit(":", 1)[-1])
    return sorted(set(ports))


def run_parser_smoke(out_dir: Path) -> dict:
    reset_local_llm_service_for_tests()
    os.environ.setdefault("LINGXI_LLM_BACKEND", "auto")
    os.environ.setdefault(
        "LINGXI_LOCAL_LLM_MODEL",
        "/data/yjunj/archived/models/Qwen2.5-7B-Instruct",
    )
    os.environ.setdefault("LINGXI_LOCAL_LLM_GPU", "1")
    os.environ["LINGXI_LOCAL_LLM_ALLOW_IN_TESTS"] = "1"

    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in fixture["cases"]}
    logs: list[dict] = []

    class L:
        def log(self, source, kind, **fields):
            logs.append({"source": source, "kind": kind, **fields})

    gpu_before = gpu_mem()
    ports_before = listen_ports()
    t_boot0 = time.perf_counter()
    svc = LocalLLMService(logger=L(), auto_register_atexit=False)
    svc.start_async()
    deadline = time.time() + 180
    while time.time() < deadline and svc.state not in ("ready", "failed"):
        time.sleep(0.5)
    boot_s = time.perf_counter() - t_boot0
    if svc.state != "ready":
        svc.shutdown()
        return {
            "ok": False,
            "error": svc.error_summary,
            "boot_s": boot_s,
            "gpu_before": gpu_before,
            "gpu_after_boot": gpu_mem(),
        }

    rows = []
    pid = svc.worker_pid
    try:
        client = LLMClient(
            logger=L(), local_service=svc, start_local=False,
            cache_dir=out_dir / "cache_smoke", enable_cache=False,
        )
        parser = IntentParser(client)
        for cid in CASE_IDS:
            case = by_id[cid]
            snap = fixture["snapshots"][case["snapshot"]]
            t0 = time.perf_counter()
            intent = parser.parse(
                case["user_text"],
                snap["entities"],
                snap.get("awaiting_clarification"),
                snap.get("history") or None,
                snap.get("scene_desc"),
                snap.get("standing_rules") or None,
                snap.get("robot_busy"),
            )
            e2e_s = time.perf_counter() - t0
            llm_logs = [x for x in logs if x.get("kind") == "chat_json"]
            last = llm_logs[-1] if llm_logs else {}
            rows.append({
                "id": cid,
                "schema_ok": True,
                "intent": intent.intent.value if hasattr(intent.intent, "value") else intent.intent,
                "backend": last.get("backend"),
                "e2e_s": round(e2e_s, 4),
                "ttft_ms": last.get("ttft_ms"),
                "model_latency_ms": last.get("model_latency_ms"),
                "latency_ms": last.get("latency_ms"),
                "worker_pid": last.get("worker_pid"),
                "gpu_index": last.get("gpu_index"),
            })
    finally:
        gpu_after = gpu_mem()
        ports_after = listen_ports()
        svc.shutdown()
        time.sleep(1.0)
        gpu_after_shutdown = gpu_mem()
    return {
        "ok": all(r["backend"] == "local" and r["schema_ok"] for r in rows),
        "boot_s": round(boot_s, 3),
        "cases": rows,
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "gpu_after_shutdown": gpu_after_shutdown,
        "ports_before": ports_before,
        "ports_after": ports_after,
        "ports_delta": sorted(set(ports_after) - set(ports_before)),
        "worker_pid": pid,
        "n_remote_fallback": sum(
            1 for x in logs if x.get("backend") == "remote_fallback"
        ),
    }


def run_fallback_smoke(out_dir: Path) -> dict:
    reset_local_llm_service_for_tests()
    os.environ["LINGXI_LLM_BACKEND"] = "auto"
    os.environ["LINGXI_LOCAL_LLM_MODEL"] = str(out_dir / "missing-model-path")
    os.environ["LINGXI_LOCAL_LLM_ALLOW_IN_TESTS"] = "1"
    logs: list[dict] = []

    class L:
        def log(self, source, kind, **fields):
            logs.append({"source": source, "kind": kind, **fields})

    svc = LocalLLMService(logger=L(), auto_register_atexit=False)
    svc.start_async()
    time.sleep(0.3)
    client = LLMClient(
        logger=L(), local_service=svc, start_local=False,
        cache_dir=out_dir / "cache_fb", enable_cache=False,
    )
    # Force live remote once
    raw = client.chat_json([
        {"role": "system", "content": "只输出 JSON。"},
        {"role": "user", "content": '输出 {"intent":"chitchat","reply_text":"hi"}'},
    ])
    svc.shutdown()
    fb = [x for x in logs if x.get("backend") == "remote_fallback"]
    blob = json.dumps(logs)
    return {
        "ok": bool(raw) and len(fb) >= 1,
        "ui_status": svc.ui_status(),
        "fallback_reason": fb[-1].get("fallback_reason") if fb else None,
        "remote_calls": len(fb),
        "key_leaked": ("DEEPSEEK_API_KEY" in blob) or ("sk-" in blob and "sk-secret" in blob),
        "raw_preview": (raw or "")[:120],
        "error_summary": svc.error_summary,
    }


def run_worker_kill_fallback(out_dir: Path) -> dict:
    """Ready local worker → kill it → one remote fallback; no key leak."""
    reset_local_llm_service_for_tests()
    os.environ["LINGXI_LLM_BACKEND"] = "auto"
    os.environ["LINGXI_LOCAL_LLM_MODEL"] = (
        "/data/yjunj/archived/models/Qwen2.5-7B-Instruct"
    )
    os.environ["LINGXI_LOCAL_LLM_ALLOW_IN_TESTS"] = "1"
    logs: list[dict] = []

    class L:
        def log(self, source, kind, **fields):
            logs.append({"source": source, "kind": kind, **fields})

    svc = LocalLLMService(logger=L(), auto_register_atexit=False)
    svc.start_async()
    deadline = time.time() + 180
    while time.time() < deadline and svc.state not in ("ready", "failed"):
        time.sleep(0.5)
    if svc.state != "ready":
        svc.shutdown()
        return {"ok": False, "error": svc.error_summary}

    # Controlled stop
    proc = svc._proc
    assert proc is not None
    proc.kill()
    proc.wait(timeout=5)
    time.sleep(0.5)

    client = LLMClient(
        logger=L(), local_service=svc, start_local=False,
        cache_dir=out_dir / "cache_kill", enable_cache=False,
    )
    # May be restarting once; if ready again, kill again to force remote
    if svc.is_ready():
        p2 = svc._proc
        if p2 is not None:
            p2.kill()
            p2.wait(timeout=5)
            time.sleep(0.3)
    # After one restart budget exhausted or mid-restart → remote
    deadline = time.time() + 30
    while time.time() < deadline and svc.is_ready():
        time.sleep(0.2)
    raw = client.chat_json([
        {"role": "system", "content": "只输出 JSON。"},
        {"role": "user", "content": '输出 {"intent":"chitchat","reply_text":"kill-fb"}'},
    ])
    blob = json.dumps(logs)
    fb = [x for x in logs if x.get("backend") == "remote_fallback"]
    ui = svc.ui_status()
    svc.shutdown()
    return {
        "ok": bool(raw) and len(fb) >= 1 and "kill-fb" in raw,
        "ui_status": ui,
        "fallback_reason": fb[-1].get("fallback_reason") if fb else None,
        "remote_calls": len(fb),
        "key_leaked": "sk-" in blob and "api_key" in blob.lower(),
        "raw_preview": (raw or "")[:120],
        "restarts_used": svc._restarts_used,
    }


def run_ui_boot_smoke(port: int, wait_s: float = 180.0) -> dict:
    """Boot UI subprocess; wait for local_worker_ready in fresh ui_*.jsonl."""
    reset_local_llm_service_for_tests()
    env = os.environ.copy()
    env["LINGXI_LLM_BACKEND"] = "auto"
    env["LINGXI_LOCAL_LLM_GPU"] = "1"
    env["LINGXI_LOCAL_LLM_MODEL"] = "/data/yjunj/archived/models/Qwen2.5-7B-Instruct"
    env.pop("LINGXI_LOCAL_LLM_DISABLE", None)
    env.pop("PYTEST_CURRENT_TEST", None)
    env.pop("LINGXI_LOCAL_LLM_ALLOW_IN_TESTS", None)
    gpu_before = gpu_mem()
    ports_before = listen_ports()
    log_path = OUT / "ui_boot.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = time.time()
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        ["uv", "run", "python", str(REPO / "scripts" / "run_ui.py"),
         "--port", str(port)],
        cwd=str(REPO),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    t0 = time.time()
    ready = False
    ui_up = False
    err = None
    ready_log = None
    try:
        while time.time() - t0 < wait_s:
            if proc.poll() is not None:
                err = f"ui_exit:{proc.returncode}"
                break
            try:
                import urllib.request
                urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1)
                ui_up = True
            except Exception:
                pass
            log_dir = REPO / "artifacts" / "logs"
            for p in sorted(log_dir.glob("ui_*.jsonl"), key=lambda x: x.stat().st_mtime,
                            reverse=True)[:8]:
                if p.stat().st_mtime < started_at - 2:
                    continue
                try:
                    text = p.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                if "local_worker_ready" in text:
                    ready = True
                    ready_log = str(p)
                    break
            if ui_up and ready:
                break
            time.sleep(1.0)
        gpu_mid = gpu_mem()
        ports_mid = listen_ports()
        delta = sorted(set(ports_mid) - set(ports_before))
        # UI should remain responsive while worker loads / after ready
        still_up = False
        try:
            import urllib.request
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2)
            still_up = True
        except Exception as exc:  # noqa: BLE001
            err = f"ui_unresponsive:{exc}"
        return {
            "ok": bool(ui_up and ready and still_up and proc.poll() is None),
            "ui_up": ui_up,
            "local_ready": ready,
            "still_up": still_up,
            "wait_s": round(time.time() - t0, 2),
            "ui_pid": proc.pid,
            "ready_log": ready_log,
            "gpu_before": gpu_before,
            "gpu_mid": gpu_mid,
            "gpu0_delta_mib": (
                gpu_mid.get(0, {}).get("used_mib", 0)
                - gpu_before.get(0, {}).get("used_mib", 0)
            ),
            "gpu1_used_mib": gpu_mid.get(1, {}).get("used_mib"),
            "ports_before": ports_before,
            "ports_mid": ports_mid,
            "ports_delta": delta,
            "error": err,
        }
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=30)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        log_f.close()
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ui", action="store_true")
    ap.add_argument("--ui-port", type=int, default=7862)
    ap.add_argument("--skip-parser", action="store_true")
    ap.add_argument("--skip-fallback", action="store_true")
    ap.add_argument("--skip-kill-fallback", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"ts": time.time()}

    if not args.skip_parser:
        print("== parser smoke (GPU1) ==")
        report["parser"] = run_parser_smoke(OUT)
        print(json.dumps(report["parser"], ensure_ascii=False, indent=2))

    if not args.skip_fallback:
        print("== fallback smoke ==")
        report["fallback"] = run_fallback_smoke(OUT)
        print(json.dumps(report["fallback"], ensure_ascii=False, indent=2))

    if not args.skip_kill_fallback:
        print("== worker-kill fallback smoke ==")
        report["kill_fallback"] = run_worker_kill_fallback(OUT)
        print(json.dumps(report["kill_fallback"], ensure_ascii=False, indent=2))

    if not args.skip_ui:
        print("== UI boot smoke ==")
        report["ui"] = run_ui_boot_smoke(args.ui_port)
        print(json.dumps(report["ui"], ensure_ascii=False, indent=2))

    (OUT / "smoke_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ok = all(
        report.get(k, {}).get("ok", True)
        for k in ("parser", "fallback", "kill_fallback", "ui")
        if k in report
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
