"""Qwen2.5 local LLM worker manager (subprocess + JSONL, no TCP).

Uses the isolated Transformers venv from LOCAL-LLM-01-B. Never imports
transformers/torch into the main process. At most one controlled restart
per service session after a crash; then stable remote fallback.
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_MODEL = Path("/data/yjunj/archived/models/Qwen2.5-7B-Instruct")
DEFAULT_PYTHON = Path("/data/yjunj/.cache/lingxi-local-llm-01-b/venv/bin/python")
DEFAULT_WORKER = REPO_ROOT / "scripts" / "local_llm_worker.py"
DEFAULT_GPU = "1"
DEFAULT_TIMEOUT_S = 45.0
LOCAL_MODEL_NAME = "qwen2.5-7b-instruct-local"

# UI-facing status labels (task card)
UI_READY = "本地语言模型就绪"
UI_STARTING = "本地模型启动中，暂用远端"
UI_UNAVAILABLE = "本地模型不可用，暂用远端"
UI_DISABLED = ""  # remote-only / explicitly off — no banner


@dataclass
class LocalGenerateResult:
    content: str
    ttft_ms: Optional[int]
    latency_ms: int
    worker_pid: Optional[int]
    gpu_index: str


class LocalLLMError(Exception):
    """Local worker not usable for this request."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        super().__init__(reason if not detail else f"{reason}:{detail}")


def backend_preference() -> str:
    raw = (os.environ.get("LINGXI_LLM_BACKEND") or "auto").strip().lower()
    if raw in ("local", "remote", "auto"):
        return raw
    return "auto"


def _pytest_active() -> bool:
    return bool(os.environ.get("PYTEST_CURRENT_TEST")) or ("pytest" in sys.modules)


class LocalLLMService:
    """Process-wide local worker lifecycle."""

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        python_bin: Path | None = None,
        worker_script: Path | None = None,
        gpu_index: str | None = None,
        timeout_s: float | None = None,
        logger=None,
        auto_register_atexit: bool = True,
    ):
        self.model_path = Path(
            model_path
            or os.environ.get("LINGXI_LOCAL_LLM_MODEL", str(DEFAULT_MODEL))
        )
        self.python_bin = Path(
            python_bin
            or os.environ.get("LINGXI_LOCAL_LLM_PYTHON", str(DEFAULT_PYTHON))
        )
        self.worker_script = Path(
            worker_script
            or os.environ.get("LINGXI_LOCAL_LLM_WORKER", str(DEFAULT_WORKER))
        )
        self.gpu_index = str(
            gpu_index
            if gpu_index is not None
            else os.environ.get("LINGXI_LOCAL_LLM_GPU", DEFAULT_GPU)
        )
        self.timeout_s = float(
            timeout_s
            if timeout_s is not None
            else os.environ.get("LINGXI_LOCAL_LLM_TIMEOUT_S", DEFAULT_TIMEOUT_S)
        )
        self.logger = logger
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._state = "idle"  # idle|starting|ready|failed|stopped
        self._error: str = ""
        self._pid: int | None = None
        self._restarts_used = 0
        self._max_restarts = 1
        self._pending: dict[str, dict[str, Any]] = {}
        self._stdout_buf = ""
        self._atexit_registered = False
        if auto_register_atexit:
            atexit.register(self.shutdown)
            self._atexit_registered = True

    # ---- observability ----
    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def error_summary(self) -> str:
        with self._lock:
            return self._error

    @property
    def worker_pid(self) -> int | None:
        with self._lock:
            return self._pid

    def ui_status(self) -> str:
        pref = backend_preference()
        if pref == "remote":
            return UI_DISABLED
        st = self.state
        if st == "ready":
            return UI_READY
        if st == "starting":
            return UI_STARTING
        if st in ("failed", "stopped"):
            return UI_UNAVAILABLE
        # idle and never started
        if pref == "local":
            return UI_UNAVAILABLE
        return UI_DISABLED

    def _log(self, kind: str, **fields):
        if self.logger:
            # Never log prompts / API keys
            safe = {
                k: v for k, v in fields.items()
                if k not in ("messages", "content", "prompt", "api_key")
            }
            self.logger.log(
                "llm", kind,
                backend="local",
                worker_pid=self._pid,
                gpu_index=self.gpu_index,
                state=self._state,
                **safe,
            )

    # ---- lifecycle ----
    def should_autostart(self) -> bool:
        pref = backend_preference()
        if pref == "remote":
            return False
        if os.environ.get("LINGXI_LOCAL_LLM_DISABLE", "").lower() in (
            "1", "true", "yes",
        ):
            return False
        if _pytest_active() and os.environ.get(
            "LINGXI_LOCAL_LLM_ALLOW_IN_TESTS", ""
        ).lower() not in ("1", "true", "yes"):
            return False
        if not self.model_path.is_dir():
            return False
        if not self.python_bin.is_file():
            return False
        if not self.worker_script.is_file():
            return False
        return True

    def start_async(self) -> None:
        """Background warm-up; never blocks the UI thread on model load."""
        if not self.should_autostart():
            with self._lock:
                if self._state == "idle":
                    if not self.model_path.is_dir():
                        self._state = "failed"
                        self._error = f"model_path_missing:{self.model_path}"
                    elif backend_preference() == "remote":
                        self._state = "stopped"
                        self._error = "backend=remote"
                    elif _pytest_active():
                        self._state = "stopped"
                        self._error = "disabled_in_pytest"
                    else:
                        self._state = "failed"
                        self._error = "autostart_preconditions_failed"
                    self._log("local_worker_skip", error=self._error)
            return
        with self._lock:
            if self._state in ("starting", "ready"):
                return
            self._state = "starting"
            self._error = ""
        threading.Thread(
            target=self._boot_worker, name="lingxi-local-llm-boot", daemon=True
        ).start()

    def _child_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.gpu_index
        env["LINGXI_LOCAL_LLM_MODEL"] = str(self.model_path)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        # Worker must not see remote credentials
        for key in list(env):
            upper = key.upper()
            if upper in (
                "DEEPSEEK_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
            ) or upper.endswith("_API_KEY"):
                env.pop(key, None)
        return env

    def _boot_worker(self) -> None:
        try:
            self._spawn_locked()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._state = "failed"
                self._error = f"start_failed:{exc}"
                self._proc = None
                self._pid = None
            self._log("local_worker_failed", error=self._error)

    def _spawn_locked(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            self._state = "starting"
            self._error = ""
            self._pending.clear()
            argv = [str(self.python_bin), str(self.worker_script)]
            proc = subprocess.Popen(
                argv,
                cwd=str(REPO_ROOT),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=self._child_env(),
                start_new_session=True,
            )
            self._proc = proc
            self._pid = proc.pid
            self._log("local_worker_starting", pid=proc.pid)

        # Wait for ready / fatal on stdout (boot can take ~60s)
        deadline = time.time() + max(120.0, self.timeout_s * 3)
        assert proc.stdout is not None
        while time.time() < deadline:
            if proc.poll() is not None:
                err = self._drain_stderr(proc)
                with self._lock:
                    self._state = "failed"
                    self._error = f"worker_exit_before_ready:rc={proc.returncode}:{err[:300]}"
                    self._proc = None
                self._log("local_worker_failed", error=self._error)
                return
            line = proc.stdout.readline()
            if not line:
                time.sleep(0.05)
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            mtype = msg.get("type")
            if mtype == "ready":
                with self._lock:
                    self._state = "ready"
                    self._error = ""
                    self._pid = int(msg.get("pid") or proc.pid)
                self._reader = threading.Thread(
                    target=self._read_loop, args=(proc,),
                    name="lingxi-local-llm-reader", daemon=True,
                )
                self._reader.start()
                self._log("local_worker_ready", pid=self._pid)
                return
            if mtype == "fatal":
                with self._lock:
                    self._state = "failed"
                    self._error = str(msg.get("error") or "fatal")
                    self._proc = None
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
                self._log("local_worker_failed", error=self._error)
                return
        with self._lock:
            self._state = "failed"
            self._error = "ready_timeout"
            if self._proc is proc:
                self._proc = None
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
        self._log("local_worker_failed", error=self._error)

    @staticmethod
    def _drain_stderr(proc: subprocess.Popen) -> str:
        try:
            if proc.stderr is None:
                return ""
            # Non-blocking-ish: worker usually exits after writing
            return (proc.stderr.read() or "")[-1000:]
        except Exception:  # noqa: BLE001
            return ""

    def _read_loop(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") != "result":
                    continue
                rid = msg.get("id")
                with self._lock:
                    slot = self._pending.get(rid) if rid else None
                    if slot is not None:
                        slot["msg"] = msg
                        slot["event"].set()
        finally:
            rc = proc.poll()
            with self._lock:
                if self._proc is proc:
                    # Unexpected death
                    if self._state == "ready":
                        self._error = f"worker_crashed:rc={rc}"
                        self._state = "failed"
                        self._proc = None
                        self._pid = None
                        for slot in self._pending.values():
                            slot["msg"] = {
                                "type": "result", "ok": False,
                                "error": "worker_crashed",
                            }
                            slot["event"].set()
                        self._pending.clear()
                        self._log("local_worker_crashed", error=self._error)
                        self._maybe_restart_unlocked()

    def _maybe_restart_unlocked(self) -> None:
        """Caller holds lock. At most one controlled restart per session."""
        if self._restarts_used >= self._max_restarts:
            self._log("local_worker_no_more_restarts", restarts=self._restarts_used)
            return
        if backend_preference() == "remote":
            return
        self._restarts_used += 1
        self._state = "starting"
        self._error = ""
        self._log("local_worker_restart", attempt=self._restarts_used)
        threading.Thread(
            target=self._boot_worker, name="lingxi-local-llm-restart", daemon=True
        ).start()

    def ensure_restart_after_crash(self) -> None:
        """Public hook used by tests; mirrors crash path restart policy."""
        with self._lock:
            if self._state == "failed" and self._restarts_used < self._max_restarts:
                self._maybe_restart_unlocked()

    def is_ready(self) -> bool:
        with self._lock:
            if self._state != "ready" or self._proc is None:
                return False
            if self._proc.poll() is not None:
                return False
            return True

    def generate(
        self,
        messages: list[dict],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> LocalGenerateResult:
        if not self.is_ready():
            raise LocalLLMError("not_ready", self.state)

        rid = uuid.uuid4().hex
        event = threading.Event()
        slot: dict[str, Any] = {"event": event, "msg": None}
        req = {
            "type": "generate",
            "id": rid,
            "messages": messages,
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
        }
        with self._lock:
            proc = self._proc
            if proc is None or proc.stdin is None or proc.poll() is not None:
                raise LocalLLMError("not_ready", "process_gone")
            self._pending[rid] = slot
            try:
                proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except Exception as exc:  # noqa: BLE001
                self._pending.pop(rid, None)
                raise LocalLLMError("write_failed", str(exc)) from exc

        wait_s = self.timeout_s if timeout_s is None else float(timeout_s)
        ok = event.wait(wait_s)
        with self._lock:
            self._pending.pop(rid, None)
        if not ok:
            raise LocalLLMError("timeout", f">{wait_s}s")
        msg = slot.get("msg") or {}
        if not msg.get("ok"):
            raise LocalLLMError("worker_error", str(msg.get("error") or "unknown"))
        content = msg.get("content")
        if content is None:
            content = ""
        return LocalGenerateResult(
            content=str(content),
            ttft_ms=msg.get("ttft_ms"),
            latency_ms=int(msg.get("latency_ms") or 0),
            worker_pid=self.worker_pid,
            gpu_index=self.gpu_index,
        )

    def shutdown(self) -> None:
        with self._lock:
            proc = self._proc
            self._state = "stopped"
            self._proc = None
            self._pid = None
            for slot in self._pending.values():
                slot["msg"] = {
                    "type": "result", "ok": False, "error": "shutdown",
                }
                slot["event"].set()
            self._pending.clear()
        if proc is None:
            return
        try:
            if proc.stdin and proc.poll() is None:
                proc.stdin.write(
                    json.dumps({"type": "shutdown"}, ensure_ascii=False) + "\n"
                )
                proc.stdin.flush()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
            try:
                proc.wait(timeout=2)
            except Exception:  # noqa: BLE001
                pass
        self._log("local_worker_shutdown")


_SERVICE: LocalLLMService | None = None
_SERVICE_LOCK = threading.Lock()


def get_local_llm_service(logger=None) -> LocalLLMService:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = LocalLLMService(logger=logger)
        elif logger is not None and _SERVICE.logger is None:
            _SERVICE.logger = logger
        return _SERVICE


def reset_local_llm_service_for_tests() -> None:
    """Unit-test helper: tear down singleton."""
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is not None:
            try:
                _SERVICE.shutdown()
            except Exception:  # noqa: BLE001
                pass
            _SERVICE = None
