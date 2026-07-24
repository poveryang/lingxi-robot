"""LLM 客户端：本地 Qwen2.5（子进程）优先 + DeepSeek 远端回退。

- live 模式：调用后端，响应写穿到本地缓存（为降级 Level 2 积累弹药）；
- cached 模式：只读缓存，完全离线——现场演示的保底开关；
- 统一走 JSON 模式，调用方负责 Schema 校验。
- LINGXI_LLM_BACKEND=auto|local|remote（默认 auto）：本地 ready 用 local，
  否则 remote；local 超时/空/非 JSON 仅远端回退一次，不并发双发。
"""

from __future__ import annotations

import hashlib
import json
import os
import time as _time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

from lingxi.agent.local_llm import (
    LOCAL_MODEL_NAME,
    LocalLLMError,
    backend_preference,
    get_local_llm_service,
)

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_CACHE_DIR = REPO_ROOT / "artifacts" / "logs" / "llm_cache"
LOCAL_MAX_NEW_TOKENS = int(os.environ.get("LINGXI_LOCAL_LLM_MAX_NEW_TOKENS", "256"))


class LLMCacheMiss(Exception):
    """cached 模式下未命中缓存。"""


class LLMInvalidResponse(Exception):
    """模型连续返回空/非 JSON 内容。"""


def _is_valid_json(content) -> bool:
    if not content or not str(content).strip():
        return False
    try:
        json.loads(content)
        return True
    except (ValueError, TypeError):
        return False


def _strip_md_fence(content: str) -> str:
    text = (content or "").strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    text = "\n".join(lines).strip()
    if text.lower().startswith("json"):
        text = text[4:].lstrip()
    return text


class LLMClient:
    def __init__(
        self,
        model: Optional[str] = None,
        mode: Optional[str] = None,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        temperature: float = 0.0,
        logger=None,
        local_service=None,
        start_local: bool | None = None,
        enable_cache: bool = True,
    ):
        self.model = model or os.environ.get("LINGXI_LLM_MODEL", "deepseek-v4-flash")
        self.mode = mode or os.environ.get("LINGXI_LLM_MODE", "live")
        self.temperature = temperature
        env_cache_dir = os.environ.get("LINGXI_LLM_CACHE_DIR")
        if env_cache_dir and cache_dir == DEFAULT_CACHE_DIR:
            cache_dir = Path(env_cache_dir)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.enable_cache = enable_cache
        self._client: Optional[OpenAI] = None
        self.logger = logger  # JsonlLogger | None
        self._local = local_service if local_service is not None else get_local_llm_service(
            logger=logger
        )
        if logger is not None and getattr(self._local, "logger", None) is None:
            self._local.logger = logger
        # UI 显式启动；单测默认不启真实 worker
        if start_local is None:
            start_local = True
        if start_local:
            self._local.start_async()

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(
                api_key=os.environ["DEEPSEEK_API_KEY"],
                base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            )
        return self._client

    def local_ui_status(self) -> str:
        return self._local.ui_status()

    def shutdown_local(self) -> None:
        self._local.shutdown()

    def _cache_key(self, messages: list[dict], model_tag: str) -> Path:
        payload = json.dumps(
            {"model": model_tag, "temperature": self.temperature, "messages": messages},
            ensure_ascii=False, sort_keys=True)
        return self.cache_dir / f"{hashlib.sha256(payload.encode()).hexdigest()[:24]}.json"

    def _log(self, **fields):
        if self.logger:
            safe = {
                k: v for k, v in fields.items()
                if k not in ("messages", "prompt", "api_key")
            }
            # content 仅记长度/预览截断，避免整段 prompt 入日志；保留短 raw 便于排障
            if "content" in safe and isinstance(safe["content"], str):
                c = safe["content"]
                safe["content_len"] = len(c)
                safe["content"] = c[:200]
            self.logger.log(
                "llm", "chat_json", model=self.model, mode=self.mode, **safe
            )

    def _resolve_route(self) -> str:
        """Return 'local' or 'remote' for this request (preference only)."""
        pref = backend_preference()
        if pref == "remote":
            return "remote"
        if pref == "local":
            return "local" if self._local.is_ready() else "remote"
        # auto
        return "local" if self._local.is_ready() else "remote"

    def chat_json(self, messages: list[dict], max_tokens: int = 1024) -> str:
        """JSON 模式对话，返回原始 JSON 字符串。"""
        t0 = _time.time()
        route = self._resolve_route()

        # Cache lookup: try local tag first if routing local, else remote model tag.
        # Also accept either hit so offline cache still works across backends.
        tags = (
            [LOCAL_MODEL_NAME, self.model]
            if route == "local"
            else [self.model, LOCAL_MODEL_NAME]
        )
        if self.enable_cache:
            for tag in tags:
                cache_path = self._cache_key(messages, tag)
                if cache_path.exists():
                    content = json.loads(cache_path.read_text())["content"]
                    self._log(
                        cache_hit=True,
                        latency_ms=int((_time.time() - t0) * 1000),
                        content=content,
                        backend="cache",
                        route=route,
                    )
                    return content

        if self.mode == "cached":
            raise LLMCacheMiss(
                f"缓存未命中（cached 模式）: {self._cache_key(messages, tags[0]).name}"
            )

        if route == "local":
            try:
                return self._chat_local(messages, t0)
            except LocalLLMError as e:
                return self._chat_remote_once(
                    messages, max_tokens=max_tokens, t0=t0,
                    fallback_reason=e.reason,
                    fallback_detail=e.detail,
                )
            except LLMInvalidResponse as e:
                return self._chat_remote_once(
                    messages, max_tokens=max_tokens, t0=t0,
                    fallback_reason="invalid_local_json",
                    fallback_detail=str(e)[:120],
                )

        # Remote primary (starting / failed / remote preference)
        local_state = self._local.state
        reason = None
        if backend_preference() != "remote" and local_state != "ready":
            reason = f"local_{local_state}" if local_state else "local_unavailable"
        return self._chat_remote(
            messages, max_tokens=max_tokens, t0=t0,
            backend_label="remote" if reason is None else "remote_fallback",
            fallback_reason=reason,
            allow_retry=True,
        )

    def _chat_local(self, messages: list[dict], t0: float) -> str:
        result = self._local.generate(
            messages,
            max_new_tokens=LOCAL_MAX_NEW_TOKENS,
            temperature=self.temperature,
        )
        content = _strip_md_fence(result.content)
        if not _is_valid_json(content):
            self._log(
                cache_hit=False,
                backend="local",
                invalid_response=True,
                latency_ms=int((_time.time() - t0) * 1000),
                ttft_ms=result.ttft_ms,
                model_latency_ms=result.latency_ms,
                worker_pid=result.worker_pid,
                gpu_index=result.gpu_index,
                content=repr(content)[:80],
            )
            raise LLMInvalidResponse(
                f"本地模型返回空/非 JSON 内容: {repr(content)[:80]}"
            )
        if self.enable_cache:
            cache_path = self._cache_key(messages, LOCAL_MODEL_NAME)
            cache_path.write_text(json.dumps(
                {"content": content, "model": LOCAL_MODEL_NAME, "usage": None},
                ensure_ascii=False, indent=1))
        self._log(
            cache_hit=False,
            backend="local",
            latency_ms=int((_time.time() - t0) * 1000),
            ttft_ms=result.ttft_ms,
            model_latency_ms=result.latency_ms,
            worker_pid=result.worker_pid,
            gpu_index=result.gpu_index,
            content=content,
        )
        return content

    def _chat_remote_once(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        t0: float,
        fallback_reason: str,
        fallback_detail: str = "",
    ) -> str:
        """Single remote attempt after local failure (no silent multi-retry)."""
        return self._chat_remote(
            messages,
            max_tokens=max_tokens,
            t0=t0,
            backend_label="remote_fallback",
            fallback_reason=fallback_reason,
            fallback_detail=fallback_detail,
            allow_retry=False,
        )

    def _chat_remote(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        t0: float,
        backend_label: str,
        fallback_reason: str | None,
        fallback_detail: str = "",
        allow_retry: bool,
    ) -> str:
        content = None
        resp = None
        attempts = 2 if allow_retry else 1
        for attempt in range(attempts):
            send = messages if attempt == 0 else messages + [
                {"role": "user",
                 "content": "上一次输出为空。必须输出符合 Schema 的非空 JSON 对象。"}]
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=send,
                response_format={"type": "json_object"},
                temperature=self.temperature,
                max_tokens=max_tokens,
            )
            content = resp.choices[0].message.content
            if _is_valid_json(content):
                break
            self._log(
                cache_hit=False, invalid_response=True, attempt=attempt,
                content=repr(content), backend=backend_label,
                fallback_reason=fallback_reason,
            )
        else:
            raise LLMInvalidResponse(
                f"模型连续返回空/非 JSON 内容: {repr(content)[:80]}"
            )

        if self.enable_cache:
            cache_path = self._cache_key(messages, self.model)
            cache_path.write_text(json.dumps(
                {"content": content, "model": resp.model,
                 "usage": resp.usage.total_tokens if resp.usage else None},
                ensure_ascii=False, indent=1))
        self._log(
            cache_hit=False,
            latency_ms=int((_time.time() - t0) * 1000),
            tokens=resp.usage.total_tokens if resp.usage else None,
            content=content,
            backend=backend_label,
            fallback_reason=fallback_reason,
            fallback_detail=(fallback_detail or None),
            worker_pid=self._local.worker_pid,
            gpu_index=getattr(self._local, "gpu_index", None),
        )
        return content
