"""DeepSeek LLM 客户端（OpenAI 兼容接口）。

- live 模式：调用 API，响应写穿到本地缓存（为降级 Level 2 积累弹药）；
- cached 模式：只读缓存，完全离线——现场演示的保底开关；
- 统一走 JSON 模式，调用方负责 Schema 校验。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_CACHE_DIR = REPO_ROOT / "artifacts" / "logs" / "llm_cache"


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


class LLMClient:
    def __init__(
        self,
        model: Optional[str] = None,
        mode: Optional[str] = None,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        temperature: float = 0.0,
        logger=None,
    ):
        self.model = model or os.environ.get("LINGXI_LLM_MODEL", "deepseek-v4-flash")
        self.mode = mode or os.environ.get("LINGXI_LLM_MODE", "live")
        self.temperature = temperature
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client: Optional[OpenAI] = None
        self.logger = logger  # JsonlLogger | None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(
                api_key=os.environ["DEEPSEEK_API_KEY"],
                base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            )
        return self._client

    def _cache_key(self, messages: list[dict]) -> Path:
        payload = json.dumps(
            {"model": self.model, "temperature": self.temperature, "messages": messages},
            ensure_ascii=False, sort_keys=True)
        return self.cache_dir / f"{hashlib.sha256(payload.encode()).hexdigest()[:24]}.json"

    def chat_json(self, messages: list[dict], max_tokens: int = 1024) -> str:
        """JSON 模式对话，返回原始 JSON 字符串。"""
        import time as _time

        t0 = _time.time()
        cache_path = self._cache_key(messages)

        if cache_path.exists():  # live 模式也优先命中缓存，省钱且稳定
            content = json.loads(cache_path.read_text())["content"]
            self._log(cache_hit=True, latency_ms=int((_time.time() - t0) * 1000),
                      content=content)
            return content
        if self.mode == "cached":
            raise LLMCacheMiss(f"缓存未命中（cached 模式）: {cache_path.name}")

        content = None
        for attempt in range(2):  # 空/非 JSON 响应内部重试一次
            send = messages if attempt == 0 else messages + [
                # 原样重发会确定性复现空响应；注入纠偏消息打破空输出吸引子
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
            self._log(cache_hit=False, invalid_response=True, attempt=attempt,
                      content=repr(content))
        else:
            raise LLMInvalidResponse(f"模型连续返回空/非 JSON 内容: {repr(content)[:80]}")

        # 只缓存合法 JSON——坏响应一旦入缓存会永久复放
        cache_path.write_text(json.dumps(
            {"content": content, "model": resp.model,
             "usage": resp.usage.total_tokens if resp.usage else None},
            ensure_ascii=False, indent=1))
        self._log(cache_hit=False, latency_ms=int((_time.time() - t0) * 1000),
                  tokens=resp.usage.total_tokens if resp.usage else None, content=content)
        return content

    def _log(self, **fields):
        if self.logger:
            self.logger.log("llm", "chat_json", model=self.model, mode=self.mode, **fields)
