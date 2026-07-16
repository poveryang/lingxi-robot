"""统一观测日志：全链路 JSONL，一个会话一个文件，方便事后排查。

记录格式：{"ts": 秒, "source": llm|dialogue|exec|ui, "kind": ..., 其余字段}
来源约定：
  llm      LLM 调用（模型、缓存命中、延迟、原始输出）
  dialogue 对话轮次（用户原文、解析意图、回复、状态迁移、耗时）
  exec     执行事件与技能结果（编排器）
  ui       界面动作（按钮、重置）
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LOG_DIR = REPO_ROOT / "artifacts" / "logs"


class JsonlLogger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._f = open(path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def log(self, source: str, kind: str, **fields):
        rec = {"ts": round(time.time(), 3), "source": source, "kind": kind, **fields}
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()

    def close(self):
        with self._lock:
            self._f.close()


def new_session_logger(prefix: str = "session") -> JsonlLogger:
    return JsonlLogger(LOG_DIR / f"{prefix}_{int(time.time())}.jsonl")


class NullLogger:
    path: Optional[Path] = None

    def log(self, *args, **kwargs):
        pass

    def close(self):
        pass
