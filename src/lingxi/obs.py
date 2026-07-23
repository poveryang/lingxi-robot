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
import secrets
import threading
import time
from datetime import datetime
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


def migrate_legacy_session_logs(root: Path, dest: Path) -> int:
    """迁移散落在根目录的 legacy 会话日志到独立目录（幂等）。"""
    root = Path(root)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    moved = 0
    for pattern in ("ui_*.jsonl", "session_*.jsonl"):
        for src in root.glob(pattern):
            if not src.is_file():
                continue
            target = dest / src.name
            if target.exists():
                continue
            src.replace(target)
            moved += 1
    return moved


def new_session_logger(prefix: str = "session", base_dir: Path | None = None) -> JsonlLogger:
    if base_dir is None:
        base_dir = LOG_DIR / "sessions"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = secrets.token_hex(3)
    return JsonlLogger(Path(base_dir) / f"{prefix}_{ts}_{uid}.jsonl")


class NullLogger:
    path: Optional[Path] = None

    def log(self, *args, **kwargs):
        pass

    def close(self):
        pass
