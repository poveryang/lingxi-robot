"""会话日志目录与迁移行为测试。"""

from __future__ import annotations

import json
import re
from pathlib import Path

from lingxi import obs


def test_new_session_logger_uses_injected_base_dir(tmp_path: Path):
    logger = obs.new_session_logger(base_dir=tmp_path)
    try:
        assert logger.path.parent == tmp_path
        assert logger.path.parent.exists()
        assert re.fullmatch(
            r"session_\d{8}_\d{6}_[0-9a-f]{6}\.jsonl",
            logger.path.name,
        )
    finally:
        logger.close()


def test_logger_writes_compatible_jsonl_record(tmp_path: Path):
    logger = obs.new_session_logger(base_dir=tmp_path)
    try:
        logger.log("ui", "click", x=1)
    finally:
        logger.close()

    lines = logger.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert isinstance(rec["ts"], (int, float))
    assert rec["source"] == "ui"
    assert rec["kind"] == "click"
    assert rec["x"] == 1


def test_new_session_logger_names_are_unique(tmp_path: Path):
    a = obs.new_session_logger(base_dir=tmp_path)
    b = obs.new_session_logger(base_dir=tmp_path)
    try:
        assert a.path.name != b.path.name
    finally:
        a.close()
        b.close()


def test_migrate_legacy_session_logs_is_idempotent(tmp_path: Path):
    root = tmp_path / "root"
    dest = tmp_path / "dest"
    root.mkdir()
    (root / "ui_a.jsonl").write_text('{"ok": 1}\n', encoding="utf-8")
    (root / "session_b.jsonl").write_text('{"ok": 2}\n', encoding="utf-8")
    (root / "notes.txt").write_text("ignore", encoding="utf-8")

    moved_first = obs.migrate_legacy_session_logs(root, dest)
    assert moved_first == 2
    assert (dest / "ui_a.jsonl").is_file()
    assert (dest / "session_b.jsonl").is_file()
    assert not (root / "ui_a.jsonl").exists()
    assert not (root / "session_b.jsonl").exists()
    assert (root / "notes.txt").is_file()

    moved_second = obs.migrate_legacy_session_logs(root, dest)
    assert moved_second == 0


def test_new_session_logger_default_base_dir(monkeypatch, tmp_path: Path):
    fake_log_dir = tmp_path / "logs"
    monkeypatch.setattr(obs, "LOG_DIR", fake_log_dir)

    logger = obs.new_session_logger()
    try:
        assert logger.path.parent == fake_log_dir / "sessions"
    finally:
        logger.close()
