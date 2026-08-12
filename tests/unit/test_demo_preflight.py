"""DEMO-01-A：demo_preflight 纯单元测试（不启仿真、不占 GPU 长动作）。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/demo_preflight.py"


def _load_preflight():
    spec = importlib.util.spec_from_file_location("demo_preflight", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pf():
    return _load_preflight()


def test_item_rejects_unknown_status(pf):
    with pytest.raises(ValueError):
        pf._item("x", "ok", {})


def test_aggregate_priority(pf):
    assert pf.aggregate([{"status": "passed"}, {"status": "passed"}]) == "passed"
    assert pf.aggregate([{"status": "passed"}, {"status": "blocked"}]) == "blocked"
    assert pf.aggregate(
        [{"status": "blocked"}, {"status": "failed"}, {"status": "passed"}]
    ) == "failed"


def test_recording_25fps_check(pf):
    item = pf.check_recording_25fps()
    assert item["name"] == "recording_25fps"
    assert item["status"] == "passed"
    assert item["evidence"]["DELIVERY_FPS"] == 25


def test_runbook_7min_gate_present(pf):
    item = pf.check_runbook_7min_gate()
    assert item["status"] == "passed"
    assert item["evidence"]["exists"] is True
    assert Path(item["evidence"]["path"]).name == "demo.mp4"


def test_default_model_is_desk_v4_not_rubiks(pf):
    item = pf.check_default_model_desk_v4()
    assert item["status"] == "passed"
    assert item["evidence"]["desk_default_path_present"] is True
    assert item["evidence"]["rubiks_path_in_registry"] is False


def test_yoloe_warmup_entry_is_public(pf):
    item = pf.check_yoloe_warmup_entry()
    assert item["name"] == "yoloe_warmup_entry"
    assert item["evidence"]["warmup_callable"] is True
    # 权重缺失时允许 failed（环境问题）；存在则必须 passed
    weights = Path(item["evidence"]["weights"])
    if weights.is_file():
        assert item["status"] == "passed"
    else:
        assert item["status"] == "failed"


def test_asr_tts_public_constructors(pf):
    asr = pf.check_asr_available()
    tts = pf.check_tts_available()
    assert asr["name"] == "asr_available"
    assert tts["name"] == "tts_available"
    assert asr["status"] == "passed"
    assert tts["status"] == "passed"
    assert asr["evidence"]["loaded"] is False  # 预检不得懒加载模型


def test_pt_not_in_git(pf):
    item = pf.check_pt_not_in_git()
    assert item["status"] == "passed"
    assert item["evidence"]["tracked_pt"] == []


def test_run_preflight_schema(pf, tmp_path, monkeypatch):
    """结构化输出：顶层 status + checks[].name/status/evidence。"""
    report = pf.run_preflight()
    assert report["status"] in ("passed", "failed", "blocked")
    assert isinstance(report["checks"], list) and report["checks"]
    for item in report["checks"]:
        assert set(item) >= {"name", "status", "evidence"}
        assert item["status"] in ("passed", "failed", "blocked")

    out = tmp_path / "preflight.json"
    code = pf.main(["--out", str(out)])
    assert out.is_file()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["status"] == report["status"]
    assert code == (0 if saved["status"] == "passed" else 1)


def test_required_paths_fails_when_missing(pf, tmp_path, monkeypatch):
    monkeypatch.setattr(pf, "REPO", tmp_path)
    item = pf.check_required_paths()
    assert item["status"] == "failed"
    assert item["evidence"]["missing"]
