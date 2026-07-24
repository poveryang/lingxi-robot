from __future__ import annotations

import os

import pytest

from tests.dialogue_eval_runner import run_dialogue_eval

pytestmark = pytest.mark.llm


def test_dialogue_eval_runner_live_or_cached():
    """同一入口支持 live/cached；live 出报告不硬失败，cached 做硬断言。"""
    mode = os.environ.get("LINGXI_DIALOGUE_EVAL_MODE", "live").strip().lower()
    if mode not in ("live", "cached"):
        mode = "live"
    strict = mode == "cached"
    result = run_dialogue_eval(mode=mode, strict=strict)

    assert result.total_cases == 14
    assert result.total_turns > 0
    assert result.report_md and result.report_json
