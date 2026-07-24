from __future__ import annotations

from tests.dialogue_eval_runner import run_dialogue_eval


def test_dialogue_eval_cached_regression():
    """默认回归：cached 重放应可直接验 14 个对话用例。"""
    result = run_dialogue_eval(mode="cached", strict=True)
    assert result.total_cases == 14
    assert result.total_turns == 27
    assert result.report_md and result.report_json
