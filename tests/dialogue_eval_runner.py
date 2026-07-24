"""对话评测运行器：加载 YAML 用例，执行断言并落盘报告。

说明：
- 本模块不修改业务逻辑，只驱动现有 DialogueManager + Planner 前置校验语义。
- 支持 live/cached 两模式，共用同一套断言器代码。
- outcome 分类器为单一函数 `classify_outcome()`，规则见其 docstring。
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from lingxi.agent.planner import PlanAlreadySatisfied, PlanError, make_plan
from lingxi.dialogue.manager import DialogueManager, DialogueState, DialogueTurn, TaskGoal
from lingxi.scene import catalog as scene_catalog
from lingxi.scene.registry import SCENES
from lingxi.scene.world_model import build_snapshot, half_height
from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT

REPO_ROOT = Path(__file__).resolve().parents[1]
CASES_PATH = REPO_ROOT / "tests" / "fixtures" / "dialogue_eval_cases.yaml"
REPORT_DIR = REPO_ROOT / "artifacts" / "logs" / "dialogue-eval"
EVAL_CACHE_DIR = REPO_ROOT / "tests" / "fixtures" / "dialogue_eval_cache"

Outcome = Literal["act", "ask", "refuse", "teach", "chat", "unclassified"]


class DialogueEvalCacheMissing(RuntimeError):
    """cached 回归时缺少必要缓存。"""


@dataclass
class ClassifiedTurn:
    outcome: Outcome
    ask_about: str | None = None
    reason: str | None = None


@dataclass
class TurnActual:
    outcome: Outcome
    goals: list[dict[str, Any]]
    ask_about: str | None
    reason: str | None
    reply: str
    held_after: str | None
    manager_state: str
    planner_errors: list[str] = field(default_factory=list)


@dataclass
class TurnResult:
    turn_index: int
    say: str
    expect: dict[str, Any]
    actual: TurnActual
    passed: bool
    failures: list[str]


@dataclass
class CaseResult:
    case_id: str
    title: str
    passed: bool
    turns: list[TurnResult]


@dataclass
class EvalResult:
    mode: str
    strict: bool
    total_cases: int
    passed_cases: int
    total_turns: int
    passed_turns: int
    case_results: list[CaseResult]
    reason_record_items: list[dict[str, Any]]
    report_md: str
    report_json: str

    @property
    def case_pass_rate(self) -> float:
        if self.total_cases == 0:
            return 0.0
        return self.passed_cases / self.total_cases

    @property
    def turn_pass_rate(self) -> float:
        if self.total_turns == 0:
            return 0.0
        return self.passed_turns / self.total_turns


class DeskCaseSandbox:
    """轻量桌面状态沙箱：跨轮更新快照，不依赖仿真执行。"""

    def __init__(self) -> None:
        self.initial_positions = {
            oid: np.array([x, y, CUBE_HALF], dtype=np.float64)
            for oid, (x, y) in OBJECT_LAYOUT.items()
        }
        self.initial_positions.update({
            bid: np.array([x, y, 0.0], dtype=np.float64)
            for bid, (x, y) in BIN_LAYOUT.items()
        })
        self.positions = {k: v.copy() for k, v in self.initial_positions.items()}
        self.grasped_id: str | None = None
        self._in_bin_counter = {bid: 0 for bid in BIN_LAYOUT}

    def snapshot(self) -> list[dict]:
        return build_snapshot(self.positions, grasped_id=self.grasped_id)

    def apply_goals(self, goals: list[TaskGoal]) -> None:
        for goal in goals:
            action = goal.action.value
            oid = goal.object_id
            tid = goal.target_id
            if action == "pick":
                self.grasped_id = oid
                continue
            if action == "place_in" and tid:
                self.grasped_id = None
                idx = self._in_bin_counter.get(tid, 0)
                self._in_bin_counter[tid] = idx + 1
                base = self.positions[tid]
                self.positions[oid] = np.array(
                    [base[0] + 0.02 * (idx % 2), base[1] + 0.02 * (idx // 2), 0.03],
                    dtype=np.float64,
                )
                continue
            if action == "place_on_table":
                self.grasped_id = None
                self.positions[oid] = self.initial_positions[oid].copy()
                continue
            if action == "place_next_to" and tid:
                self.grasped_id = None
                ref = self.positions[tid]
                self.positions[oid] = np.array(
                    [ref[0], ref[1] + 0.07, half_height(oid) + 0.015], dtype=np.float64
                )
                continue
            if action == "place_on" and tid:
                self.grasped_id = None
                ref = self.positions[tid]
                self.positions[oid] = np.array(
                    [ref[0], ref[1], ref[2] + half_height(tid) + half_height(oid) + 0.012],
                    dtype=np.float64,
                )


def classify_outcome(
    *,
    turn: DialogueTurn,
    manager: DialogueManager,
    accepted_goals: list[TaskGoal],
    planner_errors: list[str],
    effective_reply: str,
    knowledge_written: bool,
) -> ClassifiedTurn:
    """把一轮结果映射到 outcome（单一函数，规则确定性）：

    1) `accepted_goals` 非空 → act
    2) 等待澄清/确认态（WAITING_*）→ ask（ask_about 从澄清维度映射）
    3) 存在前置校验失败（turn.precondition.ok=False）→ refuse（reason=precondition.reason）
    4) goals 全被规划前置拒绝（planner_errors 且 accepted_goals 为空）→ refuse(reason=plan_guard)
    5) 文本命中拒绝语义（找不到/能力边界/无法理解）→ refuse（规则映射）
    6) 本轮发生属性写入（catalog 运行时覆盖层变化）→ teach
    7) 其余且无可执行 goals → chat
    8) 若仍无法落类 → unclassified
    """

    if accepted_goals:
        return ClassifiedTurn(outcome="act")

    state = turn.state
    if state in (DialogueState.WAITING_OVD_CONFIRM, DialogueState.WAITING_LEARN_CONFIRM):
        return ClassifiedTurn(outcome="ask", ask_about="confirm")
    if state == DialogueState.WAITING_CLARIFICATION:
        clarify_kind = manager._queue[0].clarify_kind if manager._queue else ""
        if clarify_kind in ("object", "reference"):
            ask_about = "object"
        elif clarify_kind == "target":
            ask_about = "target"
        elif "对吗" in effective_reply or "是不是" in effective_reply:
            ask_about = "confirm"
        else:
            ask_about = "object"
        return ClassifiedTurn(outcome="ask", ask_about=ask_about)

    if turn.precondition is not None and not turn.precondition.ok:
        return ClassifiedTurn(outcome="refuse", reason=turn.precondition.reason or "precondition")

    if planner_errors:
        return ClassifiedTurn(outcome="refuse", reason="plan_guard")

    if _looks_like_not_found(effective_reply):
        return ClassifiedTurn(outcome="refuse", reason="not_found")
    if _looks_like_unsupported(effective_reply):
        return ClassifiedTurn(outcome="refuse", reason="unsupported")
    if _looks_like_parse_error(effective_reply):
        return ClassifiedTurn(outcome="refuse", reason="parse_error")

    if knowledge_written:
        return ClassifiedTurn(outcome="teach")
    if not turn.goals:
        return ClassifiedTurn(outcome="chat")
    return ClassifiedTurn(outcome="unclassified")


def _looks_like_not_found(reply: str) -> bool:
    return ("没有找到" in reply) or ("没找到" in reply)


def _looks_like_unsupported(reply: str) -> bool:
    markers = ("没办法", "不能", "不支持", "只能")
    return any(m in reply for m in markers)


def _looks_like_parse_error(reply: str) -> bool:
    markers = ("没有理解", "没太理解", "换一种说法", "缓存未命中")
    return any(m in reply for m in markers)


def _is_cache_miss_reply(reply: str) -> bool:
    return "离线模式下没有这句话的缓存" in reply or "缓存未命中" in reply


def _overlay_snapshot() -> dict[str, dict[str, Any]]:
    return deepcopy(getattr(scene_catalog, "_ATTRIBUTE_OVERLAY", {}))


def _goal_to_dict(goal: TaskGoal) -> dict[str, Any]:
    return {"action": goal.action.value, "object": goal.object_id, "target": goal.target_id}


def _goal_tuple(item: dict[str, Any]) -> tuple[str, str, str | None]:
    return (str(item["action"]), str(item["object"]), item.get("target"))


def _assert_turn(expect: dict[str, Any], actual: TurnActual) -> list[str]:
    failures: list[str] = []

    if "outcome" in expect and actual.outcome != expect["outcome"]:
        failures.append(f"outcome 期望={expect['outcome']} 实际={actual.outcome}")

    if "goals" in expect:
        expected_goals = [dict(g) for g in expect["goals"]]
        if actual.goals != expected_goals:
            failures.append(f"goals 期望={expected_goals} 实际={actual.goals}")

    if "goals_unordered" in expect:
        expected = sorted(_goal_tuple(g) for g in expect["goals_unordered"])
        got = sorted(_goal_tuple(g) for g in actual.goals)
        if got != expected:
            failures.append(f"goals_unordered 期望={expected} 实际={got}")

    if "ask_about" in expect and actual.ask_about != expect["ask_about"]:
        failures.append(f"ask_about 期望={expect['ask_about']} 实际={actual.ask_about}")

    if "reason" in expect and actual.reason != expect["reason"]:
        failures.append(f"reason 期望={expect['reason']} 实际={actual.reason}")

    if "reply_contains" in expect:
        for marker in expect["reply_contains"]:
            if marker not in actual.reply:
                failures.append(f"reply_contains 缺失关键词={marker!r}")

    if "held_after" in expect and actual.held_after != expect["held_after"]:
        failures.append(f"held_after 期望={expect['held_after']} 实际={actual.held_after}")

    return failures


def _maybe_reason_record_item(
    *,
    case_id: str,
    turn_index: int,
    expect: dict[str, Any],
    actual: TurnActual,
) -> dict[str, Any] | None:
    if not expect.get("reason_record"):
        return None
    return {
        "case_id": case_id,
        "turn_index": turn_index,
        "outcome": actual.outcome,
        "actual_reason": actual.reason,
        "reply": actual.reply,
    }


def _load_cases() -> list[dict[str, Any]]:
    payload = yaml.safe_load(CASES_PATH.read_text(encoding="utf-8"))
    return list(payload.get("cases") or [])


def run_dialogue_eval(*, mode: Literal["live", "cached"], strict: bool) -> EvalResult:
    previous_llm_mode = os.environ.get("LINGXI_LLM_MODE")
    previous_cache_dir = os.environ.get("LINGXI_LLM_CACHE_DIR")
    os.environ["LINGXI_LLM_MODE"] = mode
    os.environ["LINGXI_LLM_CACHE_DIR"] = str(EVAL_CACHE_DIR)
    try:
        cases = _load_cases()
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        EVAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        report_md = REPORT_DIR / f"report-{timestamp}-{mode}.md"
        report_json = REPORT_DIR / f"report-{timestamp}-{mode}.json"

        case_results: list[CaseResult] = []
        reason_record_items: list[dict[str, Any]] = []
        cache_miss_items: list[tuple[str, int, str]] = []
        total_turns = 0
        passed_turns = 0

        for case in cases:
            scene_catalog.clear_taught_attributes()
            dm = DialogueManager(scene=SCENES["desk"])
            sandbox = DeskCaseSandbox()
            case_turns: list[TurnResult] = []

            for idx, turn_spec in enumerate(case["turns"], start=1):
                total_turns += 1
                say = str(turn_spec["say"])
                expect = dict(turn_spec.get("expect") or {})
                snapshot = sandbox.snapshot()
                overlay_before = _overlay_snapshot()
                turn = dm.handle(say, snapshot)
                overlay_after = _overlay_snapshot()
                knowledge_written = overlay_before != overlay_after
                if mode == "cached" and _is_cache_miss_reply(turn.reply):
                    cache_miss_items.append((case["id"], idx, say))

                accepted_goals: list[TaskGoal] = []
                planner_errors: list[str] = []
                for goal in turn.goals:
                    try:
                        make_plan(goal, snapshot)
                        accepted_goals.append(goal)
                    except PlanAlreadySatisfied as e:
                        planner_errors.append(str(e))
                    except PlanError as e:
                        planner_errors.append(str(e))

                if planner_errors and not accepted_goals:
                    effective_reply = "\n".join(planner_errors)
                elif planner_errors:
                    effective_reply = turn.reply + "\n" + "\n".join(planner_errors)
                else:
                    effective_reply = turn.reply

                classified = classify_outcome(
                    turn=turn,
                    manager=dm,
                    accepted_goals=accepted_goals,
                    planner_errors=planner_errors,
                    effective_reply=effective_reply,
                    knowledge_written=knowledge_written,
                )
                sandbox.apply_goals(accepted_goals)
                actual = TurnActual(
                    outcome=classified.outcome,
                    goals=[_goal_to_dict(g) for g in accepted_goals],
                    ask_about=classified.ask_about,
                    reason=classified.reason,
                    reply=effective_reply,
                    held_after=sandbox.grasped_id,
                    manager_state=turn.state.value,
                    planner_errors=planner_errors,
                )
                failures = _assert_turn(expect, actual)

                reason_item = _maybe_reason_record_item(
                    case_id=case["id"], turn_index=idx, expect=expect, actual=actual
                )
                if reason_item is not None:
                    reason_record_items.append(reason_item)

                passed = len(failures) == 0
                if passed:
                    passed_turns += 1
                case_turns.append(
                    TurnResult(
                        turn_index=idx,
                        say=say,
                        expect=expect,
                        actual=actual,
                        passed=passed,
                        failures=failures,
                    )
                )

            case_passed = all(t.passed for t in case_turns)
            case_results.append(
                CaseResult(
                    case_id=case["id"],
                    title=case["title"],
                    passed=case_passed,
                    turns=case_turns,
                )
            )

        result = EvalResult(
            mode=mode,
            strict=strict,
            total_cases=len(case_results),
            passed_cases=sum(1 for c in case_results if c.passed),
            total_turns=total_turns,
            passed_turns=passed_turns,
            case_results=case_results,
            reason_record_items=reason_record_items,
            report_md=str(report_md),
            report_json=str(report_json),
        )

        _write_reports(result, report_md=report_md, report_json=report_json)
        if mode == "cached" and cache_miss_items:
            samples = "；".join(f"{cid}#T{tid}（{say}）" for cid, tid, say in cache_miss_items[:3])
            raise DialogueEvalCacheMissing(
                f"cached 回归缺少 fixture 缓存（目录：{EVAL_CACHE_DIR}）。请先运行 "
                "`LINGXI_DIALOGUE_EVAL_MODE=live LINGXI_LLM_MODE=live "
                "uv run pytest -q tests/llm/test_dialogue_eval.py -m llm --override-ini addopts=` "
                "刷新并提交 tests/fixtures/dialogue_eval_cache/。"
                f"未命中示例：{samples}"
            )
        if strict:
            _raise_if_failed(result)
        return result
    finally:
        if previous_llm_mode is None:
            os.environ.pop("LINGXI_LLM_MODE", None)
        else:
            os.environ["LINGXI_LLM_MODE"] = previous_llm_mode
        if previous_cache_dir is None:
            os.environ.pop("LINGXI_LLM_CACHE_DIR", None)
        else:
            os.environ["LINGXI_LLM_CACHE_DIR"] = previous_cache_dir


def _write_reports(result: EvalResult, *, report_md: Path, report_json: Path) -> None:
    lines: list[str] = []
    lines.append(f"# Dialogue Eval Report ({result.mode})")
    lines.append("")
    lines.append(f"- 总用例: {result.total_cases}")
    lines.append(f"- 通过用例: {result.passed_cases}")
    lines.append(f"- 用例通过率: {result.case_pass_rate:.2%}")
    lines.append(f"- 总轮次: {result.total_turns}")
    lines.append(f"- 通过轮次: {result.passed_turns}")
    lines.append(f"- 轮次通过率: {result.turn_pass_rate:.2%}")
    lines.append("")
    lines.append("## 逐用例逐轮（期望 vs 实际）")
    lines.append("")

    for case in result.case_results:
        status = "PASS" if case.passed else "FAIL"
        lines.append(f"### {case.case_id}｜{case.title}｜{status}")
        lines.append("")
        for turn in case.turns:
            mark = "PASS" if turn.passed else "FAIL"
            lines.append(f"- Turn {turn.turn_index} [{mark}]")
            lines.append(f"  - 用户: {turn.say}")
            lines.append(
                f"  - 期望: `{json.dumps(turn.expect, ensure_ascii=False, sort_keys=True)}`"
            )
            lines.append(
                f"  - 实际: `{json.dumps(asdict(turn.actual), ensure_ascii=False, sort_keys=True)}`"
            )
            if turn.failures:
                lines.append(f"  - 失败: {' | '.join(turn.failures)}")
        lines.append("")

    lines.append("## 全部实际回复原文")
    lines.append("")
    for case in result.case_results:
        lines.append(f"### {case.case_id}")
        for turn in case.turns:
            lines.append(f"- T{turn.turn_index}: {turn.actual.reply}")
        lines.append("")

    lines.append("## reason_record 实际 slug 汇总")
    lines.append("")
    if result.reason_record_items:
        for item in result.reason_record_items:
            lines.append(
                f"- {item['case_id']}#T{item['turn_index']}: "
                f"outcome={item['outcome']} reason={item['actual_reason']}"
            )
    else:
        lines.append("- （无 reason_record 项）")
    lines.append("")

    report_md.write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "mode": result.mode,
        "strict": result.strict,
        "total_cases": result.total_cases,
        "passed_cases": result.passed_cases,
        "case_pass_rate": result.case_pass_rate,
        "total_turns": result.total_turns,
        "passed_turns": result.passed_turns,
        "turn_pass_rate": result.turn_pass_rate,
        "case_results": [
            {
                "case_id": case.case_id,
                "title": case.title,
                "passed": case.passed,
                "turns": [
                    {
                        "turn_index": turn.turn_index,
                        "say": turn.say,
                        "expect": turn.expect,
                        "actual": asdict(turn.actual),
                        "passed": turn.passed,
                        "failures": turn.failures,
                    }
                    for turn in case.turns
                ],
            }
            for case in result.case_results
        ],
        "reason_record_items": result.reason_record_items,
        "report_md": str(result.report_md),
    }
    report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _raise_if_failed(result: EvalResult) -> None:
    failed_items = []
    for case in result.case_results:
        for turn in case.turns:
            if not turn.passed:
                failed_items.append(
                    f"{case.case_id}#T{turn.turn_index}: {'; '.join(turn.failures)}"
                )
    if failed_items:
        msg = "\n".join(failed_items[:40])
        raise AssertionError(
            f"cached 模式硬断言失败，共 {len(failed_items)} 项\n{msg}"
        )
