"""PACKAGE-05：inspect 一等动作与旁路清理回归。"""

from __future__ import annotations

import inspect as pyinspect

import numpy as np

import lingxi.dialogue.manager as manager_mod
import lingxi.execution.orchestrator as orchestrator_mod
from lingxi.agent.planner import make_plan
from lingxi.agent.schemas import (
    ActionType, IntentType, ObjectQuery, TargetQuery, TaskSpec, UserIntent,
)
from lingxi.dialogue.manager import DialogueManager
from lingxi.scene.catalog import PACKAGE_IDS
from lingxi.scene.registry import SCENES
from lingxi.scene.world_model import build_snapshot
from lingxi.simulation.package_scene import BIN_LAYOUT, INSPECT_PLATFORM_XY, PACKAGE_LAYOUT


class FakeParser:
    def __init__(self, intents: list[UserIntent]):
        self._intents = list(intents)

    def parse(self, *args, **kwargs):
        if not self._intents:
            raise AssertionError("FakeParser intents exhausted")
        return self._intents.pop(0)


def _package_snapshot():
    positions = {oid: np.array([x, y, 0.045]) for oid, (x, y) in PACKAGE_LAYOUT.items()}
    positions.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
    positions["inspect_platform_01"] = np.array([INSPECT_PLATFORM_XY[0], INSPECT_PLATFORM_XY[1], 0.0])
    return build_snapshot(positions)


def test_taskspec_inspect_plan_contains_no_place_steps():
    snap = _package_snapshot()
    goal = make_plan(
        manager_mod.TaskGoal(ActionType.INSPECT, "package_01"),
        snap,
    )
    assert [step.skill for step in goal.steps] == ["inspect"]
    assert all("place" not in step.skill for step in goal.steps)


def test_package_pick_place_defaults_to_gentle():
    """质检成品盒默认轻柔轨迹，减轻密排夹散。"""
    snap = _package_snapshot()
    plan = make_plan(
        manager_mod.TaskGoal(ActionType.PLACE_ON, "package_01", "inspect_platform_01"),
        snap,
    )
    assert all(s.args.get("gentle") for s in plan.steps if "gentle" in s.args)
    assert "轻拿轻放" in plan.explanation
    plan_in = make_plan(
        manager_mod.TaskGoal(ActionType.PLACE_IN, "package_01", "ok_bin_01"),
        snap,
    )
    assert plan_in.steps[0].args.get("gentle") is True


def test_phrase_each_qc_uses_all_matching_and_never_routes():
    intent = UserIntent(
        intent=IntentType.TASK,
        tasks=[
            TaskSpec(
                action=ActionType.INSPECT,
                object_query=ObjectQuery(category="box"),
                all_matching=True,
            )
        ],
    )
    dm = DialogueManager(parser=FakeParser([intent]), scene=SCENES["package"])
    turn = dm.handle("逐个质检", _package_snapshot())
    assert len(turn.goals) == len(PACKAGE_IDS)
    for goal in turn.goals:
        assert goal.action == ActionType.INSPECT
        assert goal.target_id is None
        plan = make_plan(goal, _package_snapshot())
        assert [step.skill for step in plan.steps] == ["inspect"]
        assert all("place" not in step.skill for step in plan.steps)


def test_compound_place_on_platform_then_inspect_all_matching():
    """逐个上平台质检 → 按件交错 place_on→inspect，而非先堆满平台。"""
    intent = UserIntent(
        intent=IntentType.TASK,
        tasks=[
            TaskSpec(
                action=ActionType.PLACE_ON,
                object_query=ObjectQuery(category="box"),
                reference_query=ObjectQuery(category="platform"),
                all_matching=True,
            ),
            TaskSpec(
                action=ActionType.INSPECT,
                object_query=ObjectQuery(category="box"),
                all_matching=True,
            ),
        ],
    )
    dm = DialogueManager(parser=FakeParser([intent]), scene=SCENES["package"])
    turn = dm.handle("把包装盒放到中间平台,逐个质检", _package_snapshot())
    assert turn.state.value == "ready_to_execute"
    assert len(turn.goals) == 2 * len(PACKAGE_IDS)
    # 交错：place_on, inspect, place_on, inspect, ...
    for i, oid in enumerate(PACKAGE_IDS):
        g0, g1 = turn.goals[2 * i], turn.goals[2 * i + 1]
        assert g0.action == ActionType.PLACE_ON
        assert g0.object_id == oid
        assert g0.target_id == "inspect_platform_01"
        assert g1.action == ActionType.INSPECT
        assert g1.object_id == oid
        assert g1.target_id is None


def test_explicit_inspect_overrides_pending_reference_clarify():
    """澄清参照物时再说「逐个质检」必须覆盖旧队列，不能当 clarify_answer 吞掉。"""
    stale = UserIntent(
        intent=IntentType.TASK,
        tasks=[
            TaskSpec(
                action=ActionType.PLACE_ON,
                object_query=ObjectQuery(category="box"),
                # 缺 reference → 会进入 reference 澄清
            )
        ],
    )
    # 首轮：选都要后卡在 reference 澄清（模拟日志场景）
    select_all = UserIntent(intent=IntentType.CLARIFY_ANSWER, select_all=True)
    # 次轮：LLM 误标 clarify_answer 且答不上 reference
    swallowed = UserIntent(
        intent=IntentType.CLARIFY_ANSWER,
        object_query=ObjectQuery(category="box"),
    )
    # 重解析后的正确任务
    fresh = UserIntent(
        intent=IntentType.TASK,
        tasks=[
            TaskSpec(
                action=ActionType.INSPECT,
                object_query=ObjectQuery(category="box"),
                all_matching=True,
            )
        ],
    )

    class ReparseAwareParser(FakeParser):
        def __init__(self):
            super().__init__([stale, select_all, swallowed, fresh])
            self.calls = []

        def parse(self, user_text, snapshot, awaiting_clarification=None, **kwargs):
            self.calls.append(awaiting_clarification)
            return super().parse(user_text, snapshot, awaiting_clarification=awaiting_clarification, **kwargs)

    parser = ReparseAwareParser()
    dm = DialogueManager(parser=parser, scene=SCENES["package"])
    snap = _package_snapshot()
    first = dm.handle("把包装盒放到中间平台", snap)
    assert first.state.value == "waiting_clarification"
    second = dm.handle("都要", snap)
    assert second.state.value == "waiting_clarification"
    assert dm._queue and dm._queue[0].clarify_kind == "reference"
    third = dm.handle("逐个质检", snap)
    assert len(third.goals) == len(PACKAGE_IDS)
    assert all(g.action == ActionType.INSPECT for g in third.goals)
    # 重解析时不应再带 awaiting_clarification
    assert None in parser.calls


def test_package_qc_side_route_removed_from_schema_manager_orchestrator():
    assert "process" not in TaskSpec.model_fields
    assert not hasattr(manager_mod.DialogueManager, "_handle_package_process_intent")
    assert not any(name.startswith("_PACKAGE_QC_") for name in dir(manager_mod))
    src = pyinspect.getsource(orchestrator_mod.Orchestrator.start_standing)
    assert "package_qc" not in src


def test_inspect_then_route_ok_left_ng_right_by_is_ng():
    """逐个上平台质检+分盒：每件 place_on→inspect→place_in(ok|ng)。"""
    from lingxi.scene.catalog import is_ng

    intent = UserIntent(
        intent=IntentType.TASK,
        tasks=[
            TaskSpec(
                action=ActionType.PLACE_ON,
                object_query=ObjectQuery(category="box"),
                reference_query=ObjectQuery(category="platform"),
                all_matching=True,
            ),
            TaskSpec(
                action=ActionType.INSPECT,
                object_query=ObjectQuery(category="box"),
                all_matching=True,
            ),
            TaskSpec(
                action=ActionType.PLACE_IN,
                object_query=ObjectQuery(category="box", is_ng=False),
                target_query=TargetQuery(position_hint="left"),
                all_matching=True,
            ),
            TaskSpec(
                action=ActionType.PLACE_IN,
                object_query=ObjectQuery(category="box", is_ng=True),
                target_query=TargetQuery(position_hint="right"),
                all_matching=True,
            ),
        ],
    )
    dm = DialogueManager(parser=FakeParser([intent]), scene=SCENES["package"])
    turn = dm.handle(
        "放到中间平台逐个质检，OK放左边，否则放右边", _package_snapshot())
    assert turn.state.value == "ready_to_execute"
    assert len(turn.goals) == 3 * len(PACKAGE_IDS)
    for i, oid in enumerate(PACKAGE_IDS):
        g_on, g_ins, g_bin = turn.goals[3 * i: 3 * i + 3]
        assert g_on.action == ActionType.PLACE_ON and g_on.object_id == oid
        assert g_on.target_id == "inspect_platform_01"
        assert g_ins.action == ActionType.INSPECT and g_ins.object_id == oid
        assert g_bin.action == ActionType.PLACE_IN and g_bin.object_id == oid
        assert g_bin.target_id == ("ng_bin_01" if is_ng(oid) else "ok_bin_01")
