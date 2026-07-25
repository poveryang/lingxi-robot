"""PACKAGE-05：inspect 一等动作与旁路清理回归。"""

from __future__ import annotations

import inspect as pyinspect

import numpy as np

import lingxi.dialogue.manager as manager_mod
import lingxi.execution.orchestrator as orchestrator_mod
from lingxi.agent.planner import make_plan
from lingxi.agent.schemas import ActionType, IntentType, ObjectQuery, TaskSpec, UserIntent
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


def test_package_qc_side_route_removed_from_schema_manager_orchestrator():
    assert "process" not in TaskSpec.model_fields
    assert not hasattr(manager_mod.DialogueManager, "_handle_package_process_intent")
    assert not any(name.startswith("_PACKAGE_QC_") for name in dir(manager_mod))
    src = pyinspect.getsource(orchestrator_mod.Orchestrator.start_standing)
    assert "package_qc" not in src
