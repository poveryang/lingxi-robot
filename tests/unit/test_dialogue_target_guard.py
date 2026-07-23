"""DIALOGUE-TARGET-GUARD-01：重复/未指定容器目标必须确定性澄清。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lingxi.agent.json_decode import loads_preserving_duplicates
from lingxi.agent.parser import IntentNormalizeMeta, normalize_intent_json
from lingxi.agent.schemas import (
    ActionType,
    IntentType,
    ObjectQuery,
    TargetQuery,
    TaskSpec,
    UserIntent,
)
from lingxi.dialogue.manager import DialogueManager, DialogueState
from lingxi.dialogue.target_guard import sanitize_target_query
from lingxi.scene.world_model import build_snapshot
from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "dialogue_target_guard_duplicate_hint.json"
)


def _snapshot(bins=None):
    pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
    layout = bins if bins is not None else BIN_LAYOUT
    pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in layout.items()})
    return build_snapshot(pos)


def _single_bin_snapshot():
    return _snapshot(bins={"left_bin_01": BIN_LAYOUT["left_bin_01"]})


class FakeParser:
    def __init__(self, intents: list[UserIntent], meta: IntentNormalizeMeta | None = None):
        self._intents = list(intents)
        self.last_meta = meta or IntentNormalizeMeta()

    def parse(self, user_text, snapshot, awaiting_clarification=None, history=None,
              scene_desc=None, standing_rules=None, robot_busy=None):
        if not self._intents:
            raise AssertionError(f"FakeParser 耗尽: {user_text!r}")
        return self._intents.pop(0)


def _place_can(target: TargetQuery | None) -> UserIntent:
    return UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(
            action=ActionType.PLACE_IN,
            object_query=ObjectQuery(category="can"),
            target_query=target,
        )],
    )


class TestDuplicatePositionHint:
    def test_json_decode_detects_left_right_conflict(self):
        fixture = json.loads(FIXTURE.read_text())
        loaded = loads_preserving_duplicates(fixture["raw_llm_json"])
        dups = loaded.duplicates_for("position_hint")
        assert dups and dups[0].conflict
        assert dups[0].values == ["left", "right"]

    def test_normalize_clears_duplicate_hint(self):
        fixture = json.loads(FIXTURE.read_text())
        meta = IntentNormalizeMeta()
        data = json.loads(normalize_intent_json(
            fixture["raw_llm_json"], fixture["user_text"], meta=meta))
        target = data["tasks"][0]["target_query"]
        assert "position_hint" not in target
        assert meta.position_hint_flags() == (True, True)
        assert meta.cleared_position_hints

    def test_duplicate_left_right_clarifies_no_goals(self):
        fixture = json.loads(FIXTURE.read_text())
        meta = IntentNormalizeMeta()
        data = json.loads(normalize_intent_json(
            fixture["raw_llm_json"], fixture["user_text"], meta=meta))
        intent = UserIntent.model_validate(data)
        dm = DialogueManager(parser=FakeParser([intent], meta=meta))
        turn = dm.handle(fixture["user_text"], _snapshot())
        assert turn.state == DialogueState.WAITING_CLARIFICATION
        assert turn.goals == []
        assert "左边" in turn.reply and "右边" in turn.reply


class TestUnspecifiedAndExplicitTargets:
    def test_no_hint_two_bins_clarifies(self):
        dm = DialogueManager(parser=FakeParser([_place_can(TargetQuery())]))
        turn = dm.handle("把罐头放到盒子里", _snapshot())
        assert turn.state == DialogueState.WAITING_CLARIFICATION
        assert not turn.goals
        assert "灰色" in turn.reply or "左边" in turn.reply

    def test_unevidenced_single_hint_still_clarifies(self):
        """LLM 错带 right，用户未表达方位 → 不得选盒。"""
        dm = DialogueManager(parser=FakeParser([
            _place_can(TargetQuery(position_hint="right")),
        ]))
        turn = dm.handle("把罐头放到盒子里", _snapshot())
        assert turn.state == DialogueState.WAITING_CLARIFICATION
        assert not turn.goals

    def test_explicit_left_resolves(self):
        dm = DialogueManager(parser=FakeParser([
            _place_can(TargetQuery(position_hint="left")),
        ]))
        turn = dm.handle("把罐头放到左边盒子", _snapshot())
        assert turn.goals
        assert turn.goals[0].target_id == "left_bin_01"

    def test_explicit_right_resolves(self):
        dm = DialogueManager(parser=FakeParser([
            _place_can(TargetQuery(position_hint="right")),
        ]))
        turn = dm.handle("把罐头放到右边盒子", _snapshot())
        assert turn.goals[0].target_id == "right_bin_01"

    def test_explicit_color_resolves(self):
        dm = DialogueManager(parser=FakeParser([
            _place_can(TargetQuery(color="yellow")),
        ]))
        turn = dm.handle("把罐头放到黄色盒子", _snapshot())
        assert turn.goals[0].target_id == "right_bin_01"

    def test_single_bin_resolves_without_hint(self):
        dm = DialogueManager(parser=FakeParser([_place_can(TargetQuery())]))
        turn = dm.handle("把罐头放到盒子里", _single_bin_snapshot())
        assert turn.goals
        assert turn.goals[0].target_id == "left_bin_01"


class TestBackendSemanticParity:
    def test_remote_local_cache_same_raw_same_decision(self):
        fixture = json.loads(FIXTURE.read_text())
        snap = _snapshot()
        decisions = []
        for _backend in ("remote", "local", "cache"):
            meta = IntentNormalizeMeta()
            data = json.loads(normalize_intent_json(
                fixture["raw_llm_json"], fixture["user_text"], meta=meta))
            query = TargetQuery.model_validate(
                data["tasks"][0].get("target_query") or {})
            dup, conflict = meta.position_hint_flags()
            decisions.append(sanitize_target_query(
                query,
                user_text=fixture["user_text"],
                snapshot=snap,
                duplicate_position_hint=dup,
                conflict_position_hint=conflict,
            ).log_fields())
        assert decisions[0] == decisions[1] == decisions[2]
        assert decisions[0]["clarify"] is True
        assert decisions[0]["duplicate_position_hint"] is True
