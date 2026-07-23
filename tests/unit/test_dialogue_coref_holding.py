"""DIALOG-01：手持状态前置校验 + 单数代词确定性消解。"""

from __future__ import annotations

import numpy as np

from lingxi.agent.schemas import (
    ActionType,
    IntentType,
    ObjectQuery,
    TargetQuery,
    TaskSpec,
    UserIntent,
)
from lingxi.dialogue.manager import DialogueManager, DialogueState
from lingxi.scene.world_model import build_snapshot
from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT


def _snapshot(*, grasped_id: str | None = None, single_bin: bool = False):
    pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
    bins = {"left_bin_01": BIN_LAYOUT["left_bin_01"]} if single_bin else BIN_LAYOUT
    pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in bins.items()})
    return build_snapshot(pos, grasped_id=grasped_id)


class FakeParser:
    def __init__(self, intents: list[UserIntent]):
        self._intents = list(intents)

    def parse(self, user_text, snapshot, awaiting_clarification=None, history=None,
              scene_desc=None, standing_rules=None, robot_busy=None):
        if not self._intents:
            raise AssertionError(f"FakeParser 耗尽，仍收到: {user_text!r}")
        return self._intents.pop(0)


def _task_intent(action: ActionType, *,
                 object_query: ObjectQuery | None = None,
                 target_query: TargetQuery | None = None,
                 contains_pronoun: bool = False) -> UserIntent:
    return UserIntent(
        intent=IntentType.TASK,
        contains_pronoun=contains_pronoun,
        tasks=[TaskSpec(
            action=action,
            object_query=object_query or ObjectQuery(),
            target_query=target_query,
        )],
    )


def _repeat(runner):
    first = runner()
    second = runner()
    assert first == second
    return first


def test_a1_empty_hand_pick_updates_held_from_execution_snapshot():
    def run():
        dm = DialogueManager(parser=FakeParser([
            _task_intent(ActionType.PICK, object_query=ObjectQuery(category="apple")),
            UserIntent(intent=IntentType.CHITCHAT, reply_text="收到"),
        ]))
        first = dm.handle("把苹果拿起来", _snapshot())
        dm.handle("状态同步", _snapshot(grasped_id="apple_01"))
        return (
            [(g.action.value, g.object_id, g.target_id) for g in first.goals],
            dm.interaction_state.held_object,
        )

    got = _repeat(run)
    assert got[0] == [("pick", "apple_01", None)]
    assert got[1] == "apple_01"


def test_a2_reject_pick_when_already_holding():
    def run():
        dm = DialogueManager(parser=FakeParser([
            _task_intent(ActionType.PICK, object_query=ObjectQuery(category="banana")),
        ]))
        turn = dm.handle("把香蕉拿起来", _snapshot(grasped_id="apple_01"))
        return (
            turn.goals,
            None if turn.precondition is None else (turn.precondition.ok, turn.precondition.reason),
            turn.reply,
        )

    goals, precond, reply = _repeat(run)
    assert goals == []
    assert precond == (False, "already_holding")
    assert "手里还拿着苹果" in reply


def test_a3_pronoun_place_prefers_held_object():
    def run():
        dm = DialogueManager(parser=FakeParser([
            _task_intent(
                ActionType.PLACE_IN,
                object_query=ObjectQuery(),
                target_query=TargetQuery(position_hint="left"),
                contains_pronoun=True,
            ),
            UserIntent(intent=IntentType.CHITCHAT, reply_text="收到"),
        ]))
        turn = dm.handle("把它放到左边盒子", _snapshot(grasped_id="apple_01"))
        dm.handle("状态同步", _snapshot())
        return (
            [(g.action.value, g.object_id, g.target_id) for g in turn.goals],
            [(r.object_id, r.source) for r in turn.references],
            dm.interaction_state.held_object,
        )

    goals, refs, held = _repeat(run)
    assert goals == [("place_in", "apple_01", "left_bin_01")]
    assert refs == [("apple_01", "held")]
    assert held is None


def test_a4_pronoun_drop_with_empty_hand_returns_empty_hand_precondition():
    def run():
        dm = DialogueManager(parser=FakeParser([
            _task_intent(ActionType.PLACE_ON_TABLE, contains_pronoun=True),
        ]))
        turn = dm.handle("把它放下", _snapshot())
        return (
            turn.goals,
            None if turn.precondition is None else turn.precondition.reason,
            [(r.object_id, r.source) for r in turn.references],
            turn.reply,
        )

    goals, reason, refs, reply = _repeat(run)
    assert goals == []
    assert reason == "empty_hand"
    assert refs == [(None, "none")]
    assert "现在手里没有东西" in reply


def test_a5_drop_without_object_uses_current_held_object():
    def run():
        dm = DialogueManager(parser=FakeParser([
            _task_intent(ActionType.PLACE_ON_TABLE),
            UserIntent(intent=IntentType.CHITCHAT, reply_text="收到"),
        ]))
        turn = dm.handle("放下", _snapshot(grasped_id="apple_01"))
        dm.handle("状态同步", _snapshot())
        return (
            [(g.action.value, g.object_id, g.target_id) for g in turn.goals],
            [(r.object_id, r.source) for r in turn.references],
            dm.interaction_state.held_object,
        )

    goals, refs, held = _repeat(run)
    assert goals == [("place_on_table", "apple_01", None)]
    assert refs == [("apple_01", "held")]
    assert held is None


def test_b1_pick_then_pronoun_place_resolves_to_held():
    def run():
        dm = DialogueManager(parser=FakeParser([
            _task_intent(ActionType.PICK, object_query=ObjectQuery(category="apple")),
            _task_intent(
                ActionType.PLACE_IN,
                object_query=ObjectQuery(),
                target_query=TargetQuery(position_hint="left"),
                contains_pronoun=True,
            ),
        ]))
        dm.handle("把苹果拿起来", _snapshot())
        turn = dm.handle("把它放到左边", _snapshot(grasped_id="apple_01"))
        return (
            [(g.action.value, g.object_id, g.target_id) for g in turn.goals],
            [(r.object_id, r.source) for r in turn.references],
        )

    goals, refs = _repeat(run)
    assert goals == [("place_in", "apple_01", "left_bin_01")]
    assert refs == [("apple_01", "held")]


def test_b2_recent_entity_pronoun_pick():
    def run():
        dm = DialogueManager(parser=FakeParser([
            UserIntent(intent=IntentType.CHITCHAT, reply_text="好的，我看到一个黄色的香蕉在桌上。"),
            _task_intent(ActionType.PICK, contains_pronoun=True),
        ]))
        dm.handle("看一下香蕉", _snapshot())
        turn = dm.handle("把它拿起来", _snapshot())
        return (
            dm.interaction_state.recent_entities[:1],
            [(g.action.value, g.object_id, g.target_id) for g in turn.goals],
            [(r.object_id, r.source) for r in turn.references],
        )

    recent, goals, refs = _repeat(run)
    assert recent == ["banana_01"]
    assert goals == [("pick", "banana_01", None)]
    assert refs == [("banana_01", "recent_entity")]


def test_b3_pronoun_dropback_resolves_recent_entity_even_without_holding():
    def run():
        dm = DialogueManager(parser=FakeParser([
            _task_intent(ActionType.PICK, object_query=ObjectQuery(category="apple")),
            _task_intent(ActionType.PLACE_ON_TABLE, contains_pronoun=True),
        ]))
        dm.handle("把苹果拿起来", _snapshot())
        turn = dm.handle("把它放回去", _snapshot())
        return (
            [(g.action.value, g.object_id, g.target_id) for g in turn.goals],
            [(r.object_id, r.source) for r in turn.references],
        )

    goals, refs = _repeat(run)
    assert goals == [("place_on_table", "apple_01", None)]
    assert refs == [("apple_01", "recent_entity")]


def test_b4_pronoun_without_context_asks_for_clarification():
    def run():
        dm = DialogueManager(parser=FakeParser([
            _task_intent(ActionType.PICK, contains_pronoun=True),
        ]))
        turn = dm.handle("把它拿起来", _snapshot())
        return (
            turn.state.value,
            turn.goals,
            [(r.object_id, r.source) for r in turn.references],
            turn.reply,
        )

    state, goals, refs, reply = _repeat(run)
    assert state == DialogueState.WAITING_CLARIFICATION.value
    assert goals == []
    assert refs == [(None, "none")]
    assert "你指的是哪个" in reply


def test_b5_clarified_entity_enters_recent_then_pronoun_resolves():
    def run():
        dm = DialogueManager(parser=FakeParser([
            _task_intent(
                ActionType.PLACE_IN,
                object_query=ObjectQuery(color="red"),
                target_query=TargetQuery(position_hint="left"),
            ),
            UserIntent(intent=IntentType.CLARIFY_ANSWER,
                       object_query=ObjectQuery(category="apple")),
            _task_intent(
                ActionType.PLACE_IN,
                object_query=ObjectQuery(),
                target_query=TargetQuery(),
                contains_pronoun=True,
            ),
        ]))
        first = dm.handle("把红色的东西放进左边盒子", _snapshot(single_bin=True))
        second = dm.handle("苹果", _snapshot(single_bin=True))
        third = dm.handle("把它放进盒子", _snapshot(single_bin=True))
        return (
            first.state.value,
            [(g.action.value, g.object_id, g.target_id) for g in second.goals],
            dm.interaction_state.recent_entities[:1],
            [(g.action.value, g.object_id, g.target_id) for g in third.goals],
            [(r.object_id, r.source) for r in third.references],
        )

    first_state, second_goals, recent, third_goals, third_refs = _repeat(run)
    assert first_state == DialogueState.WAITING_CLARIFICATION.value
    assert second_goals == [("place_in", "apple_01", "left_bin_01")]
    assert recent == ["apple_01"]
    assert third_goals == [("place_in", "apple_01", "left_bin_01")]
    assert third_refs == [("apple_01", "recent_entity")]
