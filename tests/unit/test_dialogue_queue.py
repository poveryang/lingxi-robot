"""对话管理器任务队列：用假 parser 覆盖复合任务 / 全选 / 澄清，不调 LLM。"""

from __future__ import annotations

import numpy as np

from lingxi.agent.schemas import (
    ActionType,
    IntentType,
    ObjectQuery,
    TaughtAttributes,
    TargetQuery,
    TaskSpec,
    UserIntent,
)
from lingxi.dialogue.manager import DialogueManager, DialogueState
from lingxi.scene.world_model import build_snapshot
from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT


def _snapshot():
    pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
    pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
    return build_snapshot(pos)


class FakeParser:
    def __init__(self, intents: list[UserIntent]):
        self._intents = list(intents)

    def parse(self, user_text, snapshot, awaiting_clarification=None, history=None,
              scene_desc=None, standing_rules=None, robot_busy=None):
        if not self._intents:
            raise AssertionError(f"FakeParser 耗尽，仍收到: {user_text!r}")
        return self._intents.pop(0)


def test_compound_two_unique_tasks():
    snap = _snapshot()
    compound = UserIntent(
        intent=IntentType.TASK,
        tasks=[
            TaskSpec(action=ActionType.PLACE_IN,
                     object_query=ObjectQuery(category="apple"),
                     target_query=TargetQuery(color="yellow")),
            TaskSpec(action=ActionType.PLACE_IN,
                     object_query=ObjectQuery(category="can"),
                     target_query=TargetQuery(position_hint="left")),
        ],
    )
    dm = DialogueManager(parser=FakeParser([compound]))
    turn = dm.handle("把苹果放到黄盒，罐头放到左边", snap)
    ids = [(g.object_id, g.target_id) for g in turn.goals]
    assert ("apple_01", "right_bin_01") in ids
    assert ("safe_can_01", "left_bin_01") in ids


def test_all_matching_expands():
    snap = _snapshot()
    intent = UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(),
                        target_query=TargetQuery(position_hint="left"),
                        all_matching=True)],
    )
    dm = DialogueManager(parser=FakeParser([intent]))
    turn = dm.handle("把所有东西都放进左边盒子", snap)
    assert len(turn.goals) == 4  # plate 可感知但不可抓


def test_merge_pick_place_dedup():
    q = ObjectQuery(category="box")
    tasks = [
        TaskSpec(action=ActionType.PICK, object_query=q),
        TaskSpec(action=ActionType.PLACE_IN, object_query=q,
                 target_query=TargetQuery(color="yellow")),
    ]
    merged = DialogueManager._merge_pick_place(tasks)
    assert len(merged) == 1
    assert merged[0].action == ActionType.PLACE_IN


def test_parse_error_degrades_gracefully():
    from lingxi.agent.parser import ParseError

    class BoomParser:
        def parse(self, *a, **k):
            raise ParseError("boom")

    dm = DialogueManager(parser=BoomParser())
    turn = dm.handle("随便说点什么", _snapshot())
    assert "换一种说法" in turn.reply


def test_correct_intent():
    snap = _snapshot()
    intent = UserIntent(intent=IntentType.CORRECT,
                        object_query=ObjectQuery(category="apple"),
                        correct_label="棒球")
    dm = DialogueManager(parser=FakeParser([intent]))
    turn = dm.handle("那个不是苹果，是棒球", snap)
    assert "棒球" in turn.reply and "记住" in turn.reply


def test_clarify_select_all_with_extra_task():
    """无色歧义时：空查询澄清 → 全选后追加桌上剩余。"""
    snap = _snapshot()
    compound = UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(),
                        target_query=TargetQuery(position_hint="left"))],
    )
    answer = UserIntent(
        intent=IntentType.CLARIFY_ANSWER, select_all=True,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(on_table=True),
                        target_query=TargetQuery(position_hint="right"),
                        all_matching=True)],
    )
    dm = DialogueManager(parser=FakeParser([compound, answer]))
    turn1 = dm.handle("把东西放进左边盒子", snap)
    assert dm.state == DialogueState.WAITING_CLARIFICATION and not turn1.goals
    turn2 = dm.handle("都移进去，然后把剩下的放到右边去", snap)
    assert len(turn2.goals) == 4


def test_explicit_new_pick_replaces_stale_clarification_queue():
    """完整新指令不能被此前待选盒子的澄清状态吞掉。"""
    stale = UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(category="banana"))],
    )
    fresh = UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(action=ActionType.PICK,
                        object_query=ObjectQuery(category="apple"))],
    )
    dm = DialogueManager(parser=FakeParser([stale, fresh]))
    first = dm.handle("把香蕉放进盒子", _snapshot())
    assert first.state == DialogueState.WAITING_CLARIFICATION

    second = dm.handle("把苹果拿起来", _snapshot())
    assert [(g.action, g.object_id) for g in second.goals] == [
        (ActionType.PICK, "apple_01")]


def test_terse_task_shaped_answer_still_clarifies_object():
    """没有动作词的“红色方块”仍可修正模型误判并回答当前澄清。"""
    ambiguous = UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(action=ActionType.PICK, object_query=ObjectQuery())],
    )
    answer = UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(action=ActionType.PICK,
                        object_query=ObjectQuery(category="apple"))],
    )
    dm = DialogueManager(parser=FakeParser([ambiguous, answer]))
    assert dm.handle("拿一个东西", _snapshot()).state == DialogueState.WAITING_CLARIFICATION
    turn = dm.handle("苹果", _snapshot())
    assert turn.goals and turn.goals[0].object_id == "apple_01"


def test_clarify_answer_empty_payload_can_infer_object_from_text():
    ambiguous = UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(color="red"),
                        target_query=TargetQuery(position_hint="right"))],
    )
    empty_answer = UserIntent(intent=IntentType.CLARIFY_ANSWER)
    dm = DialogueManager(parser=FakeParser([ambiguous, empty_answer]))
    first = dm.handle("把红色的东西放进右边的盒子", _snapshot())
    assert first.state == DialogueState.WAITING_CLARIFICATION
    second = dm.handle("果冻盒", _snapshot())
    assert [(g.action, g.object_id, g.target_id) for g in second.goals] == [
        (ActionType.PLACE_IN, "gelatin_box_01", "right_bin_01")]


def test_clarify_answer_empty_object_query_still_infers_from_text():
    ambiguous = UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(color="red"),
                        target_query=TargetQuery(position_hint="right"))],
    )
    empty_obj_answer = UserIntent(
        intent=IntentType.CLARIFY_ANSWER,
        object_query=ObjectQuery(),
    )
    dm = DialogueManager(parser=FakeParser([ambiguous, empty_obj_answer]))
    assert dm.handle("把红色的东西放进右边盒子", _snapshot()).state == \
        DialogueState.WAITING_CLARIFICATION
    second = dm.handle("果冻盒", _snapshot())
    assert [(g.action, g.object_id, g.target_id) for g in second.goals] == [
        (ActionType.PLACE_IN, "gelatin_box_01", "right_bin_01")]


def test_clarify_answer_task_payload_can_be_lifted_to_object_answer():
    ambiguous = UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(color="red"),
                        target_query=TargetQuery(position_hint="right"))],
    )
    answer_in_tasks = UserIntent(
        intent=IntentType.CLARIFY_ANSWER,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(category="box"),
                        target_query=TargetQuery(position_hint="right"))],
    )
    dm = DialogueManager(parser=FakeParser([ambiguous, answer_in_tasks]))
    assert dm.handle("把红色的东西放进右边盒子", _snapshot()).state == \
        DialogueState.WAITING_CLARIFICATION
    second = dm.handle("果冻盒", _snapshot())
    assert [(g.action, g.object_id, g.target_id) for g in second.goals] == [
        (ActionType.PLACE_IN, "gelatin_box_01", "right_bin_01")]


def test_clarify_answer_with_explicit_task_replaces_stale_queue():
    """待澄清时，clarify_answer 里带完整新任务也必须取代旧澄清。"""
    stale = UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(color="red"))],
    )
    fresh_as_clarify = UserIntent(
        intent=IntentType.CLARIFY_ANSWER,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(category="banana"),
                        target_query=TargetQuery(position_hint="right"))],
    )
    dm = DialogueManager(parser=FakeParser([stale, fresh_as_clarify]))
    first = dm.handle("把红色的东西放进盒子", _snapshot())
    assert first.state == DialogueState.WAITING_CLARIFICATION

    second = dm.handle("算了，把香蕉放进右边的盒子", _snapshot())
    assert [(g.action, g.object_id, g.target_id) for g in second.goals] == [
        (ActionType.PLACE_IN, "banana_01", "right_bin_01")]


def test_clarify_question_reply_has_no_double_punctuation():
    ambiguous = UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(color="red"),
                        target_query=TargetQuery(position_hint="left"))],
    )
    dm = DialogueManager(parser=FakeParser([ambiguous]))
    turn = dm.handle("把红色的东西放进左边盒子", _snapshot())
    assert turn.state == DialogueState.WAITING_CLARIFICATION
    assert "？。" not in turn.reply


def test_teach_plate_fragile_should_ack_plate_and_no_goals():
    from lingxi.scene.catalog import clear_taught_attributes

    intent = UserIntent(
        intent=IntentType.TEACH,
        object_query=ObjectQuery(category="plate"),
        taught=TaughtAttributes(fragile=True),
    )
    clear_taught_attributes()
    try:
        dm = DialogueManager(parser=FakeParser([intent]))
        turn = dm.handle("这个盘子很脆弱", _snapshot())
        assert "盘" in turn.reply
        assert turn.goals == []
    finally:
        clear_taught_attributes()
