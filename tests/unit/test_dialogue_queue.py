"""对话管理器任务队列：用假 parser 覆盖复合任务 / 全选 / 澄清，不调 LLM。"""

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
                     object_query=ObjectQuery(color="green"),
                     target_query=TargetQuery(position_hint="left")),
        ],
    )
    dm = DialogueManager(parser=FakeParser([compound]))
    turn = dm.handle("把苹果放到黄盒，绿杯子放到左边", snap)
    ids = [(g.object_id, g.target_id) for g in turn.goals]
    assert ("apple_01", "right_bin_01") in ids
    assert ("cup_01", "left_bin_01") in ids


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
    assert len(turn.goals) == len(OBJECT_LAYOUT)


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
    assert len(turn2.goals) == len(OBJECT_LAYOUT)
