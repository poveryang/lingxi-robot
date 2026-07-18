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
    """按调用顺序返回预设意图。"""

    def __init__(self, intents: list[UserIntent]):
        self._intents = list(intents)
        self.calls: list[tuple[str, str | None]] = []

    def parse(self, user_text, snapshot, awaiting_clarification=None, history=None,
              scene_desc=None, standing_rules=None, robot_busy=None):
        self.calls.append((user_text, awaiting_clarification))
        if not self._intents:
            raise AssertionError(f"FakeParser 耗尽，仍收到: {user_text!r}")
        return self._intents.pop(0)


def test_compound_ambiguous_then_select_all():
    snap = _snapshot()
    compound = UserIntent(
        intent=IntentType.TASK,
        tasks=[
            TaskSpec(action=ActionType.PLACE_IN,
                     object_query=ObjectQuery(color="red"),
                     target_query=TargetQuery(color="yellow")),
            TaskSpec(action=ActionType.PLACE_IN,
                     object_query=ObjectQuery(color="blue"),
                     target_query=TargetQuery(position_hint="left")),
        ],
    )
    # LLM 误判：clarify_answer 但没置 select_all（实测过的失败模式）
    bad_all = UserIntent(intent=IntentType.CLARIFY_ANSWER,
                         object_query=ObjectQuery(color="red"))
    dm = DialogueManager(parser=FakeParser([compound, bad_all]))

    turn = dm.handle("把红色的东西放到黄色盒子里,蓝色的东西放到左边盒子里", snap)
    assert turn.goals == []
    assert dm.state == DialogueState.WAITING_CLARIFICATION
    assert "哪一个" in turn.reply

    turn2 = dm.handle("都移过去", snap)
    assert dm.state == DialogueState.READY_TO_EXECUTE
    ids = [(g.object_id, g.target_id) for g in turn2.goals]
    assert ("red_cube_01", "right_bin_01") in ids
    assert ("red_cylinder_01", "right_bin_01") in ids
    assert ("blue_cube_01", "left_bin_01") in ids
    assert len(ids) == 3


def test_compound_pick_one_keeps_queued_task():
    snap = _snapshot()
    compound = UserIntent(
        intent=IntentType.TASK,
        tasks=[
            TaskSpec(action=ActionType.PLACE_IN,
                     object_query=ObjectQuery(color="red"),
                     target_query=TargetQuery(color="yellow")),
            TaskSpec(action=ActionType.PLACE_IN,
                     object_query=ObjectQuery(color="blue"),
                     target_query=TargetQuery(position_hint="left")),
        ],
    )
    # LLM 把"红色方块"误标成新 task（会覆盖队列的失败模式）
    as_task = UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(color="red", shape="cube"))],
    )
    dm = DialogueManager(parser=FakeParser([compound, as_task]))
    dm.handle("复合指令", snap)
    turn = dm.handle("红色方块", snap)
    ids = [(g.object_id, g.target_id) for g in turn.goals]
    assert ("red_cube_01", "right_bin_01") in ids
    assert ("blue_cube_01", "left_bin_01") in ids
    assert len(ids) == 2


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
    from lingxi.scene.catalog import DESK_OBJECTS
    n = sum(1 for m in DESK_OBJECTS.values() if "pickable" in m["affordances"])
    assert len(turn.goals) == n
    assert all(g.target_id == "left_bin_01" for g in turn.goals)


def test_merge_pick_place_dedup():
    """LLM 把'放'拆成 pick+place 时，确定性归并丢弃冗余 pick。"""
    from lingxi.dialogue.manager import DialogueManager
    q = ObjectQuery(color="red", shape="cylinder", on_table=True)
    tasks = [
        TaskSpec(action=ActionType.PICK, object_query=q),
        TaskSpec(action=ActionType.PLACE_IN, object_query=q,
                 target_query=TargetQuery(color="yellow")),
    ]
    merged = DialogueManager._merge_pick_place(tasks)
    assert len(merged) == 1
    assert merged[0].action == ActionType.PLACE_IN


def test_merge_keeps_pure_pick():
    from lingxi.dialogue.manager import DialogueManager
    tasks = [TaskSpec(action=ActionType.PICK, object_query=ObjectQuery(color="blue"))]
    assert len(DialogueManager._merge_pick_place(tasks)) == 1


def test_parse_error_degrades_gracefully():
    """解析两次失败 → 友好答复，绝不向 UI 抛异常。"""
    from lingxi.agent.parser import ParseError

    class BoomParser:
        def parse(self, *a, **k):
            raise ParseError("boom")

    dm = DialogueManager(parser=BoomParser())
    turn = dm.handle("随便说点什么", _snapshot())
    assert "换一种说法" in turn.reply
    assert dm.state == DialogueState.IDLE


def test_clarify_select_all_with_extra_task():
    """用户实测："都移进去，然后把剩下的放到右边去"——全选 + 追加任务 + 已认领排除。"""
    snap = _snapshot()
    compound = UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(color="red"),
                        target_query=TargetQuery(position_hint="left"))],
    )
    answer = UserIntent(
        intent=IntentType.CLARIFY_ANSWER, select_all=True,
        tasks=[TaskSpec(action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(on_table=True),
                        target_query=TargetQuery(position_hint="right"),
                        all_matching=True)],   # "剩下的"多于一个（蓝方块+杯子）
    )
    dm = DialogueManager(parser=FakeParser([compound, answer]))
    turn1 = dm.handle("把红色的东西放进左边盒子", snap)
    assert dm.state == DialogueState.WAITING_CLARIFICATION and not turn1.goals

    turn2 = dm.handle("都移进去，然后把剩下的放到右边去", snap)
    ids = [(g.object_id, g.target_id) for g in turn2.goals]
    assert ("red_cube_01", "left_bin_01") in ids
    assert ("red_cylinder_01", "left_bin_01") in ids
    # "剩下的"排除已认领的两个红色 → 蓝方块 + 玻璃杯
    assert ("blue_cube_01", "right_bin_01") in ids
    assert ("cup_01", "right_bin_01") in ids
    from lingxi.scene.catalog import DESK_OBJECTS
    n = sum(1 for m in DESK_OBJECTS.values() if "pickable" in m["affordances"])
    assert len(ids) == n


def test_invalid_json_never_cached(tmp_path):
    from lingxi.agent.llm_client import _is_valid_json
    assert not _is_valid_json("")
    assert not _is_valid_json(None)
    assert not _is_valid_json("not json {")
    assert _is_valid_json('{"a": 1}')
