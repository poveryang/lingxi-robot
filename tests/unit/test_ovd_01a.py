"""OVD-01-A：raw 候选不被闭集删除、冲突话术、三次拒绝、清理、未确认不抓取、待采集不伪称训练、UI 只读。"""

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
from lingxi.dialogue.manager import (
    DialogueManager,
    DialogueState,
    GUEST_BIND_ID,
)
from lingxi.perception.ovd import (
    ClosedDet,
    ClosedOverlap,
    OVDCandidate,
    attach_closed_overlaps,
    conflict_phrase,
    filter_unconfirmed_guests,
    is_guest_object_query,
    learning_ack_requested,
    parse_yes_no,
    confirm_question,
    select_raw_topk,
)
from lingxi.scene.world_model import build_snapshot
from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT


def _snap():
    pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
    pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
    # 真值里可有 guest，但闭集视图应滤掉
    pos["rubiks_01"] = np.array([-0.02, 0.18, 0.03])
    return build_snapshot(pos)


class FakeParser:
    def __init__(self, intents: list[UserIntent]):
        self._intents = list(intents)

    def parse(self, user_text, snapshot, awaiting_clarification=None, history=None,
              scene_desc=None, standing_rules=None, robot_busy=None):
        if not self._intents:
            raise AssertionError(f"FakeParser 耗尽: {user_text!r}")
        return self._intents.pop(0)


def _cube_task():
    return UserIntent(
        intent=IntentType.TASK,
        tasks=[TaskSpec(
            action=ActionType.PLACE_IN,
            object_query=ObjectQuery(shape="rubiks"),
            target_query=TargetQuery(position_hint="right"),
        )],
    )


def _mask(x0, y0, x1, y1, h=32, w=32):
    m = np.zeros((h, w), dtype=np.uint8)
    m[y0:y1, x0:x1] = 255
    return m


def test_raw_candidates_not_hard_deleted_by_closed():
    a = OVDCandidate(0.4, _mask(2, 2, 10, 10), (2, 2, 9, 9))
    b = OVDCandidate(0.3, _mask(20, 20, 28, 28), (20, 20, 27, 27))
    closed = [ClosedDet("apple", 0.86, _mask(2, 2, 10, 10))]
    top = select_raw_topk([a, b], k=3)
    assert len(top) == 2
    attached = attach_closed_overlaps(top, closed)
    assert len(attached) == 2  # 闭集绝不删候选
    assert attached[0].closed_overlap is not None
    assert attached[0].closed_overlap.class_name == "apple"
    assert attached[1].closed_overlap is None


def test_conflict_phrase():
    # OVD-01-B：0.86 < 0.90 → 疑似话术（原「目前被识别为」仅 ≥0.90）
    ov = ClosedOverlap("apple", 0.86, 0.85)
    phrase = conflict_phrase(ov)
    assert "疑似苹果" in phrase
    assert "86%" in phrase
    assert "目前被识别为" not in phrase


def test_guest_filtered_until_confirmed():
    snap = _snap()
    ids = {e["id"] for e in filter_unconfirmed_guests(snap)}
    assert "rubiks_01" not in ids
    ids2 = {e["id"] for e in filter_unconfirmed_guests(snap, {"rubiks_01"})}
    assert "rubiks_01" in ids2


def test_guest_query_not_found_requests_ovd_no_goals():
    snap = filter_unconfirmed_guests(_snap())
    dm = DialogueManager(parser=FakeParser([_cube_task()]))
    turn = dm.handle("把魔方放进右边盒子", snap)
    assert turn.need_ovd is True
    assert turn.goals == []
    assert dm.state == DialogueState.WAITING_OVD_CONFIRM


def test_three_rejects_clear_no_action():
    snap = filter_unconfirmed_guests(_snap())
    dm = DialogueManager(parser=FakeParser([_cube_task()]))
    dm.handle("把魔方放进右边盒子", snap)
    cands = [
        OVDCandidate(0.5, _mask(1, 1, 5, 5), (1, 1, 4, 4),
                     closed_overlap=ClosedOverlap("apple", 0.86, 0.8),
                     position=[-0.02, 0.18, 0.03]),
        OVDCandidate(0.4, _mask(10, 10, 14, 14), (10, 10, 13, 13),
                     position=[0.0, 0.0, 0.03]),
        OVDCandidate(0.3, _mask(20, 20, 24, 24), (20, 20, 23, 23),
                     position=[0.1, 0.1, 0.03]),
    ]
    t = dm.ingest_ovd_candidates(cands, snap)
    assert "疑似苹果" in t.reply
    assert "目前被识别为苹果" not in t.reply
    assert dm.state == DialogueState.WAITING_OVD_CONFIRM
    for _ in range(3):
        t = dm.handle("不是", snap)
    assert dm.state == DialogueState.IDLE
    assert dm.confirmed_guest_id is None
    assert t.goals == []


def test_confirm_then_learning_requested_no_fake_train():
    snap = filter_unconfirmed_guests(_snap())
    dm = DialogueManager(parser=FakeParser([_cube_task()]))
    dm.handle("把魔方放进右边盒子", snap)
    cands = [
        OVDCandidate(0.5, _mask(1, 1, 5, 5), (1, 1, 4, 4),
                     closed_overlap=ClosedOverlap("apple", 0.86, 0.8),
                     position=[-0.02, 0.18, 0.03]),
    ]
    dm.ingest_ovd_candidates(cands, snap)
    t = dm.handle("是", snap)
    assert t.goals == []  # 学习问完前不抓取
    assert dm.state == DialogueState.WAITING_LEARN_CONFIRM
    assert dm.confirmed_guest_id == GUEST_BIND_ID
    assert t.ovd_ui["label"] == "OVD/未学会"
    t2 = dm.handle("是", snap)
    assert dm.learning_requested is True
    ack = learning_ack_requested()
    assert "待学习列表" in ack
    assert "采集或训练" in t2.reply
    # 禁止伪称训练/热载入完成
    assert "训练完成" not in t2.reply
    assert "已经学会" not in t2.reply
    assert "已热载入" not in t2.reply
    assert dm.enroll_slug == "rubiks"
    # 确认学习后暂停原搬运目标，先采集；不得把魔方先放进盒中。
    assert t2.goals == []
    assert dm.state == DialogueState.IDLE


def test_learning_word_is_deterministic_yes_without_llm_roundtrip():
    snap = filter_unconfirmed_guests(_snap())
    dm = DialogueManager(parser=FakeParser([_cube_task()]))
    dm.handle("把魔方放进右边盒子", snap)
    dm.ingest_ovd_candidates([
        OVDCandidate(0.5, _mask(1, 1, 5, 5), (1, 1, 4, 4),
                     position=[-0.02, 0.18, 0.03]),
    ], snap)
    dm.handle("是", snap)
    turn = dm.handle("记下来吧", snap)
    assert dm.learning_requested is True
    assert dm.state == DialogueState.IDLE
    assert turn.goals == []
    assert "待学习列表" in turn.reply and "采集或训练" in turn.reply


def test_unconfirmed_no_grasp_goals():
    snap = filter_unconfirmed_guests(_snap())
    dm = DialogueManager(parser=FakeParser([_cube_task()]))
    t = dm.handle("把彩色方块放进右边盒子", snap)
    assert t.need_ovd
    assert t.goals == []
    dm.clear_ovd()
    assert dm.confirmed_guest_id is None
    assert dm.state == DialogueState.IDLE


def test_reset_clears_ovd():
    snap = filter_unconfirmed_guests(_snap())
    dm = DialogueManager(parser=FakeParser([_cube_task()]))
    dm.handle("把魔方放进右边盒子", snap)
    dm.ingest_ovd_candidates([
        OVDCandidate(0.5, _mask(1, 1, 5, 5), (1, 1, 4, 4),
                     position=[-0.02, 0.18, 0.03]),
    ], snap)
    dm.handle("是", snap)
    assert dm.confirmed_guest_id == GUEST_BIND_ID
    dm.reset()
    assert dm.confirmed_guest_id is None
    assert dm.learning_requested is False
    assert dm.ovd_ui_status().get("label") is None


def test_ui_status_readonly_fields():
    dm = DialogueManager(parser=FakeParser([]))
    dm.confirmed_guest_id = GUEST_BIND_ID
    dm._ovd_relative = "苹果左边"
    dm.learning_requested = True
    st = dm.ovd_ui_status()
    assert st["label"] == "OVD/未学会"
    assert "待采集" in st["learning"]
    assert "单 guest" in st["bind_note"]


def test_parse_yes_no_and_guest_query():
    assert parse_yes_no("是的") == "yes"
    assert parse_yes_no("不是这个") == "no"
    assert parse_yes_no("对，就是它") == "yes"
    assert parse_yes_no("你找对了") == "yes"
    assert parse_yes_no("好像不太对，换一个吧") == "no"
    assert parse_yes_no("这个认错了") == "no"
    assert is_guest_object_query(ObjectQuery(shape="rubiks"))
    assert is_guest_object_query(ObjectQuery(category="cube"))
    # LLM 泄漏预加载 id、却把类别标成闭集 padlock 时仍应进 OVD
    assert is_guest_object_query(ObjectQuery(category="padlock", object_id="rubiks_01"))
    assert not is_guest_object_query(ObjectQuery(category="apple"))


def test_selected_guest_layout_and_seed():
    from lingxi.simulation.desk_scene import GUEST_DEMO_SEED, GUEST_LAYOUT
    assert GUEST_LAYOUT["rubiks_01"] == (-0.02, 0.18)
    assert GUEST_DEMO_SEED == 33


def test_yellow_bin_false_positive_asked_as_itself_first():
    """黄盒本体常占 conf top-1：保持序，先问「是不是黄盒本身」，不后置候选。"""
    from lingxi.dialogue.spatial import relative_phrase

    snap = _snap()
    bin_pos = [0.038, 0.465, 0.03]
    where = relative_phrase(np.array(bin_pos), snap, prefer_containers=True)
    assert where == "右边的黄色盒子本身"
    q = confirm_question(where, None, 0, 2)
    assert q == "我看到右边有一个黄色盒子。这是你说的魔方吗？"

    bin_fp = OVDCandidate(
        0.50, _mask(2, 2, 30, 20), (2, 2, 29, 19),
        position=bin_pos,
    )
    cube = OVDCandidate(
        0.40, _mask(10, 10, 14, 14), (10, 10, 13, 13),
        closed_overlap=ClosedOverlap("apple", 0.86, 0.86),
        position=[-0.015, 0.178, 0.039],
    )
    dm = DialogueManager(parser=FakeParser([]))
    turn = dm.ingest_ovd_candidates([bin_fp, cube], snap)
    assert dm._ovd_candidates[0] is bin_fp  # conf 序不变
    assert turn.reply == "我看到右边有一个黄色盒子。这是你说的魔方吗？"
