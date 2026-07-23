"""OVD-01-B：冲突展示/语义门——低置信疑似不绑定，≥0.90 确定已知；候选与推理阈值不变。"""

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
from lingxi.dialogue.manager import DialogueManager, DialogueState, GUEST_BIND_ID
from lingxi.perception.model_detector import CONF_EXEC, CONF_LOW_MIN
from lingxi.perception.ovd import (
    CLOSED_CONF,
    CLOSED_KNOWN_DISPLAY_CONF,
    ClosedDet,
    ClosedOverlap,
    OVDCandidate,
    attach_closed_overlaps,
    candidate_to_public_dict,
    conflict_display,
    conflict_phrase,
    is_definite_known_overlap,
    known_instance_id_for_overlap,
    select_raw_topk,
)
from lingxi.scene.world_model import build_snapshot
from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT


def _snap():
    pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
    pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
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


def test_seed33_apple_0862_suspected_not_bound():
    """主演示 seed33 闭集 FP≈0.862 → 疑似苹果，不得绑定已知实例。"""
    ov = ClosedOverlap("apple", 0.862, 0.85)
    assert not is_definite_known_overlap(ov)
    assert CLOSED_KNOWN_DISPLAY_CONF == 0.90
    view = conflict_display(ov)
    assert view is not None
    assert view["definite_known"] is False
    assert view["known_instance_id"] is None
    assert known_instance_id_for_overlap(ov) is None
    phrase = conflict_phrase(ov)
    assert phrase == "疑似苹果（置信度 86%）"
    assert "apple_2" not in phrase
    assert "apple_01" not in phrase
    assert "目前被识别为" not in phrase


def test_boundary_090_definite_known_display():
    """≥0.90 保留原有确定已知类话术；仍不合成实例 ID。"""
    ov = ClosedOverlap("apple", 0.90, 0.85)
    assert is_definite_known_overlap(ov)
    view = conflict_display(ov)
    assert view is not None
    assert view["definite_known"] is True
    assert view["known_instance_id"] is None
    phrase = conflict_phrase(ov)
    assert phrase == "目前被识别为苹果（置信度0.90）"
    assert "疑似" not in phrase
    # 略低于门限仍走疑似
    lo = ClosedOverlap("apple", 0.899, 0.85)
    assert not is_definite_known_overlap(lo)
    assert "疑似苹果" in conflict_phrase(lo)


def test_ovd_candidates_unchanged_by_display_gate():
    """展示门不删/不改序候选；闭集推理阈值 CLOSED_CONF 与全局 CONF_* 未抬高。"""
    a = OVDCandidate(0.36, _mask(2, 2, 10, 10), (2, 2, 9, 9))
    b = OVDCandidate(0.76, _mask(20, 20, 28, 28), (20, 20, 27, 27))  # 黄盒假 top-1
    closed = [ClosedDet("apple", 0.862, _mask(2, 2, 10, 10))]
    top = select_raw_topk([a, b], k=3)
    assert [round(c.conf, 2) for c in top] == [0.76, 0.36]  # 原始 conf 序
    attached = attach_closed_overlaps(top, closed)
    assert len(attached) == 2
    assert attached[0].closed_overlap is None
    assert attached[1].closed_overlap is not None
    assert attached[1].closed_overlap.conf == 0.862
    # 展示门只影响话术视图
    pub = candidate_to_public_dict(attached[1])
    assert pub["closed_overlap"]["definite_known"] is False
    assert pub["closed_overlap"]["display_label"] == "疑似苹果"
    assert pub["closed_overlap"]["known_instance_id"] is None
    assert CLOSED_CONF == 0.25
    assert CONF_EXEC == 0.4
    assert CONF_LOW_MIN == 0.12


def test_confirm_still_ovd_unlearned_not_stolen_by_low_conf_closed():
    """0.862 冲突仍可进 YOLOE 确认；确认后绑 guest，不被低置信闭集标签夺走。"""
    from lingxi.perception.ovd import filter_unconfirmed_guests

    snap = filter_unconfirmed_guests(_snap())
    dm = DialogueManager(parser=FakeParser([_cube_task()]))
    turn = dm.handle("把魔方放进右边盒子", snap)
    assert turn.need_ovd is True
    cands = [
        OVDCandidate(
            0.36, _mask(1, 1, 5, 5), (1, 1, 4, 4),
            closed_overlap=ClosedOverlap("apple", 0.862, 0.85),
            position=[-0.02, 0.18, 0.03],
        ),
    ]
    t = dm.ingest_ovd_candidates(cands, snap)
    assert "疑似苹果" in t.reply
    assert "86%" in t.reply
    ui = dm.ovd_ui_status()
    assert ui["label"] == "OVD确认中"
    assert ui["conflict_definite_known"] is False
    assert ui["known_instance_id"] is None
    assert "疑似苹果" in (ui.get("conflict") or "")
    # UI 只读：读状态不得改变候选/索引
    assert dm._ovd_index == 0
    assert len(dm._ovd_candidates) == 1
    assert dm._ovd_candidates[0].closed_overlap.conf == 0.862

    t2 = dm.handle("是", snap)
    assert dm.confirmed_guest_id == GUEST_BIND_ID
    assert dm.confirmed_guest_id != "apple_2"
    assert dm.confirmed_guest_id != "apple_01"
    assert t2.ovd_ui["label"] == "OVD/未学会"
    assert dm.state == DialogueState.WAITING_LEARN_CONFIRM
    ui2 = dm.ovd_ui_status()
    assert ui2["label"] == "OVD/未学会"
    assert ui2["object_id"] == GUEST_BIND_ID
    assert ui2["known_instance_id"] is None
