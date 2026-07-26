"""相对空间描述与低置信问询（纯逻辑）。"""

from __future__ import annotations

import numpy as np

from lingxi.dialogue.manager import DialogueManager, DialogueState
from lingxi.dialogue.spatial import low_conf_question, relative_phrase
from lingxi.scene.world_model import build_snapshot
from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT


def _snapshot():
    pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
    pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
    return build_snapshot(pos)


def test_relative_phrase_left_of_apple():
    snap = _snapshot()
    apple = next(e for e in snap if e["id"] == "apple_01")
    p = np.asarray(apple["state"]["position"], dtype=np.float64) + np.array([0, -0.08, 0])
    phrase = relative_phrase(p, snap, exclude_ids=set())
    assert "苹果" in phrase and ("左边" in phrase or "旁边" in phrase)


def test_low_conf_question_mentions_anchor():
    snap = _snapshot()
    apple = next(e for e in snap if e["id"] == "apple_01")
    p = np.asarray(apple["state"]["position"]) + np.array([0.0, 0.1, 0.0])
    q = low_conf_question(p, snap)
    assert "不太确定" in q and "什么" in q


def test_ovd_uses_front_camera_direction_and_stable_yellow_bin_anchor():
    """冻结演示位：魔方在主相机画面中应描述为黄色盒子左边，而非前面。"""
    phrase = relative_phrase(
        np.array([-0.02, 0.18, 0.03]),
        _snapshot(),
        prefer_containers=True,
    )
    assert phrase == "右边的黄色盒子左边"


def test_ovd_bin_false_positive_phrased_as_itself():
    """贴黄盒中心的候选应说「黄盒本身」，不要说「黄盒右边」。"""
    from lingxi.simulation.desk_scene import BIN_LAYOUT

    right = BIN_LAYOUT["right_bin_01"]
    phrase = relative_phrase(
        np.array([right[0] + 0.05, right[1] + 0.03, 0.03]),
        _snapshot(),
        prefer_containers=True,
    )
    assert phrase == "右边的黄色盒子本身"


def test_ask_low_conf_sets_waiting():
    dm = DialogueManager(parser=object())  # type: ignore[arg-type]
    # 跳过 parser：直接 ask
    apple_xy = OBJECT_LAYOUT["apple_01"]
    pos = np.array([apple_xy[0], apple_xy[1] + 0.12, 0.05])
    turn = dm.ask_low_conf(pos, _snapshot(), guessed_label="网球")
    assert dm.state == DialogueState.WAITING_CLARIFICATION
    assert "网球" in turn.reply or "不太确定" in turn.reply
