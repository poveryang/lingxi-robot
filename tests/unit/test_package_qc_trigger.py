"""PACKAGE-04：可组合工序口述触发的确定性解析。"""

from __future__ import annotations

import numpy as np

from lingxi.dialogue.manager import DialogueManager
from lingxi.scene.registry import SCENES
from lingxi.scene.world_model import build_snapshot
from lingxi.simulation.package_scene import BIN_LAYOUT, INSPECT_PLATFORM_XY, PACKAGE_LAYOUT


class FailParser:
    def parse(self, *args, **kwargs):  # noqa: D401
        raise AssertionError("该路径应走确定性工序解析，不应调用 LLM parser")


def _package_snapshot():
    positions = {oid: np.array([x, y, 0.045]) for oid, (x, y) in PACKAGE_LAYOUT.items()}
    positions.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
    positions["inspect_platform_01"] = np.array([INSPECT_PLATFORM_XY[0], INSPECT_PLATFORM_XY[1], 0.0])
    return build_snapshot(positions)


def test_same_process_phrasings_parse_to_equivalent_structure():
    snap = _package_snapshot()
    phrases = [
        "把包装盒放到中间平台，逐个质检，NG 放 NG 盒",
        "把这些包装一个个放到检视平台检查，次品放灰色盒",
        "挨个拍照记录，放到中转平台，不良放右边那个盒",
    ]
    specs = []
    for text in phrases:
        dm = DialogueManager(parser=FailParser(), scene=SCENES["package"])
        turn = dm.handle(text, snap)
        assert turn.standing_rules
        rule = turn.standing_rules[0]
        assert rule.mode == "package_qc"
        specs.append(rule.process)
    assert specs[0] == specs[1] == specs[2]
    assert specs[0] == {
        "staging": "inspect_platform_01",
        "each": True,
        "inspect": "photo",
        "route": {"ng": "ng_bin_01", "default": "ok_bin_01"},
    }


def test_phrase_each_qc_parses_without_staging():
    dm = DialogueManager(parser=FailParser(), scene=SCENES["package"])
    turn = dm.handle("逐个质检", _package_snapshot())
    rule = turn.standing_rules[0]
    assert rule.process["staging"] is None
    assert rule.process["inspect"] == "photo"
    assert rule.process["each"] is True


def test_ng_route_can_switch_to_other_container():
    dm = DialogueManager(parser=FailParser(), scene=SCENES["package"])
    turn = dm.handle("逐个质检，NG 放左边那个盒", _package_snapshot())
    assert turn.standing_rules[0].process["route"]["ng"] == "ok_bin_01"


def test_unsupported_ng_target_clarifies_instead_of_silent_default():
    dm = DialogueManager(parser=FailParser(), scene=SCENES["package"])
    turn = dm.handle("逐个质检，NG 放桌子上", _package_snapshot())
    assert not turn.standing_rules
    assert "目标" in turn.reply


def test_non_package_scene_rejects_deterministically():
    dm = DialogueManager(parser=FailParser(), scene=SCENES["desk"])
    turn = dm.handle("逐个质检", _package_snapshot())
    assert not turn.standing_rules
    assert "当前不是成品包装质检场景" in turn.reply
