"""阶段 C 验收：语言层三退出条件 + 历次用户实测回归（需要 DeepSeek API 或缓存）。

资产定稿（assets-v2）：桌面闭集=果冻盒(红)/香蕉/苹果(红)/棒球/绿杯 + 魔方客座；
"红色歧义"主演示对 = 苹果 vs 果冻盒。
"""

import numpy as np
import pytest

from lingxi.dialogue.manager import DialogueManager, DialogueState
from lingxi.scene.world_model import build_snapshot
from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT

pytestmark = pytest.mark.llm  # 需要 API/缓存，-m "not llm" 可跳过


def _snapshot():
    pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
    pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
    return build_snapshot(pos)


@pytest.fixture()
def dm():
    return DialogueManager()


class TestMainDemo:
    """主演示：红色歧义（苹果 vs 果冻盒）→ 澄清 → 确认计划。"""

    def test_ambiguity_then_clarify(self, dm):
        snap = _snapshot()
        turn1 = dm.handle("把红色的东西放进左边盒子。", snap)
        assert dm.state == DialogueState.WAITING_CLARIFICATION
        assert turn1.goal is None, "多对象匹配时绝不能直接执行"
        assert "苹果" in turn1.reply and "果冻盒" in turn1.reply

        turn2 = dm.handle("苹果。", snap)
        assert dm.state == DialogueState.READY_TO_EXECUTE
        assert turn2.goal is not None
        assert turn2.goal.object_id == "apple_01"
        assert turn2.goal.target_id == "left_bin_01"


class TestVagueInstruction:
    def test_missing_target_asks(self, dm):
        turn = dm.handle("把香蕉放进盒子里。", _snapshot())
        assert turn.goal is None
        assert dm.state == DialogueState.WAITING_CLARIFICATION
        assert "哪" in turn.reply  # 主动询问放哪个盒子


class TestCapabilityBoundary:
    def test_move_table_rejected(self, dm):
        turn = dm.handle("把桌子搬走。", _snapshot())
        assert turn.goal is None
        assert dm.state == DialogueState.IDLE
        assert len(turn.reply) > 5


class TestControl:
    def test_pause_recognized(self, dm):
        turn = dm.handle("先停一下。", _snapshot())
        assert turn.control == "pause"

    def test_cancel_recognized(self, dm):
        turn = dm.handle("取消刚才的任务。", _snapshot())
        assert turn.control == "cancel"


class TestUniqueDirect:
    def test_unique_object_no_question(self, dm):
        turn = dm.handle("把香蕉放到右边的盒子里。", _snapshot())
        assert turn.goal is not None
        assert turn.goal.object_id == "banana_01"
        assert turn.goal.target_id == "right_bin_01"


class TestCompoundTasks:
    """复合任务：一句话多任务 + '都移'全选（用户实测回归）。"""

    def test_two_tasks_first_ambiguous(self, dm):
        snap = _snapshot()
        turn = dm.handle("把红色的东西放到黄色盒子里,绿色杯子放到左边盒子里", snap)
        assert turn.goals == []
        assert dm.state == DialogueState.WAITING_CLARIFICATION
        assert "哪一个" in turn.reply

        turn2 = dm.handle("都移过去", snap)
        assert dm.state == DialogueState.READY_TO_EXECUTE
        ids = [(g.object_id, g.target_id) for g in turn2.goals]
        assert ("apple_01", "right_bin_01") in ids
        assert ("gelatin_box_01", "right_bin_01") in ids
        assert ("cup_01", "left_bin_01") in ids
        assert len(ids) == 3

    def test_all_matching_direct(self, dm):
        turn = dm.handle("把所有东西都放进左边盒子", _snapshot())
        from lingxi.scene.catalog import DESK_OBJECTS
        n = sum(1 for oid, m in DESK_OBJECTS.items()
                if "pickable" in m["affordances"] and oid in OBJECT_LAYOUT)
        assert len(turn.goals) == n
        assert all(g.target_id == "left_bin_01" for g in turn.goals)

    def test_pick_one_after_compound(self, dm):
        snap = _snapshot()
        dm.handle("把红色的东西放到黄色盒子里,绿色杯子放到左边盒子里", snap)
        turn = dm.handle("苹果", snap)
        ids = [(g.object_id, g.target_id) for g in turn.goals]
        assert ("apple_01", "right_bin_01") in ids
        assert ("cup_01", "left_bin_01") in ids
        assert len(ids) == 2


class TestContextualReference:
    """状态指代（'桌上最后一个'）与历史指代（'也放进去'）。"""

    def _late_snapshot(self):
        pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
        pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
        # 除棒球外全部入盒 → "桌上最后一个" = 棒球
        pos["apple_01"] = pos["left_bin_01"] + np.array([0, 0, 0.03])
        pos["gelatin_box_01"] = pos["left_bin_01"] + np.array([0.03, 0, 0.03])
        pos["banana_01"] = pos["right_bin_01"] + np.array([0, 0, 0.03])
        pos["cup_01"] = pos["right_bin_01"] + np.array([0.03, 0, 0.03])
        return build_snapshot(pos)

    def test_last_object_on_table(self, dm):
        turn = dm.handle("桌上最后一个东西放黄色盒子里", self._late_snapshot())
        assert len(turn.goals) == 1
        assert turn.goals[0].object_id == "baseball_01"
        assert turn.goals[0].target_id == "right_bin_01"

    def test_anaphora_same_target_via_history(self, dm):
        snap = _snapshot()
        turn1 = dm.handle("把香蕉放进右边的盒子", snap)
        assert turn1.goals and turn1.goals[0].target_id == "right_bin_01"
        turn2 = dm.handle("苹果也放进去", snap)
        assert len(turn2.goals) == 1
        assert turn2.goals[0].object_id == "apple_01"
        assert turn2.goals[0].target_id == "right_bin_01", "'也放进去'应沿用上文目标容器"


class TestPlaceOnNextToLanguage:
    """place_on / place_next_to 的语言层解析（只验解析，冲突由规划层测）。"""

    def test_place_on_parsed(self, dm):
        turn = dm.handle("把苹果放到果冻盒上面", _snapshot())
        assert len(turn.goals) == 1
        g = turn.goals[0]
        assert g.action.value == "place_on"
        assert g.object_id == "apple_01"
        assert g.target_id == "gelatin_box_01"

    def test_place_next_to_parsed(self, dm):
        turn = dm.handle("把香蕉放到苹果旁边", _snapshot())
        g = turn.goals[0]
        assert g.action.value == "place_next_to"
        assert g.object_id == "banana_01"
        assert g.target_id == "apple_01"

    def test_ambiguous_reference_asks(self, dm):
        turn = dm.handle("把香蕉放到红色的东西旁边", _snapshot())
        assert turn.goals == []
        assert dm.state == DialogueState.WAITING_CLARIFICATION
        assert "哪一个" in turn.reply


class TestClarifyWithFollowupTask:
    """用户实测原话：澄清回答携带追加任务。"""

    def test_select_all_then_rest_to_right(self, dm):
        snap = _snapshot()
        turn1 = dm.handle("把红色的东西放进左边盒子", snap)
        assert dm.state == DialogueState.WAITING_CLARIFICATION and not turn1.goals

        turn2 = dm.handle("都移进去，然后把剩下的放到右边去", snap)
        ids = [(g.object_id, g.target_id) for g in turn2.goals]
        assert ("apple_01", "left_bin_01") in ids
        assert ("gelatin_box_01", "left_bin_01") in ids
        # "剩下的" = 香蕉/杯子/棒球（>1 个 → 允许先交付红色再澄清）
        if dm.state == DialogueState.WAITING_CLARIFICATION:
            turn3 = dm.handle("都放过去", snap)
            ids += [(g.object_id, g.target_id) for g in turn3.goals]
        assert ("banana_01", "right_bin_01") in ids
        assert ("cup_01", "right_bin_01") in ids
        assert ("baseball_01", "right_bin_01") in ids
        assert len(ids) == 5


class TestStandingLanguage:
    """流水线场景：持续分拣话术 → StandingRule（llm 标记）。"""

    def _conveyor_snapshot(self):
        from lingxi.scene.catalog import CONVEYOR_OBJECTS
        from lingxi.simulation.conveyor_scene import BIN_LAYOUT as CB
        pos = {"part_padlock_01": np.array([0.06, 0.0, 0.03]),
               "part_foam_brick_01": np.array([0.115, 0.0, 0.03])}
        pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in CB.items()})
        return build_snapshot(pos)

    def test_standing_rule_from_utterance(self):
        from lingxi.dialogue.manager import DialogueManager
        from lingxi.scene.registry import SCENES
        dm = DialogueManager(scene=SCENES["conveyor"])
        turn = dm.handle("把流水线上的挂锁都挑到废料盒里", self._conveyor_snapshot())
        assert turn.standing_rule is not None
        assert turn.standing_rule.target_id == "defect_bin_01"
        assert turn.standing_rule.object_query.category == "padlock"
        assert turn.standing_rule.zone is not None
        assert "停止" in turn.reply  # 告知用户可随时叫停

    def test_typed_place_defaults_to_standing_on_conveyor(self):
        """流水线场景按类放置（2026-07-17 用户实测话术）应默认解析为常驻规则。"""
        from lingxi.dialogue.manager import DialogueManager
        from lingxi.scene.registry import SCENES
        dm = DialogueManager(scene=SCENES["conveyor"])
        turn = dm.handle("把泡棉块放到黄色盒子里", self._conveyor_snapshot())
        assert turn.standing_rule is not None, "流水线按类放置应是持续任务而非一次性任务"
        assert turn.standing_rule.object_query.category == "foam_brick"
        assert turn.standing_rule.target_id == "good_bin_01"

    def test_swap_rule_targets(self):
        """规则去向交换（2026-07-17 用户实测话术）：一句话产出两条替换规则。"""
        from lingxi.dialogue.manager import DialogueManager
        from lingxi.scene.registry import SCENES
        dm = DialogueManager(scene=SCENES["conveyor"])
        dm.standing_desc = ["挂锁 → 左边的废料盒", "泡棉块 → 右边的成品盒"]
        turn = dm.handle("现在把挂锁放到黄色盒子，泡棉块放到灰色盒子",
                         self._conveyor_snapshot())
        got = {(r.object_query.category, r.target_id) for r in turn.standing_rules}
        assert got == {("padlock", "good_bin_01"), ("foam_brick", "defect_bin_01")}, \
            f"应产出交换后的两条常驻规则，实际 {got}"

    def test_stop_single_rule(self):
        from lingxi.dialogue.manager import DialogueManager
        from lingxi.scene.registry import SCENES
        dm = DialogueManager(scene=SCENES["conveyor"])
        turn = dm.handle("停止抓挂锁", self._conveyor_snapshot())
        assert turn.control == "stop_rule"
        assert turn.rule_query is not None and turn.rule_query.category == "padlock"

    def test_stop_ends_standing(self):
        from lingxi.dialogue.manager import DialogueManager
        from lingxi.scene.registry import SCENES
        dm = DialogueManager(scene=SCENES["conveyor"])
        dm.handle("把流水线上的挂锁都挑到废料盒里", self._conveyor_snapshot())
        turn = dm.handle("停止分拣", self._conveyor_snapshot())
        assert turn.control == "cancel", "监控中'停止'应终止常驻任务而非暂停"


class TestRephraseAfterRejection:
    """用户实测流（2026-07-18）：叠杯被拒 →"那就放旁边吧"应成为新任务而非 modify。"""

    def test_rephrase_becomes_new_task_when_idle(self, dm):
        snap = _snapshot()
        dm.robot_busy = False
        dm.handle("把果冻盒放到杯子上面", snap)
        # 模拟 UI 层：规划拒绝话术替换了"好的我将…"并回写历史
        dm.amend_last_reply("绿色玻璃杯是易碎品，承受不了别的物体，"
                            "我可以把蓝色方块放到它旁边，你说'放旁边'就行")
        turn = dm.handle("那就放旁边吧", snap)
        assert turn.goals, f"空闲时改述应产出新任务，实际 control={turn.control}"
        g = turn.goals[0]
        assert g.action.value == "place_next_to"
        assert g.object_id == "gelatin_box_01" and g.target_id == "cup_01"


class TestTakeOutLanguage:
    """用户实测原话（曾两次解析失败）："把盒子里的东西拿出来放到桌上"。"""

    def test_take_out_parsed(self, dm):
        pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
        pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
        pos["gelatin_box_01"] = pos["left_bin_01"] + np.array([0, 0, 0.03])
        snap = build_snapshot(pos)
        turn = dm.handle("把左边盒子里面的果冻盒拿出来，放到桌上", snap)
        assert len(turn.goals) == 1
        g = turn.goals[0]
        assert g.action.value == "place_on_table"
        assert g.object_id == "gelatin_box_01"


class TestTeachAttributes:
    """属性系统语言层（llm 实测）：教属性 → 记住 → 立即影响后续规划。"""

    def _desk_snapshot(self):
        from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT
        pos = {o: np.array([x, y, CUBE_HALF]) for o, (x, y) in OBJECT_LAYOUT.items()}
        pos.update({b: np.array([x, y, 0.0]) for b, (x, y) in BIN_LAYOUT.items()})
        return build_snapshot(pos)

    def test_teach_fragile_from_utterance(self):
        from lingxi.dialogue.manager import DialogueManager
        from lingxi.scene.catalog import clear_taught_attributes, physical_attributes
        from lingxi.scene.registry import SCENES
        try:
            dm = DialogueManager(scene=SCENES["desk"])
            turn = dm.handle("绿色杯子里面装了鸡蛋，很脆弱", self._desk_snapshot())
            assert "记住" in turn.reply and "轻拿轻放" in turn.reply
            assert physical_attributes("cup_01").get("fragile") is True
            assert not turn.goals   # 教属性不是任务，不能触发机械臂动作
        finally:
            clear_taught_attributes()

    def test_stack_on_cup_rejected_via_dialogue(self):
        """"把红方块叠到杯子上"：预置易碎属性直接拒绝并给替代建议（无需先教）。"""
        from lingxi.agent.planner import PlanError, make_plan
        from lingxi.dialogue.manager import DialogueManager, TaskGoal
        from lingxi.scene.registry import SCENES
        dm = DialogueManager(scene=SCENES["desk"])
        turn = dm.handle("把苹果叠到绿色杯子上面", self._desk_snapshot())
        assert turn.goals, "应解析出 place_on 目标"
        g = turn.goals[0]
        with pytest.raises(PlanError, match="易碎"):
            make_plan(g, self._desk_snapshot())
