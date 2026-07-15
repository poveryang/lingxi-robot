"""阶段 C 验收：三个退出条件（需要 DeepSeek API 或已填充的缓存）。

- 多对象匹配时不会随机执行（主演示歧义流程）；
- 指令不明确时能够主动询问；
- 超出能力范围时能够拒绝。

live 模式首跑会写缓存，之后可用 LINGXI_LLM_MODE=cached 离线复跑。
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
    """主演示：把红色的东西放进左边盒子 → 澄清 → 红色方块 → 确认计划。"""

    def test_ambiguity_then_clarify(self, dm):
        snap = _snapshot()
        turn1 = dm.handle("把红色的东西放进左边盒子。", snap)
        assert dm.state == DialogueState.WAITING_CLARIFICATION
        assert turn1.goal is None, "多对象匹配时绝不能直接执行"
        assert "红色方块" in turn1.reply and "圆柱" in turn1.reply

        turn2 = dm.handle("红色方块。", snap)
        assert dm.state == DialogueState.READY_TO_EXECUTE
        assert turn2.goal is not None
        assert turn2.goal.object_id == "red_cube_01"
        assert turn2.goal.target_id == "left_bin_01"


class TestVagueInstruction:
    def test_missing_target_asks(self, dm):
        turn = dm.handle("把蓝色方块放进盒子里。", _snapshot())
        assert turn.goal is None
        assert dm.state == DialogueState.WAITING_CLARIFICATION
        assert "哪" in turn.reply  # 主动询问放哪个盒子


class TestCapabilityBoundary:
    def test_move_table_rejected(self, dm):
        turn = dm.handle("把桌子搬走。", _snapshot())
        assert turn.goal is None
        assert dm.state == DialogueState.IDLE
        assert len(turn.reply) > 5  # 有解释性的拒绝答复


class TestControl:
    def test_pause_recognized(self, dm):
        turn = dm.handle("先停一下。", _snapshot())
        assert turn.control == "pause"

    def test_cancel_recognized(self, dm):
        turn = dm.handle("取消刚才的任务。", _snapshot())
        assert turn.control == "cancel"


class TestUniqueDirect:
    def test_unique_object_no_question(self, dm):
        turn = dm.handle("把蓝色方块放到右边的盒子里。", _snapshot())
        assert turn.goal is not None
        assert turn.goal.object_id == "blue_cube_01"
        assert turn.goal.target_id == "right_bin_01"
