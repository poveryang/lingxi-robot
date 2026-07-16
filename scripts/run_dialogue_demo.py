#!/usr/bin/env python
"""阶段 C 文本对话 demo：自然语言 → 意图 → 歧义澄清 → 结构化任务目标。

不启动仿真（用固定布局的真值场景图），验证语言层闭环。
用法：uv run python scripts/run_dialogue_demo.py
     LINGXI_LLM_MODE=cached uv run python scripts/run_dialogue_demo.py  # 离线
"""

from __future__ import annotations

import numpy as np

from lingxi.dialogue.manager import DialogueManager, DialogueState
from lingxi.scene.world_model import build_snapshot
from lingxi.simulation.desk_scene import BIN_LAYOUT, CUBE_HALF, OBJECT_LAYOUT


def make_snapshot():
    pos = {oid: np.array([x, y, CUBE_HALF]) for oid, (x, y) in OBJECT_LAYOUT.items()}
    pos.update({bid: np.array([x, y, 0.0]) for bid, (x, y) in BIN_LAYOUT.items()})
    return build_snapshot(pos)


def main():
    dm = DialogueManager()
    snap = make_snapshot()
    print("灵犀桌面机器人（阶段 C 文本模式）。桌上有：红色方块、红色圆柱体、蓝色方块，左右两个盒子。")
    print("示例：把红色的东西放进左边盒子 ｜ 输入 q 退出\n")
    while True:
        try:
            text = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text.lower() in ("q", "quit", "exit"):
            break
        turn = dm.handle(text, snap)
        print(f"灵犀: {turn.reply}")
        if turn.control:
            print(f"  [控制指令] {turn.control}")
        for goal in turn.goals:
            print(f"  [任务目标] action={goal.action.value} object={goal.object_id}"
                  f" target={goal.target_id}")
        if turn.goals and turn.state.value != "waiting_clarification":
            dm.reset()


if __name__ == "__main__":
    main()
