#!/usr/bin/env python
"""灵犀桌面机器人——完整闭环 demo（阶段 D）。

对话 → 意图/歧义澄清 → 计划生成校验 → 仿真执行（可打断）→ 验证反馈 → 视频/JSONL 落盘。

用法：uv run python scripts/run_demo.py [--seed 42]
特殊命令：
  /fault   注入一次"没抓稳"故障（失败恢复演示）
  /reset   一键重置场景
  q        退出
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import gymnasium as gym

import lingxi.simulation.desk_scene  # noqa: F401 - 注册环境
from lingxi.agent.planner import PlanError, make_plan
from lingxi.dialogue.manager import DialogueManager
from lingxi.execution.orchestrator import Orchestrator
from lingxi.execution.session import RobotSession

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("正在启动仿真环境…")
    env = gym.make(
        "DeskCollaboration-v1",
        obs_mode="none",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        reward_mode="none",
        sim_backend="physx_cpu",
    )
    env.reset(seed=args.seed)
    session = RobotSession(env)
    log_path = REPO_ROOT / "artifacts" / "logs" / f"session_{int(time.time())}.jsonl"
    orch = Orchestrator(
        session,
        on_event=lambda e: print(f"\n灵犀: {e.message}" if e.message else "", end=""),
        video_dir=REPO_ROOT / "artifacts" / "videos",
        log_path=log_path,
    )
    dm = DialogueManager()

    print("灵犀桌面机器人已就绪。桌上有：红色方块、红色圆柱体、蓝色方块，左右两个盒子。")
    print("示例：把红色的东西放进左边盒子 ｜ 执行中可随时说：停一下/继续/取消/改放到右边\n")

    while True:
        try:
            text = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text.lower() in ("q", "quit", "exit"):
            break
        if text == "/fault":
            session.inject_fault("grasp_miss")
            print("[已注入一次抓取失败故障]")
            continue
        if text == "/reset":
            orch.cancel()
            orch.wait(30)
            env.reset(seed=args.seed)
            session.sync_after_reset()  # 刷新接触缓存，消除 is_grasping 误报
            orch.force_snapshot_refresh()
            dm.reset()
            dm.clear_history()
            print("[场景已重置]")
            continue

        turn = dm.handle(text, orch.snapshot())
        print(f"灵犀: {turn.reply}")

        if turn.control:
            ok = {
                "pause": orch.pause,
                "resume": orch.resume,
                "cancel": orch.cancel,
                "modify": (lambda: orch.patch_target(turn.patch_target_id)
                           if turn.patch_target_id else False),
            }[turn.control]()
            if not ok and turn.control != "modify":
                print("灵犀: （当前没有正在执行的任务）")
            continue

        if turn.goals:
            for goal in turn.goals:
                try:
                    plan = make_plan(goal, orch.snapshot())
                except PlanError as e:
                    print(f"灵犀: {e}")
                    continue
                orch.submit(plan)  # 忙碌时自动排队，顺序执行
            if turn.state.value != "waiting_clarification":
                dm.reset()  # 还有待澄清的子任务时保留对话状态

    orch.cancel()
    orch.wait(30)
    orch.close()
    env.close()
    print(f"\n结构化日志: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
