#!/usr/bin/env python
"""阶段 A 冒烟测试：headless 跑通官方 PickCube-v1 并保存视频。

使用 ManiSkill 官方 Panda 运动规划方案（非学习策略），验证：
  1. 无显示器时仿真 + 渲染可以稳定运行；
  2. 固定任务能够连续成功；
  3. 能保存执行视频到 artifacts/videos/。

用法：uv run python scripts/run_pick_cube.py [-n 3] [--seed 42]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import mani_skill.envs  # noqa: F401 - 注册环境
from mani_skill.examples.motionplanning.panda.solutions import solvePickCube
from mani_skill.utils.wrappers.record import RecordEpisode

REPO_ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = REPO_ROOT / "artifacts" / "videos"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--num-episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    env = gym.make(
        "PickCube-v1",
        obs_mode="none",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        reward_mode="sparse",
        sim_backend="auto",
    )
    env = RecordEpisode(
        env,
        output_dir=str(VIDEO_DIR),
        save_video=True,
        save_trajectory=False,
        video_fps=30,
    )

    successes = 0
    for i in range(args.num_episodes):
        seed = args.seed + i
        res = solvePickCube(env, seed=seed, debug=False, vis=False)
        success = bool(res[-1]["success"]) if isinstance(res, tuple) else False
        successes += success
        print(f"[episode {i}] seed={seed} success={success}")
    env.close()

    print(f"\n成功率: {successes}/{args.num_episodes}")
    print(f"视频已保存到: {VIDEO_DIR}")
    return 0 if successes == args.num_episodes else 1


if __name__ == "__main__":
    raise SystemExit(main())
