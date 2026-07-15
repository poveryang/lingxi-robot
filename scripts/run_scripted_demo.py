#!/usr/bin/env python
"""阶段 B 验收：不接 LLM 的确定性技能闭环。

pick(red_cube_01) → place_in(red_cube_01, left_bin_01) → verify(inside)

用法：
  uv run python scripts/run_scripted_demo.py            # 单次 + 存视频
  uv run python scripts/run_scripted_demo.py -n 10      # 固定种子连跑 10 次验收
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym

import lingxi.simulation.desk_scene  # noqa: F401 - 注册环境
from lingxi.execution.session import RobotSession
from lingxi.skills.core import pick, place_in, verify

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_once(seed: int, save_video: bool, object_id: str, target_id: str) -> bool:
    env = gym.make(
        "DeskCollaboration-v1",
        obs_mode="none",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        reward_mode="none",
        sim_backend="physx_cpu",
    )
    env.reset(seed=seed)
    session = RobotSession(env, capture_every=2 if save_video else 10**9)

    results = [
        pick(session, object_id),
    ]
    if results[-1].success:
        results.append(place_in(session, object_id, target_id))
    if results[-1].success:
        results.append(verify(session, "object_inside_target", object_id, target_id))

    for r in results:
        print(f"  {json.dumps(r.to_dict(), ensure_ascii=False)}")
    ok = all(r.success for r in results)

    if save_video:
        path = session.flush_video(
            REPO_ROOT / "artifacts" / "videos" / f"scripted_demo_seed{seed}.mp4")
        print(f"  视频: {path}")
    env.close()
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--object", default="red_cube_01")
    parser.add_argument("--target", default="left_bin_01")
    parser.add_argument("--vary-seed", action="store_true",
                        help="每次运行使用不同种子（seed+i）")
    args = parser.parse_args()

    passed = 0
    for i in range(args.runs):
        seed = args.seed + (i if args.vary_seed else 0)
        print(f"[run {i + 1}/{args.runs}] seed={seed}")
        passed += run_once(seed, save_video=(args.runs == 1), object_id=args.object,
                           target_id=args.target)
    print(f"\n通过 {passed}/{args.runs}")
    return 0 if passed == args.runs else 1


if __name__ == "__main__":
    raise SystemExit(main())
