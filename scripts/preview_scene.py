#!/usr/bin/env python
"""构建 DeskCollaboration-v1 并保存两路相机截图，用于人工确认布局。"""

from pathlib import Path

import gymnasium as gym
import imageio.v2 as iio

import lingxi.simulation.desk_scene  # noqa: F401 - 注册环境

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "artifacts" / "images"


def main():
    env = gym.make(
        "DeskCollaboration-v1",
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        reward_mode="none",
        sim_backend="physx_cpu",
    )
    obs, _ = env.reset(seed=42)

    frame = env.render()  # human render camera
    iio.imwrite(OUT / "desk_scene_render.png", frame[0].cpu().numpy() if hasattr(frame, "cpu") else frame[0])

    rgb = obs["sensor_data"]["front_camera"]["rgb"][0].cpu().numpy()
    iio.imwrite(OUT / "desk_scene_front_camera.png", rgb)
    depth = obs["sensor_data"]["front_camera"]["depth"][0, ..., 0].cpu().numpy()
    print("front_camera rgb:", rgb.shape, "depth range:", depth.min(), depth.max())
    print("actors:", sorted(env.unwrapped.objects.keys()))
    env.close()
    print(f"截图已保存到 {OUT}")


if __name__ == "__main__":
    main()
