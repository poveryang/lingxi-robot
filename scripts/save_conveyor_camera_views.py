#!/usr/bin/env python
"""流水线相机验证：RGBD 与渲染视角截图。"""

from pathlib import Path

import imageio.v2 as iio

from lingxi.scene.registry import build_scene

OUT = Path("artifacts/images")
OUT.mkdir(parents=True, exist_ok=True)

spec, env, session = build_scene("conveyor", seed=42)
base = env.unwrapped
session.settle(80)

sensor = base.scene.sensors["front_camera"]
base.scene.update_render()
sensor.capture()
obs = sensor.get_obs(rgb=True, depth=False, position=False, segmentation=False)
rgbd = obs["rgb"]
if hasattr(rgbd, "cpu"):
    rgbd = rgbd[0].cpu().numpy()
iio.imwrite(OUT / "conveyor_rgbd_view.png", rgbd)
print(f"saved {OUT / 'conveyor_rgbd_view.png'}")

session.capture_frame()
iio.imwrite(OUT / "conveyor_render_view.png", session.last_frame)
print(f"saved {OUT / 'conveyor_render_view.png'}")

env.close()
