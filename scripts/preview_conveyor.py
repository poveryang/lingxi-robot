#!/usr/bin/env python
"""预览传送带场景：空转若干步让零件入场，存截图。"""

import imageio.v2 as iio

from lingxi.scene.registry import build_scene
from lingxi.simulation.conveyor_scene import SPAWN_Y, STATION_Y

spec, env, session = build_scene("conveyor", seed=42)
base = env.unwrapped
# 空转到队首零件抵达工位再多入场几件：入场→工位行程 + 4 个入场节拍
steps = int((STATION_Y - SPAWN_Y) / base.belt_step) + base.spawn_every * 4
session.settle(steps)
print(f"settled {steps} steps, spawned: {base.parts_spawned()}")
for pid in ("part_screwdriver_01", "part_hammer_01", "part_screwdriver_02"):
    print(pid, [round(float(v), 3) for v in base.objects[pid].pose.sp.p])
session.capture_frame()
iio.imwrite("artifacts/images/conveyor_preview.png", session.last_frame)
env.close()
print("saved artifacts/images/conveyor_preview.png")
