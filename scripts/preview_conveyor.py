#!/usr/bin/env python
"""预览传送带场景：空转若干步让零件入场，存截图。"""

import imageio.v2 as iio

from lingxi.scene.registry import build_scene

spec, env, session = build_scene("conveyor", seed=42)
session.settle(300)  # 空转 300 步：应入场约 5 个零件并排队
base = env.unwrapped
print("spawned:", base.parts_spawned())
for pid in ("part_red_01", "part_blue_01", "part_red_02"):
    print(pid, [round(float(v), 3) for v in base.objects[pid].pose.sp.p])
session.capture_frame()
iio.imwrite("artifacts/images/conveyor_preview.png", session.last_frame)
env.close()
print("saved artifacts/images/conveyor_preview.png")
