#!/usr/bin/env python
"""G2 感知/真值双轨误差报告：两场景各出毫米误差表 + 标注图 + 深度伪彩图。"""

import imageio.v2 as iio
import numpy as np

from lingxi.perception.rgbd import RGBDPerceptor, annotate, associate, depth_colormap
from lingxi.scene.catalog import CONVEYOR_OBJECTS, DESK_OBJECTS
from lingxi.scene.registry import build_scene

for key, meta, settle in (("desk", DESK_OBJECTS, 60), ("conveyor", CONVEYOR_OBJECTS, 900)):
    spec, env, session = build_scene(key, seed=42)
    base = env.unwrapped
    session.settle(settle)   # 桌面落稳 / 流水线入场数件（此处主线程步进安全：无编排器）
    per = RGBDPerceptor(env, classify_shape=(key == "desk"))
    frame = per.capture()
    truth = {oid: np.asarray(a.pose.sp.p)
             for oid, a in base.objects.items()
             if "pickable" in meta.get(oid, {}).get("affordances", [])}
    # 场外停车的零件不参与（传送带回收池）
    truth = {k: v for k, v in truth.items() if abs(v[0]) < 1.0 and abs(v[1]) < 1.3}
    assigned = associate(frame.detections, truth, meta)
    print(f"\n=== {key}: 检测 {len(frame.detections)} 个，真值在场 {len(truth)} 个 ===")
    errs = []
    for oid, tpos in sorted(truth.items()):
        d = assigned.get(oid)
        if d is None:
            print(f"  {oid:<18} 未关联到检测")
            continue
        e = (d.position - tpos) * 1000
        errs.append(np.linalg.norm(e))
        print(f"  {oid:<18} 误差 {np.linalg.norm(e):6.1f}mm  "
              f"(dx {e[0]:+5.1f} dy {e[1]:+5.1f} dz {e[2]:+5.1f})  shape={d.shape}")
    if errs:
        print(f"  -- 平均 {np.mean(errs):.1f}mm  最大 {np.max(errs):.1f}mm  "
              f"关联 {len(errs)}/{len(truth)}")
    iio.imwrite(f"artifacts/images/percep_{key}_rgb.png", annotate(frame, assigned))
    iio.imwrite(f"artifacts/images/percep_{key}_depth.png",
                depth_colormap(frame.depth_m))
    env.close()
print("\n图像已存 artifacts/images/percep_*.png")
