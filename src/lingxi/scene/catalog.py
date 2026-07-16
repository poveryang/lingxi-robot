"""全场景对象目录：所有场景的对象语义元数据与中文名（纯数据，无仿真依赖）。

对象 ID 全局唯一（跨场景不重名），world_model / resolver 按合并目录工作——
快照构建时自然只包含当前环境实际存在的对象。
"""

from __future__ import annotations

# ---------------- 桌面协作场景 ----------------
DESK_OBJECTS = {
    "red_cube_01": dict(category="cube", color="red", shape="cube",
                        affordances=["pickable", "stackable"]),
    "red_cylinder_01": dict(category="cylinder", color="red", shape="cylinder",
                            affordances=["pickable"]),
    "blue_cube_01": dict(category="cube", color="blue", shape="cube",
                         affordances=["pickable", "stackable"]),
    "left_bin_01": dict(category="bin", color="gray", shape="box",
                        affordances=["container"], position_hint="left"),
    "right_bin_01": dict(category="bin", color="yellow", shape="box",
                         affordances=["container"], position_hint="right"),
}

# ---------------- 工业流水线场景 ----------------
# 红色零件 = 缺陷件（demo 叙事），蓝色零件 = 合格件
CONVEYOR_OBJECTS = {
    **{f"part_red_{i:02d}": dict(category="part", color="red", shape="cube",
                                 affordances=["pickable"]) for i in (1, 2, 3)},
    **{f"part_blue_{i:02d}": dict(category="part", color="blue", shape="cube",
                                  affordances=["pickable"]) for i in (1, 2, 3)},
    "defect_bin_01": dict(category="bin", color="gray", shape="box",
                          affordances=["container"], position_hint="left"),
    "good_bin_01": dict(category="bin", color="yellow", shape="box",
                        affordances=["container"], position_hint="right"),
}

OBJECT_META = {**DESK_OBJECTS, **CONVEYOR_OBJECTS}

CN_NAMES = {
    "red_cube_01": "红色方块", "red_cylinder_01": "红色圆柱体", "blue_cube_01": "蓝色方块",
    "left_bin_01": "左边的灰色盒子", "right_bin_01": "右边的黄色盒子",
    "part_red_01": "红色零件1号", "part_red_02": "红色零件2号", "part_red_03": "红色零件3号",
    "part_blue_01": "蓝色零件1号", "part_blue_02": "蓝色零件2号", "part_blue_03": "蓝色零件3号",
    "defect_bin_01": "左边的废料盒", "good_bin_01": "右边的成品盒",
}
