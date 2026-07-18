"""全场景对象目录：所有场景的对象语义元数据与中文名（纯数据，无仿真依赖）。

对象 ID 全局唯一（跨场景不重名），world_model / resolver 按合并目录工作——
快照构建时自然只包含当前环境实际存在的对象。
"""

from __future__ import annotations

# ---------------- 桌面协作场景 ----------------
DESK_OBJECTS = {
    "red_cube_01": dict(category="cube", color="red", shape="cube",
                        affordances=["pickable", "stackable"],
                        material="wood", weight="light"),
    "red_cylinder_01": dict(category="cylinder", color="red", shape="cylinder",
                            affordances=["pickable"],
                            material="metal", weight="heavy"),
    "blue_cube_01": dict(category="cube", color="blue", shape="cube",
                         affordances=["pickable", "stackable"],
                         material="plastic", weight="light"),
    "cup_01": dict(category="cup", color="green", shape="cylinder",
                   affordances=["pickable"],
                   material="ceramic", fragile=True, weight="light"),
    "banana_01": dict(category="banana", color="yellow", shape="banana",
                      affordances=["pickable"], weight="light"),
    "soup_can_01": dict(category="can", color=None, shape="can",
                        affordances=["pickable"], material="metal"),
    "marker_01": dict(category="marker", color=None, shape="marker",
                      affordances=["pickable"], weight="light"),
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
    "red_cube_01": "红色方块", "red_cylinder_01": "红色圆柱体", "blue_cube_01": "蓝色方块", "cup_01": "绿色杯子", "banana_01": "香蕉", "soup_can_01": "番茄汤罐", "marker_01": "记号笔",
    "left_bin_01": "左边的灰色盒子", "right_bin_01": "右边的黄色盒子",
    "part_red_01": "红色零件1号", "part_red_02": "红色零件2号", "part_red_03": "红色零件3号",
    "part_blue_01": "蓝色零件1号", "part_blue_02": "蓝色零件2号", "part_blue_03": "蓝色零件3号",
    "defect_bin_01": "左边的废料盒", "good_bin_01": "右边的成品盒",
}


# ---------------- 运行时属性覆盖层（对话教属性） ----------------
# 用户在对话中教的属性（"蓝色方块里是鸡蛋，很脆弱"→ fragile=True）存这里，
# 快照构建时与静态目录合并（覆盖层优先）。场景切换/重置时清空。
_ATTRIBUTE_OVERLAY: dict[str, dict] = {}

# 材质 → 默认属性推断（教了材质就不用再教易碎）
MATERIAL_DEFAULTS = {"glass": {"fragile": True}, "ceramic": {"fragile": True}}

PHYSICAL_ATTR_KEYS = ("material", "fragile", "weight", "stackable")


def teach_attributes(object_id: str, patch: dict) -> dict:
    """写入用户教的属性（None 值忽略），返回该对象合并后的完整物理属性。"""
    entry = _ATTRIBUTE_OVERLAY.setdefault(object_id, {})
    entry.update({k: v for k, v in patch.items()
                  if k in PHYSICAL_ATTR_KEYS and v is not None})
    if entry.get("material") in MATERIAL_DEFAULTS and "fragile" not in entry:
        entry.update(MATERIAL_DEFAULTS[entry["material"]])
    return physical_attributes(object_id)


def physical_attributes(object_id: str) -> dict:
    """静态目录 + 运行时覆盖层合并后的物理属性（覆盖层优先）。"""
    meta = OBJECT_META.get(object_id, {})
    base = {k: meta[k] for k in PHYSICAL_ATTR_KEYS if k in meta}
    return {**base, **_ATTRIBUTE_OVERLAY.get(object_id, {})}


def clear_taught_attributes():
    _ATTRIBUTE_OVERLAY.clear()
