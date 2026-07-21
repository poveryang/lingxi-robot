"""全场景对象目录：所有场景的对象语义元数据与中文名（纯数据，无仿真依赖）。

对象 ID 全局唯一（跨场景不重名），world_model / resolver 按合并目录工作——
快照构建时自然只包含当前环境实际存在的对象。
"""

from __future__ import annotations

# ---------------- 桌面：果冻盒/香蕉/苹果/棒球/杯子；魔方 O1 客座（在线学习） ----------------
DESK_OBJECTS = {
    "gelatin_box_01": dict(category="box", color="red", shape="box",
                           affordances=["pickable", "stackable"], weight="light"),
    "banana_01": dict(category="banana", color="yellow", shape="banana",
                      affordances=["pickable"], weight="light"),
    "apple_01": dict(category="apple", color="red", shape="apple",
                     affordances=["pickable", "stackable"], weight="light"),
    "baseball_01": dict(category="ball", color=None, shape="ball",
                        affordances=["pickable"], weight="light"),
    "cup_01": dict(category="cup", color="green", shape="cup",
                   affordances=["pickable"],
                   material="ceramic", fragile=True, weight="light"),
    # O1 客座：六面不同，在线学习理想对象；guest_object=True 时 spawn
    "rubiks_01": dict(category="cube", color=None, shape="rubiks",
                      affordances=["pickable", "stackable"],
                      material="plastic", weight="light", guest=True),
    "left_bin_01": dict(category="bin", color="gray", shape="box",
                        affordances=["container"], position_hint="left"),
    "right_bin_01": dict(category="bin", color="yellow", shape="box",
                         affordances=["container"], position_hint="right"),
}

# ---------------- 流水线：v2 闭集=挂锁+夹钳（各5）；泡棉保留兼容 v1 布局 ----------------
CONVEYOR_OBJECTS = {
    **{f"part_padlock_{i:02d}": dict(
        category="padlock", color=None, shape="padlock",
        affordances=["pickable"], defect=True)
       for i in range(1, 6)},
    **{f"part_clamp_{i:02d}": dict(
        category="clamp", color=None, shape="clamp",
        affordances=["pickable"], defect=False)
       for i in range(1, 6)},
    # v1 兼容（layout=v1 仍会 spawn）；不再作为主演示/guest
    **{f"part_foam_brick_{i:02d}": dict(
        category="foam_brick", color=None, shape="foam_brick",
        affordances=["pickable"], defect=False, legacy=True)
       for i in range(1, 4)},
    "defect_bin_01": dict(category="bin", color="gray", shape="box",
                          affordances=["container"], position_hint="left"),
    "good_bin_01": dict(category="bin", color="yellow", shape="box",
                        affordances=["container"], position_hint="right"),
}

OBJECT_META = {**DESK_OBJECTS, **CONVEYOR_OBJECTS}

CN_NAMES = {
    "gelatin_box_01": "果冻盒", "banana_01": "香蕉", "apple_01": "苹果",
    "baseball_01": "棒球", "cup_01": "绿色杯子", "rubiks_01": "魔方",
    "left_bin_01": "左边的灰色盒子", "right_bin_01": "右边的黄色盒子",
    **{f"part_padlock_{i:02d}": f"挂锁{i}号" for i in range(1, 6)},
    **{f"part_clamp_{i:02d}": f"夹钳{i}号" for i in range(1, 6)},
    "part_foam_brick_01": "泡棉块1号", "part_foam_brick_02": "泡棉块2号",
    "part_foam_brick_03": "泡棉块3号",
    "defect_bin_01": "左边的废料盒", "good_bin_01": "右边的成品盒",
}


# ---------------- 运行时属性覆盖层（对话教属性） ----------------
_ATTRIBUTE_OVERLAY: dict[str, dict] = {}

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
