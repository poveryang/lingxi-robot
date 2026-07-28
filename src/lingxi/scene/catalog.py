"""全场景对象目录：所有场景的对象语义元数据与中文名（纯数据，无仿真依赖）。

对象 ID 全局唯一（跨场景不重名），world_model / resolver 按合并目录工作——
快照构建时自然只包含当前环境实际存在的对象。
"""

from __future__ import annotations

import random

# ---------------- 桌面 desk_v4：果冻盒/香蕉/苹果/真实罐头/真实易碎盘 ----------------
DESK_OBJECTS = {
    # UI-SEM-01-R4：果冻/香蕉=breakable（易破）；盘子=fragile（易碎）；文案严格区分
    "gelatin_box_01": dict(category="box", color="red", shape="box",
                           affordances=["pickable", "stackable"], weight="light",
                           breakable=True),
    "banana_01": dict(category="banana", color="yellow", shape="banana",
                      affordances=["pickable"], weight="light", breakable=True),
    "apple_01": dict(category="apple", color="red", shape="apple",
                     affordances=["pickable", "stackable"], weight="light"),
    "safe_can_01": dict(category="can", color=None, shape="can",
                        affordances=["pickable"], weight="heavy",
                        mass_kg=0.4085278809070587),
    "plate_01": dict(category="plate", color=None, shape="plate",
                     affordances=["perceptible", "stackable"],
                     material="ceramic", fragile=True, weight="light",
                     mass_kg=0.5680516958236694,
                     max_supported_mass_kg=0.30),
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

PACKAGE_IDS = tuple(f"package_{i:02d}" for i in range(1, 7))
PACKAGE_NG_SEED = 20260725
PACKAGE_NG_COUNT = 1
# NG 盒限定在第 3–5 位（不放第一个也不放最后一个，顺序不至于太可预测）。
_PACKAGE_NG_POOL = PACKAGE_IDS[2:5]  # package_03 / 04 / 05
_PACKAGE_NG_IDS = frozenset(
    random.Random(PACKAGE_NG_SEED).sample(list(_PACKAGE_NG_POOL), k=PACKAGE_NG_COUNT)
)

PACKAGE_OBJECTS = {
    **{
        oid: dict(
            category="box",
            color=None,
            shape="box",
            affordances=["pickable", "stackable"],
            weight="light",
            ng=oid in _PACKAGE_NG_IDS,
        )
        for oid in PACKAGE_IDS
    },
    "ok_bin_01": dict(
        category="bin",
        color="green",
        shape="box",
        affordances=["container"],
        position_hint="left",
        role="ok_bin",
    ),
    "ng_bin_01": dict(
        category="bin",
        color="gray",
        shape="box",
        affordances=["container"],
        position_hint="right",
        role="ng_bin",
    ),
    "inspect_platform_01": dict(
        category="platform",
        color="blue",
        shape="platform",
        affordances=["stackable"],
        role="inspect_platform",
    ),
}

OBJECT_META = {**DESK_OBJECTS, **CONVEYOR_OBJECTS, **PACKAGE_OBJECTS}

CN_NAMES = {
    "gelatin_box_01": "果冻盒", "banana_01": "香蕉", "apple_01": "苹果",
    "safe_can_01": "午餐肉罐头", "plate_01": "盘子", "rubiks_01": "魔方",
    "left_bin_01": "左边的灰色盒子", "right_bin_01": "右边的黄色盒子",
    **{f"part_padlock_{i:02d}": f"挂锁{i}号" for i in range(1, 6)},
    **{f"part_clamp_{i:02d}": f"夹钳{i}号" for i in range(1, 6)},
    "part_foam_brick_01": "泡棉块1号", "part_foam_brick_02": "泡棉块2号",
    "part_foam_brick_03": "泡棉块3号",
    "defect_bin_01": "左边的物料盒", "good_bin_01": "右边的物料盒",
    **{f"package_{i:02d}": f"成品盒{i}" for i in range(1, 7)},
    "ok_bin_01": "OK盒",
    "ng_bin_01": "NG盒",
    "inspect_platform_01": "检视平台",
}

# 检测类别名（模型输出的英文 shape）→ 中文，用于面向用户的文案；未知类别原样返回
# UI-SEM-01-R4：面板/低置信短名固定为 果冻/香蕉/苹果/罐头/盘子/魔方
CN_SHAPES = {
    "box": "盒子", "gelatin_box": "果冻", "banana": "香蕉", "apple": "苹果",
    "can": "罐头", "potted_meat_can": "罐头",
    "plate": "盘子", "rubiks": "魔方", "cube": "方块",
    "padlock": "挂锁", "clamp": "夹钳", "foam_brick": "泡棉块",
}

# UI/RGBD 短名（单件无编号）；对话 CN_NAMES 可保留更口语的长名
UI_BASE_CN = {
    "gelatin_box_01": "果冻", "banana_01": "香蕉", "apple_01": "苹果",
    "safe_can_01": "罐头", "plate_01": "盘子", "rubiks_01": "魔方",
    "left_bin_01": "左侧盒", "right_bin_01": "右侧盒",
    **{f"part_padlock_{i:02d}": "挂锁" for i in range(1, 6)},
    **{f"part_clamp_{i:02d}": "夹钳" for i in range(1, 6)},
    **{f"part_foam_brick_{i:02d}": "泡棉块" for i in range(1, 4)},
    "defect_bin_01": "物料盒", "good_bin_01": "物料盒",
    **{f"package_{i:02d}": "成品盒" for i in range(1, 7)},
    "ok_bin_01": "OK盒",
    "ng_bin_01": "NG盒",
    "inspect_platform_01": "检视平台",
}
# 场景对象列表面板不展示料盒（内部规划/inside 文案仍可用 display_base_name）
UI_STATUS_HIDDEN_IDS = frozenset({
    "left_bin_01", "right_bin_01", "defect_bin_01", "good_bin_01",
    "ok_bin_01", "ng_bin_01", "inspect_platform_01",
})
UI_BASE_EN = {
    "gelatin_box_01": "gelatin-box", "banana_01": "banana", "apple_01": "apple",
    "safe_can_01": "meat-can", "plate_01": "plate", "rubiks_01": "rubiks",
    "left_bin_01": "left-bin", "right_bin_01": "right-bin",
    **{f"part_padlock_{i:02d}": "padlock" for i in range(1, 6)},
    **{f"part_clamp_{i:02d}": "clamp" for i in range(1, 6)},
    **{f"part_foam_brick_{i:02d}": "foam-brick" for i in range(1, 4)},
    "defect_bin_01": "left-bin", "good_bin_01": "right-bin",
    **{f"package_{i:02d}": "package" for i in range(1, 7)},
    "ok_bin_01": "ok-bin",
    "ng_bin_01": "ng-bin",
    "inspect_platform_01": "inspect-platform",
}
EN_SHAPES = {
    "box": "box", "gelatin_box": "gelatin-box", "banana": "banana", "apple": "apple",
    "can": "meat-can", "potted_meat_can": "meat-can", "plate": "plate",
    "rubiks": "rubiks", "cube": "cube",
    "padlock": "padlock", "clamp": "clamp", "foam_brick": "foam-brick",
}

# 闭集「确定已知」展示门（仅视觉/语义；≠ ModelDetector 推理阈值）
DETECTION_DISPLAY_CONF = 0.90
# 低置信框/文字色（RGB）；高置信沿用 annotate 原绿色
DETECTION_LOW_CONF_COLOR = (255, 220, 0)
DETECTION_HIGH_CONF_COLOR = (0, 255, 0)


def cn_name(object_or_shape: str) -> str:
    """对象 ID 或检测类别名 → 中文；查不到原样返回（不向用户漏内部 ID 的兜底）。"""
    return CN_NAMES.get(object_or_shape) or CN_SHAPES.get(object_or_shape) or object_or_shape


def display_base_name(object_id: str, *, lang: str = "zh") -> str:
    """单对象基础展示名（无编号、无下划线 ID）。"""
    if lang == "en":
        return (UI_BASE_EN.get(object_id)
                or EN_SHAPES.get(object_id)
                or object_id.replace("_", "-"))
    return (UI_BASE_CN.get(object_id)
            or CN_SHAPES.get(object_id)
            or cn_name(object_id))


def display_names_for_ids(object_ids: list[str], *, lang: str = "zh") -> dict[str, str]:
    """按出现顺序编号：同类仅 1 件去编号；≥2 件 →「苹果-1」「apple-1」。"""
    bases = {oid: display_base_name(oid, lang=lang) for oid in object_ids}
    counts: dict[str, int] = {}
    for oid in object_ids:
        counts[bases[oid]] = counts.get(bases[oid], 0) + 1
    seen: dict[str, int] = {}
    out: dict[str, str] = {}
    for oid in object_ids:
        base = bases[oid]
        if counts[base] <= 1:
            out[oid] = base
            continue
        seen[base] = seen.get(base, 0) + 1
        out[oid] = f"{base}-{seen[base]}"
    return out


def detection_display_label(
    shape: str | None,
    confidence: float | None,
    *,
    bound_oid: str | None = None,
    name_by_oid: dict[str, str] | None = None,
    ovd_suffix: str | None = None,
    lang: str = "zh",
    detector_class: str | None = None,
) -> str:
    """RGBD/YOLO 可视化标签：人可读名；conf<0.90 →「苹果（86%）」；禁止内部 ID。

    实例短名优先（含低置信）：YOLO 将 gelatin_box 映射为语义 shape=box，
    若低置信只按 shape 查表会误显示「盒子」。
    """
    conf = float(confidence) if confidence is not None else 1.0
    if bound_oid and name_by_oid and bound_oid in name_by_oid:
        base = name_by_oid[bound_oid]
    elif bound_oid:
        base = display_base_name(bound_oid, lang=lang)
    else:
        key = detector_class or shape or ""
        if lang == "en":
            base = (EN_SHAPES.get(key)
                    or EN_SHAPES.get(shape or "")
                    or (key or "object").replace("_", "-"))
        else:
            base = (CN_SHAPES.get(key)
                    or CN_SHAPES.get(shape or "")
                    or (cn_name(key) if key else "物体"))
    if conf < DETECTION_DISPLAY_CONF:
        pct = int(round(conf * 100))
        # 低置信：短名+百分比；不写「疑似」、不暴露内部 ID
        if lang == "en":
            tag = f"{base} ({pct}%)"
        else:
            tag = f"{base}（{pct}%）"
    else:
        tag = base
    if ovd_suffix:
        tag = f"{tag}/{ovd_suffix}"
    return tag


def object_display_tags(object_id: str, attributes: dict | None = None) -> list[str]:
    """场景对象面板风险标签：盘子⚠易碎、果冻/香蕉⚠易破、罐头⚠重；无质量/位姿数值。"""
    attrs = attributes if attributes is not None else physical_attributes(object_id)
    tags: list[str] = []
    # 严格：fragile→易碎，breakable→易破（不得混用）
    if attrs.get("fragile"):
        tags.append("⚠易碎")
    if attrs.get("breakable"):
        tags.append("⚠易破")
    if attrs.get("weight") == "heavy":
        tags.append("⚠重")
    if attrs.get("ui_label") == "OVD/未学会" or attrs.get("ovd"):
        tags.append("OVD/未学会")
    return tags


def is_ng(object_id: str) -> bool:
    """查询对象是否为隐藏 NG 标签（仅供策略分流，不进入 UI 文案）。"""
    return bool(OBJECT_META.get(object_id, {}).get("ng", False))


# ---------------- 运行时属性覆盖层（对话教属性） ----------------
_ATTRIBUTE_OVERLAY: dict[str, dict] = {}

MATERIAL_DEFAULTS = {"glass": {"fragile": True}, "ceramic": {"fragile": True}}

PHYSICAL_ATTR_KEYS = (
    "material", "fragile", "breakable", "weight", "stackable",
    "mass_kg", "max_supported_mass_kg",
)
TEACHABLE_ATTR_KEYS = ("material", "fragile", "breakable", "weight", "stackable")


def teach_attributes(object_id: str, patch: dict) -> dict:
    """写入用户教的属性（None 值忽略），返回该对象合并后的完整物理属性。"""
    entry = _ATTRIBUTE_OVERLAY.setdefault(object_id, {})
    entry.update({k: v for k, v in patch.items()
                  if k in TEACHABLE_ATTR_KEYS and v is not None})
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
