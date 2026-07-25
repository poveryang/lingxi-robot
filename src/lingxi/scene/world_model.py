"""真值场景图：把仿真状态翻译成结构化对象列表。

设计原则：
- 几何判定是纯函数（可单元测试，不需要开仿真）；
- WorldModel 只是薄封装，从 env 读位姿后调用纯函数；
- 输出格式即规划书第 8 节的对象 JSON，直接喂给歧义解析器和 LLM。
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from lingxi.scene.catalog import OBJECT_META
from lingxi.simulation.desk_scene import (
    BIN_FLOOR_HALF_H,
    BIN_INNER_EXTENTS,
    BIN_INNER_HALF,
    BIN_WALL_HALF_H,
)

PICKABLE_IDS = [oid for oid, m in OBJECT_META.items() if "pickable" in m["affordances"]]
CONTAINER_IDS = [oid for oid, m in OBJECT_META.items() if "container" in m["affordances"]]

# 物体中心落入此高度以下且 xy 在内腔中，判定为"在容器内"
BIN_TOP_Z = 2 * BIN_FLOOR_HALF_H + 2 * BIN_WALL_HALF_H  # 壁沿高度（桌面）
# 流水线纯函数默认 = 生产 v1（0.12）；v2/运行时由 build_snapshot(conveyor_inner_half=…) 传入
CONVEYOR_BIN_INNER_HALF = 0.12
CONVEYOR_BIN_TOP_Z = 2 * BIN_FLOOR_HALF_H + 2 * 0.045
CONVEYOR_BIN_IDS = frozenset({"defect_bin_01", "good_bin_01"})
PACKAGE_BIN_EXTENTS = {
    "ok_bin_01": (0.115, 0.115, 0.095, 0.095),
    "ng_bin_01": (0.115, 0.115, 0.095, 0.095),
}
# 仅用于 place_in 的释放网格上界（保守取值提升 IK 可达稳定性，不影响真实内腔判定）。
PACKAGE_RELEASE_GRID_HALF = 0.095


def bin_geom(bin_id: str, inner_half: float | None = None) -> tuple[float, float]:
    """返回 (inner_half, top_z)。流水线可传入 env.bin_inner_half。
    桌面异形盒：返回 max(extents) 供释放网格上界；精确归属见 bin_inner_extents。"""
    if bin_id in CONVEYOR_BIN_IDS:
        half = CONVEYOR_BIN_INNER_HALF if inner_half is None else float(inner_half)
        return half, CONVEYOR_BIN_TOP_Z
    if bin_id in PACKAGE_BIN_EXTENTS:
        return PACKAGE_RELEASE_GRID_HALF, BIN_TOP_Z
    if bin_id in BIN_INNER_EXTENTS:
        return max(BIN_INNER_EXTENTS[bin_id]), BIN_TOP_Z
    return BIN_INNER_HALF, BIN_TOP_Z


def bin_inner_extents(
    bin_id: str, inner_half: float | None = None,
) -> tuple[float, float, float, float]:
    """相对盒锚点的内侧开口 (x_neg, x_pos, y_neg, y_pos)。"""
    if bin_id in PACKAGE_BIN_EXTENTS:
        return PACKAGE_BIN_EXTENTS[bin_id]
    if bin_id in BIN_INNER_EXTENTS:
        return BIN_INNER_EXTENTS[bin_id]
    half, _ = bin_geom(bin_id, inner_half=inner_half)
    return (half, half, half, half)


def is_point_in_bin(point: np.ndarray, bin_pos: np.ndarray,
                    inner_half: float = BIN_INNER_HALF,
                    top_z: float = BIN_TOP_Z,
                    extents: tuple[float, float, float, float] | None = None,
                    ) -> bool:
    """纯几何判定：点是否在容器内腔中（xy 在内腔、z 不高于叠放允许高度）。

    z 上界 top_z+0.08：容纳"物体落在盒内另一物体上"的情形（如圆柱立在方块顶，
    中心 ≈0.08）——语义上它仍在盒子里；携带高度（≥0.2）不会误判。"""
    dx = float(point[0] - bin_pos[0])
    dy = float(point[1] - bin_pos[1])
    if extents is None:
        xn = xp = yn = yp = float(inner_half)
    else:
        xn, xp, yn, yp = (float(v) for v in extents)
    return bool(-xn <= dx <= xp and -yn <= dy <= yp and point[2] <= top_z + 0.08)


def containment_of(obj_pos: np.ndarray, bin_positions: dict[str, np.ndarray],
                   conveyor_inner_half: float | None = None) -> Optional[str]:
    """几何归属。conveyor_inner_half=None → 流水线用 v1 默认 0.12。"""
    for bin_id, bpos in bin_positions.items():
        half = (conveyor_inner_half if bin_id in CONVEYOR_BIN_IDS else None)
        _inner, top_z = bin_geom(bin_id, inner_half=half)
        extents = bin_inner_extents(bin_id, inner_half=half)
        if is_point_in_bin(obj_pos, bpos, top_z=top_z, extents=extents):
            return bin_id
    return None


def half_height(obj_id: str) -> float:
    """物体半高（放置高度计算与几何判定用）。"""
    from lingxi.simulation.desk_scene import CUBE_HALF

    _YCB_HALF = {
        "gelatin_box_01": 0.016, "banana_01": 0.019, "apple_01": 0.036,
        "safe_can_01": 0.041813795, "plate_01": 0.01466962,
        "rubiks_01": 0.030,
        **{f"part_padlock_{i:02d}": 0.025 for i in range(1, 6)},
        **{f"part_clamp_{i:02d}": 0.015 for i in range(1, 6)},
        "part_foam_brick_01": 0.022, "part_foam_brick_02": 0.022,
        "part_foam_brick_03": 0.022,
    }
    if obj_id in _YCB_HALF:
        return _YCB_HALF[obj_id]
    return CUBE_HALF


def is_on_top(obj_pos: np.ndarray, tgt_pos: np.ndarray, obj_half: float, tgt_half: float,
              xy_tol: float = 0.03, z_tol: float = 0.02) -> bool:
    """obj 是否叠放在 tgt 上：xy 对齐，obj 底面贴合 tgt 顶面。"""
    dx, dy = abs(obj_pos[0] - tgt_pos[0]), abs(obj_pos[1] - tgt_pos[1])
    gap = (obj_pos[2] - obj_half) - (tgt_pos[2] + tgt_half)
    return bool(dx <= xy_tol and dy <= xy_tol and abs(gap) <= z_tol)


def is_next_to(obj_pos: np.ndarray, ref_pos: np.ndarray,
               min_d: float = 0.03, max_d: float = 0.14,
               max_z: float = 0.08) -> bool:
    """obj 是否在 ref 旁边：桌面高度、水平距离在近邻范围内。"""
    d = float(np.hypot(obj_pos[0] - ref_pos[0], obj_pos[1] - ref_pos[1]))
    return bool(min_d <= d <= max_d and obj_pos[2] <= max_z)


def concave_plate_stability(
    before: np.ndarray,
    after: np.ndarray,
    q_wxyz: np.ndarray,
    plate_position: np.ndarray,
    *,
    grasped: bool,
    settle_steps: int,
) -> dict:
    """验收真实凹盘上的物体稳定性，不套用平顶 bbox 判定。

    ``029_plate`` 的承托面低于盘沿，通用 :func:`is_on_top` 会把真实稳定
    放置误判为失败。这里固化 DESK-SAFE-01 的物理验收口径：释放后额外
    settle 30 steps，三维漂移不超过 2mm、竖直倾角不超过 10°、物体中心
    距盘心不超过 40mm。调用方负责在 settle 前后采样位姿。
    """
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    q = np.asarray(q_wxyz, dtype=float)
    plate = np.asarray(plate_position, dtype=float)
    if before.shape != (3,) or after.shape != (3,) or plate.shape != (3,):
        raise ValueError("before/after/plate_position 必须是 xyz 三向量")
    if q.shape != (4,):
        raise ValueError("q_wxyz 必须是四元数 [w,x,y,z]")
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        raise ValueError("q_wxyz 不得为零四元数")
    q = q / norm
    z_axis_cos = float(np.clip(1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2), -1.0, 1.0))
    tilt_deg = float(np.degrees(np.arccos(z_axis_cos)))
    drift_m = float(np.linalg.norm(after - before))
    xy_offset_m = float(np.linalg.norm(after[:2] - plate[:2]))
    released = not bool(grasped)
    enough_settle = int(settle_steps) >= 30
    ok = bool(
        released
        and enough_settle
        and drift_m <= 0.002
        and tilt_deg <= 10.0
        and xy_offset_m <= 0.04
        and after[2] > 0.0
    )
    return {
        "ok": ok,
        "extra_settle_steps": int(settle_steps),
        "xyz_after": after.tolist(),
        "drift_m": drift_m,
        "tilt_deg": tilt_deg,
        "xy_offset_after_m": xy_offset_m,
        "released": released,
        "criteria": {
            "settle_steps_ge": 30,
            "drift_le_m": 0.002,
            "tilt_le_deg": 10.0,
            "xy_offset_le_m": 0.04,
            "not_grasped": True,
        },
    }


def build_snapshot(positions: dict[str, np.ndarray],
                   grasped_id: Optional[str] = None,
                   conveyor_inner_half: float | None = None) -> list[dict]:
    """从 {对象ID: 位置} 生成结构化场景图（纯函数）。

    conveyor_inner_half：流水线盒内半宽；None 时用 v1 默认 0.12（不误用 v2 0.16）。
    """
    bin_positions = {bid: positions[bid] for bid in CONTAINER_IDS if bid in positions}
    snapshot = []
    for obj_id, meta in OBJECT_META.items():
        if obj_id not in positions:
            continue
        pos = positions[obj_id]
        from lingxi.scene.catalog import physical_attributes
        entry = {
            "id": obj_id,
            "category": meta["category"],
            # 物理属性 = 静态目录 + 对话教的覆盖层（fragile/breakable/weight/…）
            "attributes": {"color": meta.get("color"), "shape": meta["shape"],
                           **physical_attributes(obj_id)},
            "affordances": list(meta["affordances"]),
            "state": {
                "visible": True,
                "grasped": obj_id == grasped_id,
                "position": [round(float(v), 4) for v in pos],
            },
        }
        if "position_hint" in meta:
            entry["attributes"]["position_hint"] = meta["position_hint"]
        if obj_id in PICKABLE_IDS:
            entry["state"]["inside"] = (
                None if obj_id == grasped_id
                else containment_of(pos, bin_positions,
                                    conveyor_inner_half=conveyor_inner_half)
            )
        snapshot.append(entry)
    return snapshot


class WorldModel:
    """从环境读取真值并生成场景图。"""

    def __init__(self, env):
        self.env = env.unwrapped

    def positions(self) -> dict[str, np.ndarray]:
        return {oid: actor.pose.sp.p for oid, actor in self.env.objects.items()}

    def grasped_id(self) -> Optional[str]:
        for oid in PICKABLE_IDS:
            if oid not in self.env.objects:  # 目录是全场景合并的，按当前环境过滤
                continue
            if bool(self.env.agent.is_grasping(self.env.objects[oid]).item()):
                return oid
        return None

    def snapshot(self) -> list[dict]:
        env_half = getattr(self.env, "bin_inner_half", None)
        return build_snapshot(
            self.positions(), self.grasped_id(),
            conveyor_inner_half=env_half)

    def containment(self, obj_id: str) -> Optional[str]:
        pos = self.positions()
        bins = {bid: pos[bid] for bid in CONTAINER_IDS if bid in pos}
        env_half = getattr(self.env, "bin_inner_half", None)
        return containment_of(pos[obj_id], bins, conveyor_inner_half=env_half)

    def is_grasped(self, obj_id: str) -> bool:
        return bool(self.env.agent.is_grasping(self.env.objects[obj_id]).item())

    def is_object_on(self, obj_id: str, target_id: str) -> bool:
        pos = self.positions()
        return is_on_top(pos[obj_id], pos[target_id],
                         half_height(obj_id), half_height(target_id))

    def is_object_next_to(self, obj_id: str, ref_id: str) -> bool:
        pos = self.positions()
        return is_next_to(pos[obj_id], pos[ref_id])
