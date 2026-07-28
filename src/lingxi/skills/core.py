"""核心技能：pick / place_in / verify。

每个技能：前置检查 → 分阶段执行（阶段名进入 SkillResult.phase）→ 真值后验。
运动细节全部委托给 RobotSession（可步进）与官方抓取位姿计算，不自造 IK。
"""

from __future__ import annotations

import functools
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import sapien

from mani_skill.examples.motionplanning.base_motionplanner.utils import (
    compute_grasp_info_by_obb,
    get_actor_obb,
)

from lingxi.perception.enrollment import _hand_to_tcp, _ik_to_lookat, capture_hand_rgb
from lingxi.perception.package_photo import default_roi_rect, save_package_photo
from lingxi.scene.catalog import cn_name as _cn
from lingxi.scene.catalog import is_ng
from lingxi.scene.package_trace import build_trace_row
from lingxi.scene.world_model import CONTAINER_IDS, PICKABLE_IDS
from lingxi.skills.base import SkillCancelled, SkillErrorCode, SkillResult

LIFT_Z = 0.25       # 抓取后提升的绝对高度
CARRY_Z = 0.20      # 携带物体移动的高度
RELEASE_Z = 0.10    # 释放高度（壁沿 0.05 + 余量）
GENTLE_RELEASE_Z = 0.075   # 轻放释放高度（易破/重物：贴近壁沿，落差减半）
GENTLE_SLOW = 3            # 轻柔轨迹：每轨迹点保持仿真步数（慢接近/慢移动）
GENTLE_SETTLE = 30         # 轻放后稳定步数
GENTLE_GRIPPER_STEPS = 24  # 轻柔合拢：加长夹爪到位保持，减轻瞬时冲击
FINGER_LENGTH = 0.025
INSPECT_EYE_Z_OFFSET = 0.16
INSPECT_TARGET_Z_OFFSET = 0.02
INSPECT_MIN_EYE_Z = 0.14


def _guard(fn):
    """统一处理取消：SkillCancelled → SkillResult(cancelled)。"""

    @functools.wraps(fn)
    def wrapper(session, *args, **kwargs) -> SkillResult:
        start = session.total_steps
        try:
            result = fn(session, *args, **kwargs)
        except SkillCancelled:
            result = SkillResult(
                skill=fn.__name__, success=False, phase="cancelled",
                error_code=SkillErrorCode.CANCELLED, message="用户取消了当前动作")
        result.steps = session.total_steps - start
        return result

    return wrapper


def _fail(skill: str, phase: str, code: SkillErrorCode, msg: str) -> SkillResult:
    return SkillResult(skill=skill, success=False, phase=phase, error_code=code, message=msg)


def _compute_grasp_pose(session, actor) -> sapien.Pose:
    env = session.base_env
    obb = get_actor_obb(actor)
    approaching = np.array([0, 0, -1])
    # 场景可指定合拢方向（如传送带要求横跨皮带，避开排队邻件）
    override = getattr(env, "GRASP_CLOSING_DIR", None)
    if override is not None:
        target_closing = np.array(override, dtype=float)
    else:
        target_closing = (
            env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy())
    grasp_info = compute_grasp_info_by_obb(
        obb, approaching=approaching, target_closing=target_closing, depth=FINGER_LENGTH)
    return env.agent.build_grasp_pose(
        approaching, grasp_info["closing"], actor.pose.sp.p)


def _compute_detection_grasp_pose(session, target_position) -> sapien.Pose:
    """Build a top grasp without consulting the actor pose/OBB."""
    env = session.base_env
    approaching = np.array([0, 0, -1])
    override = getattr(env, "GRASP_CLOSING_DIR", None)
    if override is not None:
        closing = np.asarray(override, dtype=float)
    else:
        closing = env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    return env.agent.build_grasp_pose(
        approaching, closing, np.asarray(target_position, dtype=np.float64))


@_guard
def pick(session, object_id: str, max_retries: int = 1,
         target_position=None, perception_source: str | None = None,
         gentle: bool = False) -> SkillResult:
    # ---- PRE_CHECK ----
    if object_id not in session.base_env.objects:
        return _fail("pick", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"场景中不存在对象 {_cn(object_id)}")
    if object_id not in PICKABLE_IDS:
        return _fail("pick", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"{_cn(object_id)} 不可抓取")
    holding = session.world.grasped_id()
    if holding == object_id:
        # 幂等：目标物体已在夹爪中（如 patch 打断重跑），视为成功
        return SkillResult(skill="pick", success=True, phase="done",
                           message=f"{_cn(object_id)} 已在夹爪中")
    if holding is not None:
        return _fail("pick", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"夹爪已持有 {holding}，需先放下")
    # 可达性预检：目标超出工作空间（如传送带回收零件瞬移到场外料仓）时快速失败，
    # 绝不让运动规划对不可达位姿反复重试卡死执行线程（2026-07-17 实测踩过）
    target_p = (np.asarray(target_position, dtype=np.float64)
                if target_position is not None
                else session.base_env.objects[object_id].pose.sp.p)
    base_p = session.base_env.agent.robot.pose.sp.p
    if float(np.linalg.norm(np.asarray(target_p[:2]) - np.asarray(base_p[:2]))) > 0.82:
        return _fail("pick", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"{_cn(object_id)} 超出机械臂可达范围")

    result = None
    for attempt in range(max_retries + 1):
        result = _pick_once(session, object_id, attempt,
                            target_position=target_position, gentle=gentle)
        if result.success or result.error_code != SkillErrorCode.GRASP_MISSED:
            return result
    return result


def _pick_once(session, object_id: str, attempt: int, target_position=None,
               gentle: bool = False) -> SkillResult:
    actor = session.base_env.objects[object_id]
    # 模型直驱时，平移与顶抓朝向均由检测位置和场景已知抓取参数生成；
    # actor 只在传统（桌面/显式 GT）路径使用。
    grasp_pose = (_compute_detection_grasp_pose(session, target_position)
                  if target_position is not None
                  else _compute_grasp_pose(session, actor))
    slow = GENTLE_SLOW if gentle else 1
    lift_z = LIFT_Z

    # ---- APPROACH：物体上方 5cm（安全停止点）；轻柔=慢接近 ----
    session.open_gripper()
    reach_pose = grasp_pose * sapien.Pose([0, 0, -0.05])
    if not session.move_to_pose(reach_pose, slow=slow):
        return _fail("pick", "approach", SkillErrorCode.PLAN_FAILED,
                     f"无法规划到 {_cn(object_id)} 上方的接近位姿")

    # ---- DESCEND + GRASP（夹爪仅位置开合，无力控/无力矩伪称）----
    if not session.move_to_pose(grasp_pose, slow=slow):
        return _fail("pick", "descend", SkillErrorCode.PLAN_FAILED, "下降段规划失败")
    session.close_gripper(t=GENTLE_GRIPPER_STEPS if gentle else 8)

    grasp_ok = session.world.is_grasped(object_id)
    if grasp_ok and session.consume_fault("grasp_miss"):
        grasp_ok = False  # 故障注入：失败恢复演示强制一次"没抓稳"
    if not grasp_ok:
        # 夹空：抬回接近位姿，把重试的决定留给调用方
        session.open_gripper()
        session.move_to_pose(reach_pose, slow=slow)
        return _fail("pick", "grasp", SkillErrorCode.GRASP_MISSED,
                     f"第 {attempt + 1} 次抓取 {_cn(object_id)} 未成功")

    # ---- LIFT（安全停止点）；轻柔=慢抬升 ----
    lift_pose = sapien.Pose([*grasp_pose.p[:2], lift_z], grasp_pose.q)
    if not session.move_to_pose(lift_pose, slow=slow):
        return _fail("pick", "lift", SkillErrorCode.PLAN_FAILED, "提升段规划失败")
    if not session.world.is_grasped(object_id):
        return _fail("pick", "lift", SkillErrorCode.OBJECT_DROPPED,
                     f"{_cn(object_id)} 在提升过程中掉落")

    return SkillResult(skill="pick", success=True, phase="done",
                       message=f"已抓取 {_cn(object_id)}")


def _free_spot_in_bin(session, object_id: str, target_id: str, bin_pos) -> tuple:
    """在容器内腔找一个未被占用的释放点；全占则退回中心。"""
    from lingxi.scene.world_model import bin_geom, bin_inner_extents, is_point_in_bin
    from lingxi.simulation.conveyor_layout import bin_release_grid

    env_half = getattr(session.base_env, "bin_inner_half", None)
    inner, top_z = bin_geom(target_id, inner_half=env_half)
    extents = bin_inner_extents(target_id, inner_half=env_half)
    spots = bin_release_grid(inner)
    occupied = []
    for oid, p in session.world.positions().items():
        if oid == object_id or oid == target_id:
            continue
        if is_point_in_bin(p, bin_pos, top_z=top_z, extents=extents):
            occupied.append(p)

    # 优先挑“离基座近 + screw 可达”的释放点：远角点会逼出超长 screw 轨迹。
    tcp_q = session.base_env.agent.tcp.pose.sp.q
    base_xy = np.asarray(session.base_env.agent.robot.pose.sp.p[:2], dtype=float)

    def _spot_reachable(x: float, y: float) -> bool:
        return (
            session.pose_reachable(sapien.Pose([x, y, CARRY_Z], tcp_q), allow_rrt=False)
            and session.pose_reachable(
                sapien.Pose([x, y, RELEASE_Z], tcp_q), allow_rrt=False
            )
        )

    xn, xp, yn, yp = extents
    candidates: list[tuple[float, float, float]] = []
    for dx, dy in spots:
        if not (-xn <= dx <= xp and -yn <= dy <= yp):
            continue
        x, y = float(bin_pos[0] + dx), float(bin_pos[1] + dy)
        if all(np.hypot(x - p[0], y - p[1]) > 0.045 for p in occupied):
            dist = float(np.hypot(x - base_xy[0], y - base_xy[1]))
            candidates.append((dist, x, y))
    candidates.sort(key=lambda t: t[0])
    for _, x, y in candidates:
        if _spot_reachable(x, y):
            return x, y
    # 所有候选都不可用时退回中心，由上层 place_in 如实记录失败。
    return float(bin_pos[0]), float(bin_pos[1])


@_guard
def place_in(session, object_id: str, target_id: str,
             gentle: bool = False) -> SkillResult:
    # ---- PRE_CHECK ----
    if target_id not in CONTAINER_IDS:
        return _fail("place_in", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"{_cn(target_id)} 不是容器")
    if not session.world.is_grasped(object_id):
        return _fail("place_in", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"夹爪当前未持有 {_cn(object_id)}")

    bin_pos = session.base_env.objects[target_id].pose.sp.p
    tcp_q = session.base_env.agent.tcp.pose.sp.q

    # 盒内选空位：避开已在盒中的物体（否则释放在中心会砸在它们上面，
    # 掉落姿态不可控且验证易误判——用户实测踩过）
    rx, ry = _free_spot_in_bin(session, object_id, target_id, bin_pos)

    # ---- MOVE_OVER：容器上方（安全停止点）----
    slow = GENTLE_SLOW if gentle else 1
    over_pose = sapien.Pose([rx, ry, CARRY_Z], tcp_q)
    if not session.move_to_pose(over_pose, slow=slow):
        return _fail("place_in", "move_over", SkillErrorCode.PLAN_FAILED,
                     f"无法规划到 {_cn(target_id)} 上方")
    if not session.world.is_grasped(object_id):
        return _fail("place_in", "move_over", SkillErrorCode.OBJECT_DROPPED,
                     f"{_cn(object_id)} 在移动过程中掉落")

    # ---- DESCEND + RELEASE ----（轻放：慢速下放 + 更低释放高度；夹爪仅开合）
    release_z = GENTLE_RELEASE_Z if gentle else RELEASE_Z
    release_pose = sapien.Pose([rx, ry, release_z], tcp_q)
    if not session.move_to_pose(release_pose, slow=slow):
        return _fail("place_in", "descend", SkillErrorCode.PLAN_FAILED, "下降段规划失败")
    session.open_gripper()

    # ---- RETREAT + SETTLE ----
    session.move_to_pose(over_pose, slow=slow)
    session.settle(GENTLE_SETTLE if gentle else 15)

    # ---- POST_CHECK：真值几何判定 ----
    if session.world.containment(object_id) != target_id:
        return _fail("place_in", "post_check", SkillErrorCode.VERIFY_FAILED,
                     f"{_cn(object_id)} 未落入 {_cn(target_id)}")
    return SkillResult(skill="place_in", success=True, phase="done",
                       message=f"已将 {_cn(object_id)} 放入 {_cn(target_id)}")


@_guard
def place_on(session, object_id: str, target_id: str,
             gentle: bool = False) -> SkillResult:
    """把夹持中的物体叠放到另一个可叠放物体上。"""
    from lingxi.scene.world_model import half_height
    from lingxi.scene.catalog import OBJECT_META

    if target_id not in session.base_env.objects or \
            "stackable" not in OBJECT_META.get(target_id, {}).get("affordances", []):
        return _fail("place_on", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"{_cn(target_id)} 不支持叠放")
    if target_id == object_id:
        return _fail("place_on", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     "不能把物体放到它自己上面")
    if not session.world.is_grasped(object_id):
        return _fail("place_on", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"夹爪当前未持有 {_cn(object_id)}")

    tgt_p = session.base_env.objects[target_id].pose.sp.p
    tcp_q = session.base_env.agent.tcp.pose.sp.q
    slow = GENTLE_SLOW if gentle else 1

    over_pose = sapien.Pose([tgt_p[0], tgt_p[1], CARRY_Z], tcp_q)
    if not session.move_to_pose(over_pose, slow=slow):
        return _fail("place_on", "move_over", SkillErrorCode.PLAN_FAILED,
                     f"无法规划到 {_cn(target_id)} 上方")
    if not session.world.is_grasped(object_id):
        return _fail("place_on", "move_over", SkillErrorCode.OBJECT_DROPPED,
                     f"{_cn(object_id)} 在移动过程中掉落")

    release_z = tgt_p[2] + half_height(target_id) + half_height(object_id) + 0.012
    release_pose = sapien.Pose([tgt_p[0], tgt_p[1], release_z], tcp_q)
    if not session.move_to_pose(release_pose, slow=slow):
        return _fail("place_on", "descend", SkillErrorCode.PLAN_FAILED, "下降段规划失败")
    session.open_gripper()
    session.move_to_pose(over_pose, slow=slow)
    session.settle(GENTLE_SETTLE if gentle else 15)

    if not session.world.is_object_on(object_id, target_id):
        return _fail("place_on", "post_check", SkillErrorCode.VERIFY_FAILED,
                     f"{_cn(object_id)} 未稳定叠放在 {_cn(target_id)} 上")
    return SkillResult(skill="place_on", success=True, phase="done",
                       message=f"已将 {_cn(object_id)} 叠放到 {_cn(target_id)} 上")


# place_next_to 的候选偏移（先左右后前后，7cm 间距）与安全边界
_NEXT_TO_OFFSETS = ((0.0, 0.07), (0.0, -0.07), (0.07, 0.0), (-0.07, 0.0))
_WORKSPACE = dict(x=(-0.12, 0.12), y=(-0.20, 0.20))  # 避开 ±0.28 的两个容器


@_guard
def place_next_to(session, object_id: str, target_id: str,
                  gentle: bool = False) -> SkillResult:
    """把夹持中的物体放到参照物体旁边的空位上。"""
    from lingxi.scene.world_model import CONTAINER_IDS, half_height

    if target_id not in session.base_env.objects:
        return _fail("place_next_to", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"场景中不存在 {_cn(target_id)}")
    if target_id == object_id:
        return _fail("place_next_to", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     "参照物不能是它自己")
    if not session.world.is_grasped(object_id):
        return _fail("place_next_to", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"夹爪当前未持有 {_cn(object_id)}")

    positions = session.world.positions()
    ref_p = positions[target_id]
    occupied = [p for oid, p in positions.items()
                if oid not in (object_id,) and oid not in CONTAINER_IDS]

    spot = None
    for dx, dy in _NEXT_TO_OFFSETS:
        x, y = ref_p[0] + dx, ref_p[1] + dy
        if not (_WORKSPACE["x"][0] <= x <= _WORKSPACE["x"][1]
                and _WORKSPACE["y"][0] <= y <= _WORKSPACE["y"][1]):
            continue
        if all(np.hypot(x - p[0], y - p[1]) > 0.05 for p in occupied):
            spot = (x, y)
            break
    if spot is None:
        return _fail("place_next_to", "find_spot", SkillErrorCode.PLAN_FAILED,
                     f"{_cn(target_id)} 旁边没有合适的空位")

    tcp_q = session.base_env.agent.tcp.pose.sp.q
    slow = GENTLE_SLOW if gentle else 1
    over_pose = sapien.Pose([spot[0], spot[1], CARRY_Z], tcp_q)
    if not session.move_to_pose(over_pose, slow=slow):
        return _fail("place_next_to", "move_over", SkillErrorCode.PLAN_FAILED, "移动段规划失败")
    if not session.world.is_grasped(object_id):
        return _fail("place_next_to", "move_over", SkillErrorCode.OBJECT_DROPPED,
                     f"{_cn(object_id)} 在移动过程中掉落")

    release_pose = sapien.Pose([spot[0], spot[1], half_height(object_id) + 0.015], tcp_q)
    if not session.move_to_pose(release_pose, slow=slow):
        return _fail("place_next_to", "descend", SkillErrorCode.PLAN_FAILED, "下降段规划失败")
    session.open_gripper()
    session.move_to_pose(over_pose, slow=slow)
    session.settle(GENTLE_SETTLE if gentle else 15)

    if not session.world.is_object_next_to(object_id, target_id):
        return _fail("place_next_to", "post_check", SkillErrorCode.VERIFY_FAILED,
                     f"{_cn(object_id)} 未放置在 {_cn(target_id)} 旁边")
    return SkillResult(skill="place_next_to", success=True, phase="done",
                       message=f"已将 {_cn(object_id)} 放到 {_cn(target_id)} 旁边")


@_guard
def verify(session, condition: str, object_id: Optional[str] = None,
           target_id: Optional[str] = None) -> SkillResult:
    """纯真值判定，不移动机械臂。"""
    ok, msg = False, ""
    if condition == "object_inside_target":
        actual = session.world.containment(object_id)
        ok = actual == target_id
        msg = f"{_cn(object_id)} 当前在 {_cn(actual) if actual else '容器外'}"
    elif condition == "object_on_target":
        ok = session.world.is_object_on(object_id, target_id)
        msg = f"{_cn(object_id)} {'已叠放在' if ok else '不在'} {_cn(target_id)} 上"
    elif condition == "object_on_table":
        ok = (session.world.containment(object_id) is None
              and not session.world.is_grasped(object_id))
        msg = f"{_cn(object_id)} {'已放回桌面' if ok else '不在桌面上'}"
    elif condition == "object_next_to_target":
        ok = session.world.is_object_next_to(object_id, target_id)
        msg = f"{_cn(object_id)} {'在' if ok else '不在'} {_cn(target_id)} 旁边"
    elif condition == "is_grasped":
        ok = session.world.is_grasped(object_id)
        msg = f"{_cn(object_id)} {'已被夹持' if ok else '未被夹持'}"
    elif condition == "gripper_empty":
        holding = session.world.grasped_id()
        ok = holding is None
        msg = "夹爪为空" if ok else f"夹爪持有 {holding}"
    else:
        return _fail("verify", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"未知验证条件 {condition}")
    return SkillResult(
        skill="verify", success=ok, phase="done",
        error_code=None if ok else SkillErrorCode.VERIFY_FAILED, message=msg)


# 桌面候选放回点（工作区中前部）；避开在场对象后取第一个空位
_TABLE_SPOTS = ((0.0, 0.0), (0.05, -0.09), (0.05, 0.09), (-0.02, -0.17),
                (-0.02, 0.17), (0.10, 0.0))


def _free_spot_on_table(session, object_id: str) -> tuple:
    occupied = [p for oid, p in session.world.positions().items() if oid != object_id]
    for dx, dy in _TABLE_SPOTS:
        if all(np.hypot(dx - p[0], dy - p[1]) > 0.07 for p in occupied):
            return dx, dy
    return 0.10, 0.0


@_guard
def place_on_table(session, object_id: str, gentle: bool = False) -> SkillResult:
    """把夹持中的物体放回桌面空位（"从盒子里拿出来放到桌上"）。"""
    if not session.world.is_grasped(object_id):
        return _fail("place_on_table", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"夹爪当前未持有 {_cn(object_id)}")
    tx, ty = _free_spot_on_table(session, object_id)
    tcp_q = session.base_env.agent.tcp.pose.sp.q
    slow = GENTLE_SLOW if gentle else 1

    over_pose = sapien.Pose([tx, ty, CARRY_Z], tcp_q)
    if not session.move_to_pose(over_pose, slow=slow):
        return _fail("place_on_table", "move_over", SkillErrorCode.PLAN_FAILED,
                     "无法规划到桌面空位上方")
    if not session.world.is_grasped(object_id):
        return _fail("place_on_table", "move_over", SkillErrorCode.OBJECT_DROPPED,
                     f"{_cn(object_id)} 在移动过程中掉落")

    release_pose = sapien.Pose([tx, ty, 0.06 if gentle else 0.08], tcp_q)
    if not session.move_to_pose(release_pose, slow=slow):
        return _fail("place_on_table", "descend", SkillErrorCode.PLAN_FAILED,
                     "下降段规划失败")
    session.open_gripper()
    session.move_to_pose(over_pose, slow=slow)
    session.settle(GENTLE_SETTLE if gentle else 15)

    if session.world.containment(object_id) is not None \
            or session.world.is_grasped(object_id):
        return _fail("place_on_table", "post_check", SkillErrorCode.VERIFY_FAILED,
                     f"{_cn(object_id)} 未稳定放回桌面")
    return SkillResult(skill="place_on_table", success=True, phase="done",
                       message=f"已将 {_cn(object_id)} 放回桌面")


def _default_inspect_photo_dir(session) -> Path:
    run_dir = getattr(session, "_inspect_photo_dir", None)
    if run_dir is not None:
        return Path(run_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(__file__).resolve().parents[3]
    path = root / "artifacts" / "images" / "package" / f"inspect_{stamp}" / "wrist_photos"
    path.mkdir(parents=True, exist_ok=True)
    setattr(session, "_inspect_photo_dir", str(path))
    return path


@_guard
def inspect(
    session,
    object_id: str,
    *,
    photo_dir: str | Path | None = None,
    routed_bin: str = "inspect_only",
    trace_append=None,
) -> SkillResult:
    """腕拍留档：仅拍照+叠标+追溯记录，不做搬运/路由。"""
    if object_id not in session.base_env.objects:
        return _fail("inspect", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"场景中不存在对象 {_cn(object_id)}")
    if object_id not in PICKABLE_IDS:
        return _fail("inspect", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"{_cn(object_id)} 不支持质检拍照")
    base = session.env.unwrapped
    if "hand_camera" not in base.scene.sensors:
        return _fail("inspect", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     "场景未挂载 hand_camera，无法执行质检拍照")

    pos = np.asarray(session.world.positions()[object_id], dtype=float)
    t_hand_tcp = _hand_to_tcp(base)
    eye = np.array(
        [pos[0], pos[1], max(float(pos[2]) + INSPECT_EYE_Z_OFFSET, INSPECT_MIN_EYE_Z)],
        dtype=np.float64,
    )
    tgt = np.array([pos[0], pos[1], float(pos[2]) + INSPECT_TARGET_Z_OFFSET], dtype=np.float64)
    if not _ik_to_lookat(session, eye, tgt, t_hand_tcp):
        return _fail("inspect", "move_hand_camera", SkillErrorCode.PLAN_FAILED,
                     f"无法规划到 {_cn(object_id)} 的腕拍位姿")

    session.settle(4)
    session.capture_frame()
    image_rgb = capture_hand_rgb(session.env, "hand_camera")
    if image_rgb is None:
        return _fail("inspect", "capture", SkillErrorCode.VERIFY_FAILED,
                     "capture_hand_rgb 返回 None")

    out_dir = _default_inspect_photo_dir(session) if photo_dir is None else Path(photo_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ng_flag = bool(is_ng(object_id))
    roi_xyxy = default_roi_rect(image_rgb.shape)
    saved = save_package_photo(
        image_rgb,
        out_dir,
        object_id,
        is_ng=ng_flag,
        roi_xyxy=roi_xyxy,
    )
    trace_row = build_trace_row(
        object_id=object_id,
        is_ng=ng_flag,
        routed_bin=routed_bin,
        photo_path=str(saved),
    )
    if callable(trace_append):
        trace_append(dict(trace_row))
    result = SkillResult(
        skill="inspect",
        success=True,
        phase="done",
        message=f"已完成 {_cn(object_id)} 的腕拍质检留档",
    )
    result.trace_row = dict(trace_row)
    result.photo_path = str(saved)
    return result


# 技能注册表：阶段 C 由此生成 LLM 的工具 Schema
SKILL_REGISTRY = {
    "pick": {
        "fn": pick,
        "description": "抓取一个可抓取物体",
        "params": {"object_id": "要抓取的对象 ID"},
    },
    "place_on_table": {
        "fn": place_on_table,
        "description": "把当前夹持的物体放回桌面空位",
        "params": {"object_id": "当前夹持的对象 ID"},
    },
    "place_in": {
        "fn": place_in,
        "description": "把当前夹持的物体放入容器",
        "params": {"object_id": "当前夹持的对象 ID", "target_id": "目标容器 ID"},
    },
    "place_on": {
        "fn": place_on,
        "description": "把当前夹持的物体叠放到另一个可叠放物体上",
        "params": {"object_id": "当前夹持的对象 ID", "target_id": "被叠放的对象 ID"},
    },
    "place_next_to": {
        "fn": place_next_to,
        "description": "把当前夹持的物体放到参照物体旁边的空位",
        "params": {"object_id": "当前夹持的对象 ID", "target_id": "参照对象 ID"},
    },
    "inspect": {
        "fn": inspect,
        "description": "对目标物体执行腕拍留档（拍照+追溯）",
        "params": {"object_id": "要质检留档的对象 ID"},
    },
    "verify": {
        "fn": verify,
        "description": "验证场景条件（不移动机械臂）",
        "params": {"condition": "object_inside_target | is_grasped | gripper_empty",
                   "object_id": "可选，被验证对象", "target_id": "可选，目标容器"},
    },
}
