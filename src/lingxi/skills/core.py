"""核心技能：pick / place_in / verify。

每个技能：前置检查 → 分阶段执行（阶段名进入 SkillResult.phase）→ 真值后验。
运动细节全部委托给 RobotSession（可步进）与官方抓取位姿计算，不自造 IK。
"""

from __future__ import annotations

import functools
from typing import Optional

import numpy as np
import sapien

from mani_skill.examples.motionplanning.base_motionplanner.utils import (
    compute_grasp_info_by_obb,
    get_actor_obb,
)

from lingxi.scene.world_model import CONTAINER_IDS, PICKABLE_IDS
from lingxi.skills.base import SkillCancelled, SkillErrorCode, SkillResult

LIFT_Z = 0.25       # 抓取后提升的绝对高度
CARRY_Z = 0.20      # 携带物体移动的高度
RELEASE_Z = 0.10    # 释放高度（壁沿 0.05 + 余量）
FINGER_LENGTH = 0.025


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
    target_closing = (
        env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy())
    grasp_info = compute_grasp_info_by_obb(
        obb, approaching=approaching, target_closing=target_closing, depth=FINGER_LENGTH)
    return env.agent.build_grasp_pose(
        approaching, grasp_info["closing"], actor.pose.sp.p)


@_guard
def pick(session, object_id: str, max_retries: int = 1) -> SkillResult:
    # ---- PRE_CHECK ----
    if object_id not in session.base_env.objects:
        return _fail("pick", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"场景中不存在对象 {object_id}")
    if object_id not in PICKABLE_IDS:
        return _fail("pick", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"{object_id} 不可抓取")
    holding = session.world.grasped_id()
    if holding == object_id:
        # 幂等：目标物体已在夹爪中（如 patch 打断重跑），视为成功
        return SkillResult(skill="pick", success=True, phase="done",
                           message=f"{object_id} 已在夹爪中")
    if holding is not None:
        return _fail("pick", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"夹爪已持有 {holding}，需先放下")

    result = None
    for attempt in range(max_retries + 1):
        result = _pick_once(session, object_id, attempt)
        if result.success or result.error_code != SkillErrorCode.GRASP_MISSED:
            return result
    return result


def _pick_once(session, object_id: str, attempt: int) -> SkillResult:
    actor = session.base_env.objects[object_id]
    grasp_pose = _compute_grasp_pose(session, actor)

    # ---- APPROACH：物体上方 5cm（安全停止点）----
    session.open_gripper()
    reach_pose = grasp_pose * sapien.Pose([0, 0, -0.05])
    if not session.move_to_pose(reach_pose):
        return _fail("pick", "approach", SkillErrorCode.PLAN_FAILED,
                     f"无法规划到 {object_id} 上方的接近位姿")

    # ---- DESCEND + GRASP（不可中断段之前的最后控制点在此）----
    if not session.move_to_pose(grasp_pose):
        return _fail("pick", "descend", SkillErrorCode.PLAN_FAILED, "下降段规划失败")
    session.close_gripper()

    grasp_ok = session.world.is_grasped(object_id)
    if grasp_ok and session.consume_fault("grasp_miss"):
        grasp_ok = False  # 故障注入：失败恢复演示强制一次"没抓稳"
    if not grasp_ok:
        # 夹空：抬回接近位姿，把重试的决定留给调用方
        session.open_gripper()
        session.move_to_pose(reach_pose)
        return _fail("pick", "grasp", SkillErrorCode.GRASP_MISSED,
                     f"第 {attempt + 1} 次抓取 {object_id} 未成功")

    # ---- LIFT（安全停止点）----
    lift_pose = sapien.Pose([*grasp_pose.p[:2], LIFT_Z], grasp_pose.q)
    if not session.move_to_pose(lift_pose):
        return _fail("pick", "lift", SkillErrorCode.PLAN_FAILED, "提升段规划失败")
    if not session.world.is_grasped(object_id):
        return _fail("pick", "lift", SkillErrorCode.OBJECT_DROPPED,
                     f"{object_id} 在提升过程中掉落")

    return SkillResult(skill="pick", success=True, phase="done",
                       message=f"已抓取 {object_id}")


@_guard
def place_in(session, object_id: str, target_id: str) -> SkillResult:
    # ---- PRE_CHECK ----
    if target_id not in CONTAINER_IDS:
        return _fail("place_in", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"{target_id} 不是容器")
    if not session.world.is_grasped(object_id):
        return _fail("place_in", "pre_check", SkillErrorCode.PRECONDITION_FAILED,
                     f"夹爪当前未持有 {object_id}")

    bin_pos = session.base_env.objects[target_id].pose.sp.p
    tcp_q = session.base_env.agent.tcp.pose.sp.q

    # ---- MOVE_OVER：容器上方（安全停止点）----
    over_pose = sapien.Pose([bin_pos[0], bin_pos[1], CARRY_Z], tcp_q)
    if not session.move_to_pose(over_pose):
        return _fail("place_in", "move_over", SkillErrorCode.PLAN_FAILED,
                     f"无法规划到 {target_id} 上方")
    if not session.world.is_grasped(object_id):
        return _fail("place_in", "move_over", SkillErrorCode.OBJECT_DROPPED,
                     f"{object_id} 在移动过程中掉落")

    # ---- DESCEND + RELEASE ----
    release_pose = sapien.Pose([bin_pos[0], bin_pos[1], RELEASE_Z], tcp_q)
    if not session.move_to_pose(release_pose):
        return _fail("place_in", "descend", SkillErrorCode.PLAN_FAILED, "下降段规划失败")
    session.open_gripper()

    # ---- RETREAT + SETTLE ----
    session.move_to_pose(over_pose)
    session.settle(15)

    # ---- POST_CHECK：真值几何判定 ----
    if session.world.containment(object_id) != target_id:
        return _fail("place_in", "post_check", SkillErrorCode.VERIFY_FAILED,
                     f"{object_id} 未落入 {target_id}")
    return SkillResult(skill="place_in", success=True, phase="done",
                       message=f"已将 {object_id} 放入 {target_id}")


@_guard
def verify(session, condition: str, object_id: Optional[str] = None,
           target_id: Optional[str] = None) -> SkillResult:
    """纯真值判定，不移动机械臂。"""
    ok, msg = False, ""
    if condition == "object_inside_target":
        actual = session.world.containment(object_id)
        ok = actual == target_id
        msg = f"{object_id} 当前在 {actual or '容器外'}"
    elif condition == "is_grasped":
        ok = session.world.is_grasped(object_id)
        msg = f"{object_id} {'已被夹持' if ok else '未被夹持'}"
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


# 技能注册表：阶段 C 由此生成 LLM 的工具 Schema
SKILL_REGISTRY = {
    "pick": {
        "fn": pick,
        "description": "抓取一个可抓取物体",
        "params": {"object_id": "要抓取的对象 ID"},
    },
    "place_in": {
        "fn": place_in,
        "description": "把当前夹持的物体放入容器",
        "params": {"object_id": "当前夹持的对象 ID", "target_id": "目标容器 ID"},
    },
    "verify": {
        "fn": verify,
        "description": "验证场景条件（不移动机械臂）",
        "params": {"condition": "object_inside_target | is_grasped | gripper_empty",
                   "object_id": "可选，被验证对象", "target_id": "可选，目标容器"},
    },
}
