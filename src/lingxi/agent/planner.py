"""计划生成与合法性校验（确定性模板，不依赖 LLM）。

当前动作空间（pick / place_in）下，TaskGoal → 步骤序列是可枚举的模板展开；
LLM 规划器推迟到多步复合任务（P1）。校验独立于生成，LLM 生成的计划未来也走同一校验。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from lingxi.dialogue.manager import TaskGoal
from lingxi.dialogue.resolver import describe
from lingxi.skills.core import SKILL_REGISTRY


@dataclass
class PlanStep:
    skill: str
    args: dict


@dataclass
class Plan:
    goal: TaskGoal
    steps: list[PlanStep]
    explanation: str                     # 执行前向用户说明的话
    pickup_xy: Optional[tuple] = None    # 取消时安全放回的位置（拾取原位）


class PlanError(Exception):
    """计划不合法（含原因说明，可直接播报给用户）。"""


class PlanAlreadySatisfied(PlanError):
    """目标已经达成，无需执行（重规划路径应视为成功而非失败）。"""


def _find(snapshot: list[dict], oid: str) -> Optional[dict]:
    return next((e for e in snapshot if e["id"] == oid), None)


def make_plan(goal: TaskGoal, snapshot: list[dict]) -> Plan:
    """TaskGoal → 合法计划。不合法时抛 PlanError。"""
    obj = _find(snapshot, goal.object_id)
    if obj is None or "pickable" not in obj["affordances"]:
        raise PlanError(f"场景中没有可抓取的 {describe(goal.object_id)}")
    if obj["state"].get("grasped") and goal.action.value == "pick":
        # 只拦重复抓取；place 类计划对已持有对象是常规流（"拿起X"→"放进Y"，
        # 计划内的 pick 步骤幂等直通）——2026-07-17 用户实测曾被误拦
        raise PlanError(f"{describe(goal.object_id)} 已经在夹爪中")

    steps: list[PlanStep] = []
    pickup_xy = tuple(obj["state"]["position"][:2])
    attrs = obj["attributes"]
    gentle = bool(attrs.get("fragile"))   # 易碎 → 轻放模式（技能层降速/低位释放）

    if goal.action.value == "pick":
        steps.append(PlanStep("pick", {"object_id": goal.object_id}))
        explanation = f"我将抓取{describe(goal.object_id)}"
    elif goal.action.value == "place_on_table":
        if obj["state"].get("inside") is None and not obj["state"].get("grasped"):
            raise PlanAlreadySatisfied(f"{describe(goal.object_id)} 已经在桌面上了")
        steps.append(PlanStep("pick", {"object_id": goal.object_id}))
        steps.append(PlanStep("place_on_table", {"object_id": goal.object_id,
                                                 "gentle": gentle}))
        steps.append(PlanStep("verify", {"condition": "object_on_table",
                                         "object_id": goal.object_id}))
        explanation = (f"我将把{describe(goal.object_id)}拿出来放回桌面"
                       + ("。它是易碎品，我会轻拿轻放" if gentle else ""))
    elif goal.action.value in ("place_on", "place_next_to"):
        ref = _find(snapshot, goal.target_id or "")
        if ref is None:
            raise PlanError("参照物体不存在")
        if ref["id"] == goal.object_id:
            raise PlanError("目标和参照物是同一个物体")
        if goal.action.value == "place_on":
            # 属性冲突规则（确定性）：拒绝时说明原因并给替代方案
            mass = attrs.get("mass_kg")
            capacity = ref["attributes"].get("max_supported_mass_kg")
            if mass is not None and capacity is not None and float(mass) > float(capacity):
                raise PlanError(
                    f"{describe(goal.object_id)}质量 {float(mass):.6f}kg，超过"
                    f"{describe(ref['id'])}承重上限 {float(capacity):.2f}kg；"
                    "为避免损坏，我可以把它放到盘子旁边或盒子里。")
            if ref["attributes"].get("fragile"):
                raise PlanError(f"{describe(ref['id'])}是易碎品，承受不了别的物体，"
                                f"我可以把{describe(goal.object_id)}放到它旁边，"
                                f"你说'放旁边'就行")
            if attrs.get("weight") == "heavy":
                raise PlanError(f"{describe(goal.object_id)}比较重，压在"
                                f"{describe(ref['id'])}上不安全，放进盒子或放旁边更稳妥")
            if "stackable" not in ref["affordances"]:
                raise PlanError(f"{describe(ref['id'])}不支持叠放")
        skill = goal.action.value
        cond = "object_on_target" if skill == "place_on" else "object_next_to_target"
        rel = "上面" if skill == "place_on" else "旁边"
        steps.append(PlanStep("pick", {"object_id": goal.object_id}))
        steps.append(PlanStep(skill, {"object_id": goal.object_id,
                                      "target_id": goal.target_id,
                                      "gentle": gentle}))
        steps.append(PlanStep("verify", {"condition": cond,
                                         "object_id": goal.object_id,
                                         "target_id": goal.target_id}))
        explanation = f"我将把{describe(goal.object_id)}放到{describe(goal.target_id)}{rel}"
    elif goal.action.value == "place_in":
        tgt = _find(snapshot, goal.target_id or "")
        if tgt is None or "container" not in tgt["affordances"]:
            raise PlanError("目标容器不存在")
        if obj["state"].get("inside") == goal.target_id:
            raise PlanAlreadySatisfied(
                f"{describe(goal.object_id)} 已经在{describe(goal.target_id)}里了")
        steps.append(PlanStep("pick", {"object_id": goal.object_id}))
        steps.append(PlanStep("place_in", {"object_id": goal.object_id,
                                           "target_id": goal.target_id,
                                           "gentle": gentle}))
        steps.append(PlanStep("verify", {"condition": "object_inside_target",
                                         "object_id": goal.object_id,
                                         "target_id": goal.target_id}))
        explanation = (f"我将抓取{describe(goal.object_id)}，并把它放入{describe(goal.target_id)}"
                       + ("。它是易碎品，我会轻拿轻放" if gentle else ""))
    else:
        raise PlanError(f"不支持的动作 {goal.action}")

    validate_plan(steps, snapshot)
    return Plan(goal=goal, steps=steps, explanation=explanation, pickup_xy=pickup_xy)


def validate_plan(steps: list[PlanStep], snapshot: list[dict]) -> None:
    """独立校验：技能已注册、引用对象存在。不合法抛 PlanError。"""
    ids = {e["id"] for e in snapshot}
    for step in steps:
        if step.skill not in SKILL_REGISTRY:
            raise PlanError(f"未注册的技能 {step.skill}")
        for key in ("object_id", "target_id"):
            oid = step.args.get(key)
            if oid is not None and oid not in ids:
                raise PlanError(f"计划引用了不存在的对象 {oid}")


def patch_plan_target(plan: Plan, remaining: list[PlanStep], new_target_id: str,
                      snapshot: list[dict]) -> list[PlanStep]:
    """局部修改：把剩余步骤中的目标容器换掉（对象已抓起时不需要重来）。"""
    patched = []
    for step in remaining:
        args = dict(step.args)
        if "target_id" in args:
            args["target_id"] = new_target_id
        patched.append(PlanStep(step.skill, args))
    validate_plan(patched, snapshot)
    plan.goal.target_id = new_target_id
    return patched
