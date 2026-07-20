"""执行编排器：把计划变成动作，处理反馈、失败恢复与中断。

线程模型（阶段 D 审查结论 #2；UI-SAFE-01）：
- 每个场景有单一机器人所有者线程独占 env.step / env.render /
  会触发 RGBD/YOLO 的 world.snapshot；
- UI / Timer / LLM / 主线程只调用 pause/resume/cancel/patch_target 等控制接口，
  或读带锁 latest-frame / _snapshot / viz_frame；
- 快照由所有者线程 publish_view 或 step_listener 刷入带锁缓存；
- 构造期若 auto_start=True，允许构造线程作为临时所有者完成首帧发布，
  之后 continuous monitor / 执行线程接管，构造线程不得再触碰 env。

失败恢复（审查结论 #3）：技能单次尝试，编排器按错误码恢复并输出叙事：
  GRASP_MISSED  → 原步骤重试一次（播报"第一次抓取没有成功…"）
  OBJECT_DROPPED→ 补一个 pick 再继续
  VERIFY_FAILED → 按当前场景重新生成计划执行一次
  其余          → 报告失败并请求用户协助
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

import sapien

from lingxi.agent.planner import (
    Plan,
    PlanAlreadySatisfied,
    PlanStep,
    make_plan,
    patch_plan_target,
)
from lingxi.dialogue.manager import TaskGoal
from lingxi.dialogue.resolver import describe
from lingxi.skills.base import SkillErrorCode
from lingxi.skills.core import CARRY_Z, LIFT_Z, SKILL_REGISTRY


class RobotState(str, Enum):
    IDLE = "idle"
    EXECUTING = "executing"
    MONITORING = "monitoring"   # 常驻指令：空闲步进推动世界 + 规则匹配
    PAUSED = "paused"
    CANCELLING = "cancelling"


from lingxi.agent.schemas import StandingRule  # noqa: E402 - 纯数据类，无循环依赖


@dataclass
class ExecEvent:
    kind: str          # plan_started/step_started/step_done/say/retry/replan/patched/
    message: str = ""  # paused/resumed/plan_done/plan_failed/plan_cancelled/video_saved
    data: dict = field(default_factory=dict)


STEP_NARRATION = {
    "pick": "正在抓取{obj}…",
    "place_in": "正在把{obj}放入{tgt}…",
    "place_on": "正在把{obj}放到{tgt}上面…",
    "place_next_to": "正在把{obj}放到{tgt}旁边…",
    "verify": "正在验证结果…",
}


class Orchestrator:
    # concise 播报下不推给用户的过程事件（日志始终全量）
    _CHATTER_KINDS = frozenset({"plan_started", "step_started", "step_done"})

    def __init__(self, session, on_event: Optional[Callable[[ExecEvent], None]] = None,
                 video_dir: Optional[Path] = None, log_path: Optional[Path] = None,
                 logger=None, continuous: bool = False, narration: str = "detailed",
                 auto_start: bool = True):
        from lingxi.obs import JsonlLogger

        self.session = session
        self.control = session.control
        self.state = RobotState.IDLE
        self.on_event = on_event or (lambda e: None)
        self.video_dir = Path(video_dir) if video_dir else None
        self._owns_logger = logger is None and log_path is not None
        self.logger = logger or (JsonlLogger(Path(log_path)) if log_path else None)
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        # continuous：动态场景（如流水线）监控线程随会话常开——没有规则也空闲步进
        # 推动世界（皮带在对话开始前就转起来）；规则集空时状态仍显示空闲
        self._continuous = continuous
        self._narration = narration   # detailed=逐步骤播报；concise=每件一句结果
        self._monitor_thread: Optional[threading.Thread] = None
        self._queue: deque[Plan] = deque()
        self._patch_target: Optional[str] = None
        self._standing_rules: list[StandingRule] = []   # 常驻规则集（可动态增删）
        self._standing_done: set = set()
        self._in_plan = False
        self._task_count = 0
        # 空缓存直至 publish_view / start：任意线程只读，禁止直调 world.snapshot
        self._snapshot: list[dict] = []
        self._snap_counter = 0
        self._owner_tid: Optional[int] = None
        self._started = False
        session.step_listeners.append(self._refresh_snapshot)
        if auto_start:
            self.start()

    # ---------------- 快照（跨线程安全读） ----------------
    def _refresh_snapshot(self):
        self._snap_counter += 1
        if self._snap_counter % 10 == 0:
            snap = self.session.world.snapshot()
            with self._lock:
                self._snapshot = snap
                self._owner_tid = threading.get_ident()

    def publish_view(self):
        """所有者线程：渲染一帧 + 感知/真值快照，原子发布。UI 不得调用。"""
        self._owner_tid = threading.get_ident()
        self.session.capture_frame()
        if not self.session.recording:
            self.session.frames.clear()
        snap = self.session.world.snapshot()
        with self._lock:
            self._snapshot = snap

    def start(self):
        """所有者线程：发布首帧/快照；continuous 时再启动唯一 monitor。"""
        if self._started:
            return
        self.publish_view()
        self._started = True
        if self._continuous:
            self._start_monitor()

    def snapshot(self) -> list[dict]:
        """任意线程只读带锁缓存——永不触发 world.snapshot / RGBD / YOLO。"""
        with self._lock:
            return list(self._snapshot)

    def force_snapshot_refresh(self):
        """丢弃陈旧缓存并重采。仅限所有者线程（或已停监控的生命周期窗口）。"""
        self.publish_view()

    @property
    def owner_thread_id(self) -> Optional[int]:
        return self._owner_tid

    @property
    def scene_generation(self) -> int:
        return self.session.get_frame_generation()

    @property
    def busy(self) -> bool:
        return self.state != RobotState.IDLE

    # ---------------- 对外控制接口（主线程调用） ----------------
    def submit(self, plan: Plan) -> bool:
        """空闲时立即执行；忙碌或监控线程在跑时加入队列（由其顺序消费）。"""
        with self._lock:
            if self.state != RobotState.IDLE or self._monitor_alive:
                self._queue.append(plan)
                self._emit("queued", f"已排队：{plan.explanation}")
                return True
            self.state = RobotState.EXECUTING
        self.control.reset()
        self._patch_target = None
        self._thread = threading.Thread(target=self._run_plan, args=(plan,), daemon=True)
        self._thread.start()
        return True

    def pause(self) -> bool:
        if self.state not in (RobotState.EXECUTING, RobotState.MONITORING):
            return False
        self.control.request_pause()
        self.state = RobotState.PAUSED
        self._emit("paused", "已在安全点暂停。")
        return True

    def resume(self) -> bool:
        if self.state != RobotState.PAUSED:
            return False
        self.state = (RobotState.EXECUTING if self._in_plan
                      else RobotState.MONITORING if self._standing_rules
                      else RobotState.EXECUTING)
        self.control.resume()
        self._emit("resumed", "继续执行。")
        return True

    def cancel(self) -> bool:
        """取消当前任务、清空队列；监控模式下同时停止监控。"""
        if self.state not in (RobotState.EXECUTING, RobotState.PAUSED,
                              RobotState.MONITORING):
            return False
        if self._standing_rules:
            with self._lock:
                self._standing_rules = []
            self._emit("standing_stopped", "已停止全部持续任务。")
        with self._lock:
            dropped = len(self._queue)
            self._queue.clear()
        if dropped:
            self._emit("queue_cleared", f"已清空 {dropped} 个排队任务。")
        self.state = RobotState.CANCELLING
        self.control.request_cancel()
        return True

    # ---------------- 常驻指令（监控模式，规则集可动态增删） ----------------
    @property
    def standing_rules(self) -> list[StandingRule]:
        with self._lock:
            return list(self._standing_rules)

    @property
    def _monitor_alive(self) -> bool:
        return bool(self._monitor_thread and self._monitor_thread.is_alive())

    def _start_monitor(self):
        self._standing_done = set()
        self._last_positions = {}
        self._release_candidates: list[str] = []
        self._monitor_thread = threading.Thread(target=self._standing_loop, daemon=True)
        self._monitor_thread.start()

    def start_standing(self, rule: StandingRule) -> bool:
        """新增一条常驻规则。监控线程在跑（常开或已有规则）→ 热追加/替换
        （查询条件相同时替换，如"红色改放另一个盒子"）；否则启动监控线程。"""
        with self._lock:
            if self._monitor_alive:
                self._standing_rules = (
                    [r for r in self._standing_rules
                     if r.object_query != rule.object_query] + [rule])
                if self.state == RobotState.IDLE:
                    self.state = RobotState.MONITORING
                self._log({"type": "standing_rule_added", "rule": rule.description,
                           "rules": [r.description for r in self._standing_rules]})
                return True
            if self.state != RobotState.IDLE:
                return False
            self.state = RobotState.MONITORING
            self._standing_rules = [rule]
        self.control.reset()
        self._patch_target = None
        self._log({"type": "standing_started", "rule": rule.description,
                   "target": rule.target_id})
        self._start_monitor()
        return True

    def stop_rule(self, query) -> Optional[str]:
        """按查询条件停止某一条常驻规则，返回其描述；无匹配返回 None。
        最后一条被移除后监控线程自然退出回到空闲。"""
        with self._lock:
            for r in self._standing_rules:
                q = r.object_query
                if ((query.color is None or q.color == query.color)
                        and (query.shape is None or q.shape == query.shape)
                        and (query.category is None or q.category == query.category)):
                    self._standing_rules = [x for x in self._standing_rules if x is not r]
                    remaining = [x.description for x in self._standing_rules]
                    if (not self._standing_rules and not self._in_plan
                            and self.state == RobotState.MONITORING):
                        self.state = RobotState.IDLE   # 常开模式：无规则回到空闲（线程续跑）
                    self._log({"type": "standing_rule_removed", "rule": r.description,
                               "rules": remaining})
                    return r.description
        return None

    def _standing_loop(self):
        from lingxi.skills.base import SkillCancelled

        self._owner_tid = threading.get_ident()
        try:
            while self._continuous or self._standing_rules:
                plan = None
                with self._lock:
                    if self._queue:
                        plan = self._queue.popleft()
                if plan is None:
                    plan = self._match_standing_rules()
                if plan is None and self._release_candidates:
                    # 工位保持语义：所有规则都不认领的零件显式放行（仅工位零件受理）
                    base = self.session.base_env
                    if hasattr(base, "release_station"):
                        for pid in self._release_candidates:
                            if base.release_station(pid):
                                self._emit("say", f"{describe(pid)}不在分拣规则内，放行。",
                                           chatter=True)
                    self._release_candidates = []
                if plan is not None:
                    with self._lock:
                        self.state = RobotState.EXECUTING
                        self._in_plan = True
                    outcome = self._execute_plan(plan)
                    self._in_plan = False
                    if outcome == "plan_cancelled":
                        if not self._continuous:
                            break
                        # 常开模式：取消只清任务与规则，产线继续运转
                        with self._lock:
                            self._standing_rules = []
                            self._queue.clear()
                            self.state = RobotState.IDLE
                        self.control.reset()
                        continue
                    if not (self._continuous or self._standing_rules):
                        break
                    with self._lock:
                        self.state = (RobotState.MONITORING if self._standing_rules
                                      else RobotState.IDLE)
                else:
                    try:
                        self.session.settle(8)  # 空闲步进：皮带前进、画面更新
                    except SkillCancelled:
                        if not self._continuous:
                            break
                        with self._lock:
                            self._standing_rules = []
                            self._queue.clear()
                            self.state = RobotState.IDLE
                        self.control.reset()
        except Exception as e:  # noqa: BLE001 - 与 _run_plan 同款兜底
            import traceback

            self._log({"type": "robot_thread_crash", "error": repr(e),
                       "traceback": traceback.format_exc()})
            self._emit("plan_failed", f"监控线程出现内部错误（{e}），已停止。")
        finally:
            with self._lock:
                self._standing_rules = []
                self._queue.clear()
                self.state = RobotState.IDLE
            self._in_plan = False

    def _match_standing_rules(self) -> Optional[Plan]:
        """规则集匹配（确定性）：对每个拾取区内已停稳且未处理过的零件，
        按规则加入顺序找第一条认领它的规则；无人认领 → 放行候选。

        静止判定：与上一监控周期位置比较，仍在皮带上移动的零件不匹配
        （对移动零件计算的抓取位姿会扑空——诊断实测过）。"""
        rules = self.standing_rules
        if not rules:
            return None
        snap = self.session.world.snapshot()
        prev = getattr(self, "_last_positions", {})
        self._last_positions = {e["id"]: e["state"]["position"] for e in snap
                                if "pickable" in e["affordances"]}
        self._release_candidates = []
        for e in snap:
            if "pickable" not in e["affordances"] or e["state"].get("grasped"):
                continue
            if e["state"].get("inside"):
                continue
            pos = e["state"]["position"]
            stationary_in_zone = False
            zone = next((r.zone for r in rules if r.zone is not None), None)
            if zone is not None:
                in_zone = (zone.get("x_min", -9) <= pos[0] <= zone.get("x_max", 9)
                           and zone.get("y_min", -9) <= pos[1] <= zone.get("y_max", 9))
                if e["id"] in self._standing_done and not in_zone:
                    # 已处理零件离开拾取区（回收再上线）→ 视为新一轮零件
                    self._standing_done.discard(e["id"])
                last = prev.get(e["id"])
                # 阈值容忍感知抖动（毫米级）；皮带零件每监控周期位移 ≥12mm，界限清晰
                stationary = (last is not None and abs(pos[0] - last[0]) <= 5e-3
                              and abs(pos[1] - last[1]) <= 5e-3)
                if not (in_zone and stationary):
                    continue  # 区域外或还在移动（对移动零件抓取会扑空）
                stationary_in_zone = True
            rule = None
            if e["id"] not in self._standing_done:
                for r in rules:
                    q = r.object_query
                    if ((not q.color or e["attributes"].get("color") == q.color)
                            and (not q.shape or e["attributes"].get("shape") == q.shape)
                            and (not q.category or e.get("category") == q.category)):
                        rule = r
                        break
            if rule is None:
                if stationary_in_zone:
                    # 工位保持语义：停稳但没有规则认领 → 交给放行流程
                    self._release_candidates.append(e["id"])
                continue
            try:
                goal = TaskGoal(rule.action, e["id"], rule.target_id)
                plan = make_plan(goal, snap)
            except Exception:  # noqa: BLE001 - 无法规划的对象跳过，不阻塞监控
                self._standing_done.add(e["id"])
                continue
            self._standing_done.add(e["id"])
            self._emit("say", f"发现{describe(e['id'])}，开始处理。", chatter=True)
            return plan
        return None

    def patch_target(self, new_target_id: str) -> bool:
        """执行中改目标容器（局部修改，不整体重来）。"""
        if self.state not in (RobotState.EXECUTING, RobotState.PAUSED):
            return False
        self._patch_target = new_target_id
        # 若正在执行 place 段，打断当前技能（循环里识别为 patch 而非取消）
        self.control.request_cancel()
        if self.state == RobotState.PAUSED:
            self.state = RobotState.EXECUTING
        return True

    def wait(self, timeout: Optional[float] = None):
        if self._thread:
            self._thread.join(timeout)

    # ---------------- 机器人线程 ----------------
    def _run_plan(self, first_plan: Plan):
        """队列 worker：顺序执行当前计划与后续排队计划。

        兜底 try/except：机器人线程内任何未捕获异常都不允许让状态卡死在
        EXECUTING（否则 UI 永久冻结）——记日志、播报失败、回到 IDLE。
        """
        self._owner_tid = threading.get_ident()
        plan: Optional[Plan] = first_plan
        try:
            while plan is not None:
                outcome = self._execute_plan(plan)
                with self._lock:
                    has_more = bool(self._queue)
                    if outcome == "plan_cancelled":
                        self._queue.clear()  # 取消 = 用户叫停一切
                        plan = None
                    elif has_more:
                        plan = self._queue.popleft()
                    else:
                        plan = None
                # 单个任务失败不吞掉后续任务（曾发生验证误判连带丢弃排队任务）
                if outcome == "plan_failed" and plan is not None:
                    self._emit("say", "这个任务先放一放，我继续执行后面的任务。")
        except Exception as e:  # noqa: BLE001
            import traceback

            self._log({"type": "robot_thread_crash", "error": repr(e),
                       "traceback": traceback.format_exc()})
            with self._lock:
                self._queue.clear()
            self._emit("plan_failed", f"执行线程出现内部错误（{e}），已停止。请重置场景后重试。")
        finally:
            with self._lock:
                self.state = RobotState.IDLE

    def _execute_plan(self, plan: Plan) -> str:
        self._task_count += 1
        self.session.frames.clear()      # 上一任务残留不进本任务视频
        self.session.recording = True    # 仅任务期间累积帧
        self._emit("plan_started", plan.explanation,
                   {"steps": [s.skill for s in plan.steps]})
        steps = deque(plan.steps)
        retry_budget, replan_budget = 1, 1
        outcome = "plan_failed"
        outcome_msg = ""

        while steps:
            self._apply_patch_if_any(plan, steps)
            step = steps[0]
            self._emit("step_started", self._narrate(step), {"skill": step.skill})
            kwargs = dict(step.args)
            if step.skill == "pick":
                kwargs["max_retries"] = 0  # 重试叙事由编排器负责
            result = SKILL_REGISTRY[step.skill]["fn"](self.session, **kwargs)
            self._log({"type": "skill_result", **result.to_dict()})

            if result.success:
                steps.popleft()
                self._emit("step_done", result.message, {"skill": step.skill})
                continue

            if result.error_code == SkillErrorCode.CANCELLED:
                if self._patch_target:
                    self.control.reset()   # patch 引发的打断：清标志，循环顶部改目标重跑
                    continue
                self._safe_cancel(plan)
                outcome, outcome_msg = "plan_cancelled", "任务已取消。"
                break

            # ---- 失败恢复 ----
            code = result.error_code
            if code == SkillErrorCode.GRASP_MISSED and retry_budget > 0:
                retry_budget -= 1
                self._emit("retry", "第一次抓取没有成功，我会调整接近位置并重试一次。")
                continue
            if code == SkillErrorCode.OBJECT_DROPPED and replan_budget > 0:
                replan_budget -= 1
                obj = step.args.get("object_id", plan.goal.object_id)
                self._emit("replan", f"{describe(obj)}在移动过程中掉落了，我重新抓取。")
                steps.appendleft(PlanStep("pick", {"object_id": obj}))
                continue
            if code == SkillErrorCode.VERIFY_FAILED and replan_budget > 0:
                replan_budget -= 1
                self._emit("replan", "结果不符合预期，我按当前场景重新规划再试一次。")
                try:
                    new_plan = make_plan(plan.goal, self.session.world.snapshot())
                    steps = deque(new_plan.steps)
                    continue
                except PlanAlreadySatisfied:
                    # 重规划发现目标其实已达成（如验证曾误判）→ 按成功收尾
                    steps.clear()
                    continue
                except Exception as e:  # noqa: BLE001
                    outcome_msg = f"重新规划失败：{e}"
                    break
            outcome_msg = f"{result.message}。需要你的协助。"
            break
        else:
            outcome, outcome_msg = "plan_done", self._done_message(plan)

        self._flush_video()
        self._emit(outcome, outcome_msg)
        return outcome

    def _apply_patch_if_any(self, plan: Plan, steps: deque):
        if not self._patch_target:
            return
        new_target = self._patch_target
        self._patch_target = None
        remaining = patch_plan_target(plan, list(steps), new_target,
                                      self.session.world.snapshot())
        steps.clear()
        steps.extend(remaining)
        self._emit("patched", f"好的，改放到{describe(new_target)}。",
                   {"new_target": new_target})

    def _safe_cancel(self, plan: Plan):
        """取消的安全语义：夹着物体则放回拾取原位，再回安全高度。"""
        self.control.reset()
        held = self.session.world.grasped_id()
        try:
            if held and plan.pickup_xy:
                self._emit("say", f"我先把{describe(held)}放回原处。")
                tcp_q = self.session.base_env.agent.tcp.pose.sp.q
                x, y = plan.pickup_xy
                self.session.move_to_pose(sapien.Pose([x, y, CARRY_Z], tcp_q))
                self.session.move_to_pose(sapien.Pose([x, y, 0.06], tcp_q))
                self.session.open_gripper()
                self.session.move_to_pose(sapien.Pose([x, y, LIFT_Z], tcp_q))
                self.session.settle(8)
            else:
                tcp = self.session.base_env.agent.tcp.pose.sp
                self.session.move_to_pose(sapien.Pose([tcp.p[0], tcp.p[1], LIFT_Z], tcp.q))
        except Exception as e:  # noqa: BLE001 - 安全动作失败不应吞掉取消流程
            self._log({"type": "safe_cancel_error", "error": str(e)})

    # ---------------- 输出 ----------------
    def _narrate(self, step: PlanStep) -> str:
        tpl = STEP_NARRATION.get(step.skill, step.skill)
        return tpl.format(obj=describe(step.args.get("object_id", "")),
                          tgt=describe(step.args.get("target_id", "")))

    def _done_message(self, plan: Plan) -> str:
        obj, tgt = describe(plan.goal.object_id), describe(plan.goal.target_id or "")
        action = plan.goal.action.value
        if action == "place_on":
            return f"{obj}已经叠放到{tgt}上面，任务完成。"
        if action == "place_next_to":
            return f"{obj}已经放到{tgt}旁边，任务完成。"
        if plan.goal.target_id:
            return f"{obj}已经放入{tgt}，任务完成。"
        return f"我已经拿起了{obj}。"

    def _flush_video(self):
        """任务结束：落盘视频并停止录制（常开监控期间不得继续累积帧——
        无界增长曾致 128GB OOM，见 session.capture_frame 注释）。"""
        self.session.recording = False
        if not self.video_dir:
            self.session.frames.clear()
            return
        path = self.video_dir / f"task_{self._task_count:02d}.mp4"
        saved = self.session.flush_video(path)
        if saved:
            self._emit("video_saved", str(saved))

    def _emit(self, kind: str, message: str = "", data: Optional[dict] = None,
              chatter: bool = False):
        """chatter=True 标记纯过程性播报（"发现X/放行X"等）。
        concise 模式下过程事件只入日志不进对话，用户只看到每件的结果一句话。"""
        event = ExecEvent(kind, message, data or {})
        self._log({"type": "event", "kind": kind, "message": message, **(data or {})})
        if self._narration == "concise" and (chatter or kind in self._CHATTER_KINDS):
            return
        self.on_event(event)

    def _log(self, record: dict):
        if self.logger:
            rtype = record.pop("type", "event")
            kind = record.pop("kind", rtype)  # 事件用事件名，其余用记录类型
            self.logger.log("exec", kind, state=self.state.value, **record)

    def close(self):
        # 常开监控线程必须先停再关（否则 env.close 时线程还在步进仿真）
        self._continuous = False
        if self._monitor_alive:
            self.control.request_cancel()
            self._monitor_thread.join(30)
        if self._refresh_snapshot in self.session.step_listeners:
            self.session.step_listeners.remove(self._refresh_snapshot)  # 防重建后泄漏
        if self.logger and self._owns_logger:
            self.logger.close()
