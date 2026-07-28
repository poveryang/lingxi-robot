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

import threading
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
from lingxi.skills.base import SkillCancelled, SkillErrorCode
from lingxi.skills.core import CARRY_Z, LIFT_Z, SKILL_REGISTRY

_PLACE_SKILLS = frozenset({
    "place_in", "place_on", "place_next_to", "place_on_table",
})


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
    "inspect": "正在对{obj}进行腕拍质检…",
    "place_in": "正在把{obj}放入{tgt}…",
    "place_on": "正在把{obj}放到{tgt}上面…",
    "place_next_to": "正在把{obj}放到{tgt}旁边…",
    "verify": "正在验证结果…",
}


def apply_perception_decision(plan: Plan, decision: dict) -> Plan:
    """把检测直驱决策记到 plan 上：决策（抓不抓、抓哪类）完全由模型检测门控，
    抓取几何用解析实体的位姿精化（仿真内等价于真值；实际部署由手眼标定承担，
    检测 vs 实体偏差随决策落盘，作为感知精度证据）。"""
    for step in plan.steps:
        if step.skill == "pick":
            step.args["perception_source"] = decision["perception_source"]
            break
    plan.pickup_xy = tuple(decision["gt_position"][:2])
    plan._perception_decision = dict(decision)
    return plan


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
        # PACKAGE-04：逐件实时追溯（面板读 trace_records / package_trace_records）。
        self.package_trace_records: deque[dict] = deque(maxlen=64)
        self.trace_records: list[dict] = []
        self.package_trace_rows: list[dict] = []
        self._patch_target: Optional[str] = None
        self._standing_rules: list[StandingRule] = []   # 常驻规则集（可动态增删）
        self._standing_done: set = set()
        self._in_plan = False
        # 单调代际：replace/用户 cancel 锁内增代；in-flight plan 记启动 generation，
        # 收尾时仅 generation 未变且 reason=user 才清规则（绝不清后来的新规则）
        self._standing_generation = 0
        self._plan_standing_gen: Optional[int] = None
        self._cancel_reason: Optional[str] = None  # "user" | "replace" | None
        self._task_count = 0
        # 空缓存直至 publish_view / start：任意线程只读，禁止直调 world.snapshot
        self._snapshot: list[dict] = []
        self._snap_counter = 0
        self._owner_tid: Optional[int] = None
        self._started = False
        # OVD：已确认才放行的 guest id；未确认不进闭集 snapshot
        self._confirmed_guest_ids: set[str] = set()
        self._learned_guest_ids: set[str] = set(
            getattr(session.world, "learned_guest_ids", set()) or set()
        )
        self._ovd_detector = None
        self._ovd_ui: dict = {}
        # ENROLL-CAP：采集进度带锁；动作只在所有者线程
        from lingxi.perception.enrollment import EnrollmentStateStore
        self._enroll_store = EnrollmentStateStore()
        self._enroll_thread: Optional[threading.Thread] = None
        self._enroll_cancel = threading.Event()
        session.step_listeners.append(self._refresh_snapshot)
        session.motion_listeners.append(self._on_motion_plan)
        if auto_start:
            self.start()

    def _on_motion_plan(self, meta: dict) -> None:
        """把 mplib/screw/RRT 规划结果写入 session JSONL（替代刷屏的 stdout）。"""
        self._log({
            "type": "motion_plan",
            "ok": bool(meta.get("ok")),
            "method": meta.get("method"),
            "n_waypoints": meta.get("n_waypoints"),
            "qpos_step": meta.get("qpos_step"),
            "ms": meta.get("ms"),
            "status": meta.get("status"),
            "downsampled": bool(meta.get("downsampled")),
        })

    # ---------------- 快照（跨线程安全读） ----------------
    def _filter_snapshot(self, snap: list[dict]) -> list[dict]:
        from lingxi.perception.ovd import filter_unconfirmed_guests
        visible_guests = self._confirmed_guest_ids | self._learned_guest_ids
        filtered = filter_unconfirmed_guests(snap, visible_guests)
        # 确认后的 guest 打上 OVD/未学会 标记（UI 只读）
        out = []
        for e in filtered:
            if e["id"] in self._learned_guest_ids:
                e = dict(e)
                attrs = dict(e.get("attributes") or {})
                attrs["ovd"] = False
                attrs["learned"] = True
                attrs["ui_label"] = "已学习"
                e["attributes"] = attrs
            elif e["id"] in self._confirmed_guest_ids:
                e = dict(e)
                attrs = dict(e.get("attributes") or {})
                attrs["ovd"] = True
                attrs["learned"] = False
                attrs["ui_label"] = "OVD/未学会"
                e["attributes"] = attrs
            out.append(e)
        return out

    def _refresh_snapshot(self):
        self._snap_counter += 1
        if self._snap_counter % 10 == 0:
            snap = self._filter_snapshot(self.session.world.snapshot())
            with self._lock:
                self._snapshot = snap
                self._owner_tid = threading.get_ident()

    def publish_view(self):
        """所有者线程：渲染一帧 + 感知/真值快照，原子发布。UI 不得调用。"""
        self._owner_tid = threading.get_ident()
        self.session.capture_frame()
        if not self.session.recording:
            self.session.frames.clear()
        snap = self._filter_snapshot(self.session.world.snapshot())
        with self._lock:
            self._snapshot = snap

    def start(self):
        """所有者线程：发布首帧/快照；continuous 时再启动唯一 monitor。"""
        if self._started:
            return
        self.publish_view()
        self._warmup_ovd_if_guest()
        self._started = True
        if self._continuous:
            self._start_monitor()

    def snapshot(self) -> list[dict]:
        """任意线程只读带锁缓存——永不触发 world.snapshot / RGBD / YOLO。"""
        with self._lock:
            return list(self._snapshot)

    def set_confirmed_guest(self, object_id: str | None):
        """对话确认/清理后同步；仅影响 snapshot 过滤。"""
        with self._lock:
            if object_id:
                self._confirmed_guest_ids = {object_id}
            else:
                self._confirmed_guest_ids = set()

    def clear_ovd_runtime(self):
        """reset/切场景：清确认 guest 与 UI 态。"""
        with self._lock:
            self._confirmed_guest_ids = set()
            self._ovd_ui = {}
        self._enroll_cancel.set()
        self._enroll_store.reset()

    def enrollment_progress(self) -> dict:
        """任意线程只读采集进度（不含大图）。"""
        return self._enroll_store.get()

    def enrollment_images(self) -> tuple:
        """任意线程只读腕相机/点云快照副本。"""
        return self._enroll_store.get_images()

    def reset_enrollment_progress(self) -> None:
        """清空采集进度缓存；不清 OVD/学习对象。"""
        self._enroll_store.reset()

    def start_enrollment(self, slug: str, display_name: str = "魔方") -> tuple[bool, str]:
        """UI 发开始：所有者线程跑采集；不开启任务录像缓冲。"""
        from lingxi.perception.enrollment import (
            EnrollmentConfig,
            run_enrollment,
            sanitize_enroll_slug,
        )
        try:
            slug = sanitize_enroll_slug(slug)
        except ValueError as e:
            return False, str(e)
        with self._lock:
            if self.state in (RobotState.EXECUTING, RobotState.PAUSED,
                            RobotState.CANCELLING):
                return False, "机器人正忙，请先完成或取消当前任务再采集。"
            if self._enroll_thread is not None and self._enroll_thread.is_alive():
                return False, "采集已在进行中。"
            self.state = RobotState.EXECUTING
            self._enroll_cancel.clear()
            self.control.reset()
        self._emit("say", f"开始采集{display_name}。")

        def _run():
            self._owner_tid = threading.get_ident()
            self.session.recording = False
            self.session.external_recording = False
            try:
                result = run_enrollment(
                    self.session,
                    slug=slug,
                    display_name=display_name,
                    store=self._enroll_store,
                    config=EnrollmentConfig(),
                    cancel_check=lambda: self._enroll_cancel.is_set(),
                )
                if result.get("cancelled"):
                    self._emit("say", "采集已取消并安全放回。")
                elif result.get("ok"):
                    m = result.get("manifest") or {}
                    self._emit(
                        "say",
                        f"采集完成，共 {m.get('valid_frames')} 帧，"
                        f"覆盖 {m.get('n_faces')} 个面。可以开始训练。",
                    )
                else:
                    err = result.get("error") or "指标未完全达标"
                    self._emit("say", f"采集结束但未完全达标：{err}")
            except Exception as e:  # noqa: BLE001
                self._enroll_store.update(
                    state="failed", error=repr(e), message=f"采集异常: {e}")
                self._emit("say", f"采集失败：{e}")
            finally:
                self.session.recording = False
                self.session.external_recording = False
                with self._lock:
                    self.state = RobotState.IDLE
                    self._enroll_thread = None
                if self._continuous and not self._monitor_alive:
                    self._start_monitor()

        self._enroll_thread = threading.Thread(
            target=_run, name="lingxi-enroll", daemon=True)
        self._enroll_thread.start()
        return True, "采集已启动"

    def cancel_enrollment(self) -> bool:
        """UI 发取消：置位取消并走 control.cancel；放回由 run_enrollment 收尾。"""
        with self._lock:
            alive = (self._enroll_thread is not None
                     and self._enroll_thread.is_alive())
            if not alive:
                return self.cancel()
            self.state = RobotState.CANCELLING
            self._enroll_cancel.set()
        self.control.request_cancel()
        self._enroll_store.update(state="cancelling", message="取消请求已发送")
        self._emit("say", "正在取消采集并安全放回…")
        return True

    def _warmup_ovd_if_guest(self):
        """桌面 guest 场景：启动时预热一次 YOLOE（事件触发路径）。"""
        base = getattr(self.session, "base_env", None)
        if base is None or not getattr(base, "guest_object", False):
            return
        try:
            from lingxi.perception.ovd import OpenWorldDetector
            det = OpenWorldDetector()
            ms = det.warmup()
            self._ovd_detector = det
            self._emit("say", f"开放词汇检测已预热（{ms:.0f} ms）。", chatter=True)
        except Exception as e:  # noqa: BLE001
            self._ovd_detector = None
            if self.logger:
                self.logger.log("ovd", "warmup_failed", error=repr(e))

    def run_ovd_once(self) -> list:
        """所有者线程事件触发：取 RGBD → YOLOE raw top-3 + 闭集冲突附带。

        不使用 GT/actor ID 排序或选择。
        """
        if threading.get_ident() != self._owner_tid and self._owner_tid is not None:
            # 允许在尚未记录 owner 时由当前生命周期线程调用
            pass
        from lingxi.perception.ovd import OpenWorldDetector, run_ovd_on_rgb
        from lingxi.perception.rgbd import capture_rgbd

        if self._ovd_detector is None:
            self._ovd_detector = OpenWorldDetector()
            self._ovd_detector.warmup()
        rgb, depth_m, E, K = capture_rgbd(self.session.env, "front_camera")
        closed_model = None
        world = self.session.world
        model = getattr(world, "_model", None)
        if model is not None:
            try:
                model._ensure_model()
                closed_model = model._model
            except Exception:  # noqa: BLE001
                closed_model = None
        cands = run_ovd_on_rgb(
            self._ovd_detector, closed_model, rgb,
            depth_m=depth_m, K=K, E=E)
        if self.logger:
            from lingxi.perception.ovd import candidate_to_public_dict
            self.logger.log(
                "ovd", "event_detect",
                n=len(cands),
                candidates=[candidate_to_public_dict(c) for c in cands],
                uses_gt=False,
            )
        return cands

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
        import time as _time
        had_standing = False
        with self._lock:
            self._standing_generation += 1
            self._cancel_reason = "user"
            had_standing = bool(self._standing_rules)
            self._standing_rules = []
            self._standing_done = set()
            dropped = len(self._queue)
            self._queue.clear()
        if had_standing:
            self._emit("standing_stopped", "已停止全部持续任务。")
        if dropped:
            self._emit("queue_cleared", f"已清空 {dropped} 个排队任务。")
        self.state = RobotState.CANCELLING
        self._cancel_req_mono = _time.monotonic()
        self._log({"type": "plan_cancel_requested", "mono": self._cancel_req_mono})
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

    def _reset_package_trace_locked(self):
        self.package_trace_records.clear()
        self.trace_records = []
        self.package_trace_rows = []

    def _append_package_trace_record(self, row: dict):
        with self._lock:
            self.package_trace_records.append(dict(row))
            rows = list(self.package_trace_records)
            self.trace_records = rows
            self.package_trace_rows = rows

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

    def replace_standing(self, rules: list[StandingRule]) -> bool:
        """原子替换整套常驻规则：锁内增代 → 清旧装新 → 复位 _standing_done →
        若有 in-flight 则请求旧计划安全取消。append 仍走 start_standing。"""
        rules = list(rules)
        with self._lock:
            monitor_alive = self._monitor_alive
            # 一次性任务由 _run_plan 执行，不会设置 _in_plan，也没有监控线程。
            # 此时必须与 start_standing 一样拒绝，避免启动第二个 env 所有者线程。
            if not monitor_alive and self.state != RobotState.IDLE:
                return False
            old = [r.description for r in self._standing_rules]
            in_plan = self._in_plan
            self._standing_generation += 1
            if in_plan:
                self._cancel_reason = "replace"
            self._standing_rules = rules
            self._standing_done = set()
            self._queue.clear()
            self._release_candidates = []
            self._last_positions = {}
            if rules:
                if self.state in (RobotState.IDLE, RobotState.MONITORING,
                                 RobotState.EXECUTING, RobotState.PAUSED):
                    self.state = (RobotState.MONITORING if not in_plan
                                  else RobotState.EXECUTING)
            elif not in_plan:
                self.state = RobotState.IDLE
            self._log({"type": "standing_rules_replaced",
                       "old_rules": old,
                       "rules": [r.description for r in rules],
                       "cancelled_in_flight": in_plan,
                       "standing_generation": self._standing_generation})
        if in_plan:
            self.control.request_cancel()
        if not monitor_alive:
            if not rules:
                return True
            self.control.reset()
            self._patch_target = None
            self._start_monitor()
        elif rules and self.state == RobotState.IDLE:
            with self._lock:
                self.state = RobotState.MONITORING
        self._emit("standing_replaced",
                   ("已切换持续规则：" + "；".join(r.description for r in rules))
                   if rules else "已清空持续规则。")
        return True

    def _finish_standing_cancel(self, *, from_plan: bool) -> None:
        """统一处理 plan_cancelled / idle SkillCancelled。

        仅当 in-flight 启动时的 generation 仍为当前代，且 reason=user 时清规则；
        replace 增代或用户 cancel 已清过时，绝不能清掉后来的新规则。
        """
        with self._lock:
            reason = self._cancel_reason
            plan_gen = self._plan_standing_gen
            cur = self._standing_generation
            self._cancel_reason = None
            if from_plan:
                self._plan_standing_gen = None
            stale = from_plan and plan_gen is not None and plan_gen != cur
            if reason == "user" and not stale:
                self._standing_rules = []
                self._standing_done = set()
            # reason == "replace" 或 stale：保留当前规则（已是新一代）
            self._queue.clear()
            self.state = (RobotState.MONITORING if self._standing_rules
                          else RobotState.IDLE)
        self.control.reset()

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
                    # 测试钩子：插在 match-commit 与 accept 二次核对之间（生产为空操作）
                    plan = self._pre_accept_standing_plan(plan)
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
                    plan = self._accept_standing_plan(plan)
                if plan is not None:
                    outcome = self._execute_plan(plan)
                    with self._lock:
                        self._in_plan = False
                    if outcome == "plan_cancelled":
                        self._finish_standing_cancel(from_plan=True)
                        if not (self._continuous or self.standing_rules):
                            break
                        continue
                    with self._lock:
                        self._plan_standing_gen = None
                    if not (self._continuous or self.standing_rules):
                        break
                    with self._lock:
                        self.state = (RobotState.MONITORING if self._standing_rules
                                      else RobotState.IDLE)
                else:
                    try:
                        self.session.settle(8)  # 空闲步进：皮带前进、画面更新
                    except SkillCancelled:
                        self._finish_standing_cancel(from_plan=False)
                        if not (self._continuous or self.standing_rules):
                            break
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
                self._plan_standing_gen = None
            self._in_plan = False

    def _pre_accept_standing_plan(self, plan: Optional[Plan]) -> Optional[Plan]:
        """match 返回后、accept 二次核对前的钩子（测试可插入 barrier；生产原样返回）。"""
        return plan

    def _accept_standing_plan(self, plan: Plan) -> Optional[Plan]:
        """锁内二次核对 matched generation，成功才标 EXECUTING / _plan_standing_gen；
        say 延后到核对成功后（避免旧 plan 播报）。队列计划无 _standing_gen 则用当前代。"""
        with self._lock:
            matched_gen = getattr(plan, "_standing_gen", None)
            if matched_gen is not None and matched_gen != self._standing_generation:
                return None
            self.state = RobotState.EXECUTING
            self._in_plan = True
            self._plan_standing_gen = (
                int(matched_gen) if matched_gen is not None
                else self._standing_generation)
            say = getattr(plan, "_standing_say", None)
        if say:
            self._emit("say", say, chatter=True)
        return plan

    def _match_standing_rules(self) -> Optional[Plan]:
        """规则集匹配（确定性）：对每个拾取区内已停稳且未处理过的零件，
        按规则加入顺序找第一条认领它的规则；无人认领 → 放行候选。

        静止判定：与上一监控周期位置比较，仍在皮带上移动的零件不匹配
        （对移动零件计算的抓取位姿会扑空——诊断实测过）。
        提交时把 gen_at_start 记在 plan 上；say 延后到 _accept_standing_plan
        二次核对成功后，堵住 match→accept 的 TOCTOU。"""
        with self._lock:
            gen_at_start = self._standing_generation
            rules = list(self._standing_rules)
            done = set(self._standing_done)
        if not rules:
            return None
        snap = self.session.world.snapshot()
        world = self.session.world
        detection_decision = getattr(world, "standing_detection_decision", None)
        if (callable(detection_decision)
                and getattr(world, "scene_key", None) == "conveyor"
                and getattr(world, "_active_backend", None) == "model"):
            return self._match_standing_detection_rules(
                rules, done, snap, gen_at_start, detection_decision)
        prev = getattr(self, "_last_positions", {})
        last_positions = {e["id"]: e["state"]["position"] for e in snap
                          if "pickable" in e["affordances"]}
        release_candidates: list[str] = []
        pending_done_add: set[str] = set()
        pending_done_discard: list[str] = []
        chosen: Optional[Plan] = None
        chosen_say: Optional[str] = None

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
                if e["id"] in done and not in_zone:
                    pending_done_discard.append(e["id"])
                    done.discard(e["id"])
                last = prev.get(e["id"])
                # 阈值容忍感知抖动（毫米级）；皮带零件每监控周期位移 ≥12mm，界限清晰
                stationary = (last is not None and abs(pos[0] - last[0]) <= 5e-3
                              and abs(pos[1] - last[1]) <= 5e-3)
                if not (in_zone and stationary):
                    continue  # 区域外或还在移动（对移动零件抓取会扑空）
                stationary_in_zone = True
            rule = None
            if e["id"] not in done:
                for r in rules:
                    q = r.object_query
                    if ((not q.color or e["attributes"].get("color") == q.color)
                            and (not q.shape or e["attributes"].get("shape") == q.shape)
                            and (not q.category or e.get("category") == q.category)):
                        rule = r
                        break
            if rule is None:
                if stationary_in_zone:
                    release_candidates.append(e["id"])
                continue
            try:
                goal = TaskGoal(rule.action, e["id"], rule.target_id)
                plan = make_plan(goal, snap)
            except Exception:  # noqa: BLE001 - 无法规划的对象跳过，不阻塞监控
                pending_done_add.add(e["id"])
                done.add(e["id"])
                continue
            pending_done_add.add(e["id"])
            chosen = plan
            chosen_say = f"发现{describe(e['id'])}，开始处理。"
            break

        with self._lock:
            if self._standing_generation != gen_at_start:
                # replace/cancel 已增代：丢弃整次匹配副作用
                return None
            self._last_positions = last_positions
            self._release_candidates = release_candidates
            for oid in pending_done_discard:
                self._standing_done.discard(oid)
            self._standing_done.update(pending_done_add)
            if chosen is None:
                return None
            # 携带匹配代际；say 延后到 accept 二次核对成功
            chosen._standing_gen = gen_at_start
            chosen._standing_say = chosen_say
            return chosen

    def _match_standing_detection_rules(
        self, rules, done, snap, gen_at_start, detection_decision,
    ) -> Optional[Plan]:
        """流水线模型检测直驱：检测决定是否抓及抓取平移，PID 只作日志/验证。"""
        prev = getattr(self, "_last_positions", {})
        last_positions = {e["id"]: e["state"]["position"] for e in snap
                          if "pickable" in e["affordances"]}
        release_candidates: list[str] = []
        pending_done_discard: list[str] = []
        excluded = set(done)
        for e in snap:
            if "pickable" not in e["affordances"]:
                continue
            pos = e["state"]["position"]
            zone = next((r.zone for r in rules if r.zone is not None), None)
            in_zone = bool(zone is not None
                           and zone.get("x_min", -9) <= pos[0] <= zone.get("x_max", 9)
                           and zone.get("y_min", -9) <= pos[1] <= zone.get("y_max", 9))
            if e["id"] in done and not in_zone:
                pending_done_discard.append(e["id"])
                excluded.discard(e["id"])
            if e["state"].get("inside") or e["state"].get("grasped"):
                excluded.add(e["id"])
                continue
            last = prev.get(e["id"])
            stationary = (last is not None and abs(pos[0] - last[0]) <= 5e-3
                          and abs(pos[1] - last[1]) <= 5e-3)
            claimed = any(
                (not r.object_query.color
                 or e["attributes"].get("color") == r.object_query.color)
                and (not r.object_query.shape
                     or e["attributes"].get("shape") == r.object_query.shape)
                and (not r.object_query.category
                     or e.get("category") == r.object_query.category)
                for r in rules)
            if in_zone and stationary and not claimed:
                release_candidates.append(e["id"])

        chosen = None
        chosen_say = None
        for rule in rules:
            decision = detection_decision(rule.object_query, exclude=excluded)
            if decision is None:
                continue
            try:
                goal = TaskGoal(rule.action, decision["object_id"], rule.target_id)
                chosen = apply_perception_decision(make_plan(goal, snap), decision)
            except Exception:  # noqa: BLE001 - 当前帧不可规划则等待下一帧
                excluded.add(decision["object_id"])
                continue
            chosen_say = f"检测到{describe(decision['object_id'])}，开始处理。"
            break

        with self._lock:
            if self._standing_generation != gen_at_start:
                return None
            self._last_positions = last_positions
            self._release_candidates = release_candidates
            for oid in pending_done_discard:
                self._standing_done.discard(oid)
            if chosen is None:
                return None
            chosen._standing_gen = gen_at_start
            chosen._standing_say = chosen_say
            return chosen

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
        if not getattr(self.session, "external_recording", False):
            # 上一任务残留不进本任务视频；外部连续成片则跨任务保留。
            start_recording = getattr(self.session, "start_recording", None)
            if callable(start_recording):
                start_recording()
            else:  # 测试桩/旧兼容对象
                self.session.frames.clear()
                self.session.recording = True
        self._emit("plan_started", plan.explanation,
                   {"steps": [s.skill for s in plan.steps]})
        steps = deque(plan.steps)
        retry_budget, replan_budget = 1, 1
        outcome = "plan_failed"
        outcome_msg = ""
        fail_code = None

        while steps:
            self._apply_patch_if_any(plan, steps)
            step = steps[0]
            self._emit("step_started", self._narrate(step), {"skill": step.skill})
            kwargs = dict(step.args)
            if step.skill == "pick":
                kwargs["max_retries"] = 0  # 重试叙事由编排器负责
                # 抓起前记桌面起点（持物后位姿会跟夹爪走，不能事后补）
                self._record_pick_start(
                    step.args.get("object_id") or plan.goal.object_id)
            if step.skill == "inspect":
                kwargs.setdefault("trace_append", self._append_package_trace_record)
            result = SKILL_REGISTRY[step.skill]["fn"](self.session, **kwargs)
            result_record = {"type": "skill_result", **result.to_dict()}
            if step.skill == "pick" and hasattr(plan, "_standing_gen"):
                decision = getattr(plan, "_perception_decision", None)
                if decision is None:
                    # 审计字段只描述事实；生产默认不会创建这种常驻计划。
                    result_record["perception_source"] = "gt_fallback"
                else:
                    result_record.update({
                        "perception_source": decision["perception_source"],
                        "decision_frame_ts": decision.get("frame_ts"),
                        "detected_shape": decision.get("detected_shape"),
                        "detection_confidence": decision.get("confidence"),
                        "detected_position": decision.get("detected_position"),
                        "gt_position": decision.get("gt_position"),
                        "position_error_cm": decision.get("position_error_cm"),
                    })
            self._log(result_record)

            if result.success:
                if step.skill in _PLACE_SKILLS:
                    oid = step.args.get("object_id") or plan.goal.object_id
                    tid = (step.args.get("target_id")
                           or getattr(plan.goal, "target_id", None))
                    self._record_place_end(oid, tid)
                if step.skill == "place_in":
                    mark_placed = getattr(self.session.world, "mark_placed", None)
                    if mark_placed is not None:
                        mark_placed(step.args.get("object_id", plan.goal.object_id))
                    # 检测直驱计划只有成功入盒后才消费该实体；抓取/放置失败
                    # 必须允许监控循环在下一帧对同一物理件重试。
                    if hasattr(plan, "_perception_decision"):
                        with self._lock:
                            if (getattr(plan, "_standing_gen", None)
                                    == self._standing_generation):
                                self._standing_done.add(
                                    step.args.get("object_id", plan.goal.object_id))
                steps.popleft()
                self._emit("step_done", result.message, {"skill": step.skill})
                continue

            if result.error_code == SkillErrorCode.CANCELLED:
                if self._patch_target:
                    self.control.reset()   # patch 引发的打断：清标志，循环顶部改目标重跑
                    continue
                self._safe_cancel(plan)
                outcome, outcome_msg = "plan_cancelled", "任务已取消。"
                import time as _time
                done_mono = _time.monotonic()
                req_mono = getattr(self, "_cancel_req_mono", None)
                self._log({
                    "type": "plan_cancelled",
                    "mono": done_mono,
                    "cancel_to_done_ms": (
                        None if req_mono is None
                        else int((done_mono - req_mono) * 1000)
                    ),
                })
                break

            # ---- 失败恢复 ----
            code = result.error_code
            if code == SkillErrorCode.GRASP_MISSED and retry_budget > 0:
                retry_budget -= 1
                # concise 下也不刷屏；夹取失败永不走语音播报
                self._emit(
                    "retry",
                    "第一次抓取没有成功，我会调整接近位置并重试一次。",
                    chatter=True,
                )
                continue
            if code == SkillErrorCode.OBJECT_DROPPED and replan_budget > 0:
                replan_budget -= 1
                obj = step.args.get("object_id", plan.goal.object_id)
                if getattr(plan, "_perception_decision", None) is not None:
                    outcome_msg = (
                        f"{describe(obj)}在移动过程中掉落；等待下一帧模型检测后再抓取。")
                    fail_code = code
                    break
                self._emit("replan", f"{describe(obj)}在移动过程中掉落了，我重新抓取。")
                steps.appendleft(PlanStep("pick", {"object_id": obj}))
                continue
            if code == SkillErrorCode.VERIFY_FAILED and replan_budget > 0:
                replan_budget -= 1
                self._emit("replan", "结果不符合预期，我按当前场景重新规划再试一次。")
                try:
                    new_plan = make_plan(plan.goal, self.session.world.snapshot())
                    if getattr(plan, "_perception_decision", None) is not None:
                        outcome_msg = "结果不符合预期；检测直驱任务不使用 GT 重规划抓取。"
                        fail_code = code
                        break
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
            fail_code = code
            break
        else:
            outcome, outcome_msg = "plan_done", self._done_message(plan)

        self._flush_video()
        emit_data = {}
        if fail_code is not None:
            emit_data["error_code"] = (
                fail_code.value if isinstance(fail_code, SkillErrorCode)
                else str(fail_code)
            )
        self._emit(outcome, outcome_msg, emit_data or None)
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

    def _object_xyz(self, object_id: str) -> Optional[list[float]]:
        """当前物体世界系 xyz：优先世界快照，其次仿真 actor。"""
        if not object_id:
            return None
        try:
            snap = self.session.world.snapshot()
        except Exception:  # noqa: BLE001
            snap = []
        for e in snap:
            if e.get("id") != object_id:
                continue
            pos = (e.get("state") or {}).get("position")
            if pos is None:
                break
            return [float(pos[0]), float(pos[1]), float(pos[2])]
        objects = getattr(self.session.base_env, "objects", None) or {}
        actor = objects.get(object_id)
        if actor is None:
            return None
        try:
            p = actor.pose.sp.p
            return [float(p[0]), float(p[1]), float(p[2])]
        except Exception:  # noqa: BLE001
            return None

    def _record_pick_start(self, object_id: str) -> None:
        journal = getattr(self.session, "pose_journal", None)
        if journal is None or not object_id:
            return
        pos = self._object_xyz(object_id)
        if pos is None:
            return
        journal.mark_pick_start(object_id, pos, logger=self.logger)

    def _record_place_end(self, object_id: str, target_id: Optional[str]) -> None:
        journal = getattr(self.session, "pose_journal", None)
        if journal is None or not object_id:
            return
        pos = self._object_xyz(object_id)
        if pos is None:
            return
        journal.mark_place_end(
            object_id, pos, target_id=target_id, logger=self.logger)

    def _safe_cancel(self, plan: Plan):
        """取消的安全语义：夹着物体则放回拾取原位，再回安全高度。"""
        self.control.reset()
        held = self.session.world.grasped_id()
        try:
            pickup_xy = plan.pickup_xy
            if held and not pickup_xy:
                journal = getattr(self.session, "pose_journal", None)
                origin = journal.pick_origin(held) if journal is not None else None
                if origin is not None:
                    pickup_xy = (float(origin[0]), float(origin[1]))
            if held and pickup_xy:
                self._emit("say", f"我先把{describe(held)}放回原处。")
                tcp_q = self.session.base_env.agent.tcp.pose.sp.q
                x, y = pickup_xy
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
        if action == "inspect":
            return f"{obj}已完成腕拍质检留档。"
        if plan.goal.target_id:
            return f"{obj}已经放入{tgt}，任务完成。"
        return f"我已经拿起了{obj}。"

    def _flush_video(self):
        """任务结束：落盘视频并停止录制（常开监控期间不得继续累积帧——
        无界增长曾致 128GB OOM，见 session.capture_frame 注释）。"""
        if getattr(self.session, "external_recording", False):
            return
        stop_recording = getattr(self.session, "stop_recording", None)
        if callable(stop_recording):
            stop_recording()
        else:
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
        self._enroll_cancel.set()
        if self._enroll_thread is not None and self._enroll_thread.is_alive():
            self.control.request_cancel()
            self._enroll_thread.join(60)
        self._continuous = False
        if self._monitor_alive:
            self.control.request_cancel()
            self._monitor_thread.join(30)
        if self._refresh_snapshot in self.session.step_listeners:
            self.session.step_listeners.remove(self._refresh_snapshot)  # 防重建后泄漏
        if self._on_motion_plan in self.session.motion_listeners:
            self.session.motion_listeners.remove(self._on_motion_plan)
        if self.logger and self._owns_logger:
            self.logger.close()
