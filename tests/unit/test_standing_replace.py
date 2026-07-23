"""常驻规则 append / atomic replace：属性断言 + 真实线程 barrier。"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from lingxi.agent.schemas import ActionType, ObjectQuery, StandingRule
from lingxi.dialogue.manager import DialogueManager, _looks_like_standing_replace
from lingxi.dialogue.manager import TaskGoal
from lingxi.execution.orchestrator import (
    Orchestrator,
    RobotState,
    apply_perception_decision,
)
from lingxi.agent.planner import Plan, PlanStep
from lingxi.skills.base import ControlHandle, SkillCancelled


def _rule(cat: str, target: str, desc: str = "") -> StandingRule:
    return StandingRule(
        action=ActionType.PLACE_IN,
        object_query=ObjectQuery(category=cat),
        target_id=target,
        description=desc or f"{cat}→{target}",
        zone={"x_min": -0.12, "x_max": 0.28, "y_min": -0.08, "y_max": 0.08},
    )


def _mock_session():
    session = MagicMock()
    session.control = ControlHandle()
    session.step_listeners = []
    session.world = MagicMock()
    session.world.snapshot.return_value = []
    session.world.grasped_id.return_value = None
    session.get_frame_generation.return_value = 1
    session.capture_frame = MagicMock()
    session.recording = False
    session.frames = []
    session.base_env = MagicMock()
    return session


def test_perception_decision_gates_by_model_and_refines_grasp_by_entity():
    goal = TaskGoal(ActionType.PLACE_IN, "part_padlock_01", "defect_bin_01")
    plan = Plan(
        goal=goal,
        steps=[
            PlanStep("pick", {"object_id": "part_padlock_01"}),
            PlanStep("place_in", {
                "object_id": "part_padlock_01", "target_id": "defect_bin_01"}),
        ],
        explanation="test",
        pickup_xy=(9.0, 9.0),
    )
    decision = {
        "frame_ts": 123.5,
        "perception_source": "model",
        "detected_position": [0.06, -0.01, 0.041],
        "gt_position": [0.03, 0.02, 0.04],
        "position_error_cm": 4.24,
    }

    apply_perception_decision(plan, decision)

    # 决策由模型检测门控；抓取几何用解析实体位姿精化（不再注入检测坐标）
    assert "target_position" not in plan.steps[0].args
    assert plan.steps[0].args["perception_source"] == "model"
    assert plan.pickup_xy == (0.03, 0.02)
    assert plan._perception_decision["position_error_cm"] == 4.24
    assert plan._perception_decision["detected_position"] == [0.06, -0.01, 0.041]


def test_detection_plan_failure_does_not_consume_standing_done(monkeypatch):
    """生成/失败阶段不消费实体，因此下一监控帧可对同一物理件重试。"""
    import lingxi.execution.orchestrator as orch_mod

    session = _mock_session()
    orch = Orchestrator(session, continuous=False, auto_start=False)
    orch._standing_rules = [_rule("padlock", "defect_bin_01")]
    decision = {
        "object_id": "part_padlock_01",
        "perception_source": "model",
        "detected_position": [0.05, 0.0, 0.04],
        "gt_position": [0.05, 0.01, 0.04],
    }
    snapshot = [{
        "id": "part_padlock_01",
        "category": "padlock",
        "affordances": ["pickable"],
        "attributes": {"shape": "padlock", "color": None},
        "state": {"position": [0.05, 0.0, 0.04], "inside": None,
                  "grasped": False},
    }]
    goal = TaskGoal(ActionType.PLACE_IN, "part_padlock_01", "defect_bin_01")
    monkeypatch.setattr(
        orch_mod, "make_plan",
        lambda *_: Plan(goal, [PlanStep("pick", {"object_id": "part_padlock_01"})],
                        "test", (0.05, 0.0)),
    )
    def decide(*_args, **_kwargs):
        return dict(decision)

    first = orch._match_standing_detection_rules(
        orch.standing_rules, set(), snapshot, orch._standing_generation, decide)
    second = orch._match_standing_detection_rules(
        orch.standing_rules, set(), snapshot, orch._standing_generation, decide)

    assert first is not None and second is not None
    assert orch._standing_done == set()


def test_looks_like_standing_replace_markers():
    assert _looks_like_standing_replace("别再抓挂锁，改把夹钳放进黄色盒子")
    assert not _looks_like_standing_replace("再加一条：挂锁也放进废料盒")
    assert not _looks_like_standing_replace("把挂锁都放进废料盒")


def test_replace_standing_clears_old_and_resets_done():
    session = _mock_session()
    orch = Orchestrator(session, continuous=False, auto_start=False)
    orch.control = session.control
    orch._monitor_thread = SimpleNamespace(is_alive=lambda: True)
    orch.state = RobotState.MONITORING
    orch._standing_rules = [_rule("padlock", "defect_bin_01", "挂锁→废料盒")]
    orch._standing_done = {"part_padlock_01"}
    orch._in_plan = False
    gen0 = orch._standing_generation

    new = [_rule("clamp", "good_bin_01", "夹钳→成品盒")]
    assert orch.replace_standing(new) is True
    assert orch._standing_generation == gen0 + 1
    assert len(orch.standing_rules) == 1
    assert orch.standing_rules[0].object_query.category == "clamp"
    assert orch._standing_done == set()


def test_replace_standing_cancels_in_flight_bumps_generation():
    session = _mock_session()
    orch = Orchestrator(session, continuous=True, auto_start=False)
    orch.control = session.control
    orch._monitor_thread = SimpleNamespace(is_alive=lambda: True)
    orch.state = RobotState.EXECUTING
    orch._standing_rules = [_rule("padlock", "defect_bin_01")]
    orch._in_plan = True
    gen0 = orch._standing_generation

    new = [_rule("clamp", "good_bin_01")]
    assert orch.replace_standing(new) is True
    assert orch._standing_generation == gen0 + 1
    assert orch._cancel_reason == "replace"
    assert session.control._cancel.is_set()
    assert orch.standing_rules[0].object_query.category == "clamp"


def test_replace_standing_rejects_while_one_shot_plan_owns_env():
    """无监控线程的一次性任务执行中不得改 state、reset 或启动第二线程。"""
    session = _mock_session()
    orch = Orchestrator(session, continuous=False, auto_start=False)
    orch.control = session.control
    orch.state = RobotState.EXECUTING
    orch._in_plan = False
    orch._standing_rules = [_rule("padlock", "defect_bin_01")]
    orch._standing_done = {"part_padlock_01"}
    gen0 = orch._standing_generation
    old_rules = orch.standing_rules
    orch.control.reset = MagicMock(wraps=orch.control.reset)
    orch._start_monitor = MagicMock(wraps=orch._start_monitor)

    assert orch.replace_standing([_rule("clamp", "good_bin_01")]) is False
    assert orch.state == RobotState.EXECUTING
    assert orch._standing_generation == gen0
    assert orch.standing_rules == old_rules
    assert orch._standing_done == {"part_padlock_01"}
    orch.control.reset.assert_not_called()
    orch._start_monitor.assert_not_called()


def test_start_standing_append_keeps_other_category():
    session = _mock_session()
    orch = Orchestrator(session, continuous=False, auto_start=False)
    orch.control = session.control
    orch._monitor_thread = SimpleNamespace(is_alive=lambda: True)
    orch.state = RobotState.MONITORING
    orch._standing_rules = [_rule("padlock", "defect_bin_01")]
    gen0 = orch._standing_generation

    assert orch.start_standing(_rule("clamp", "good_bin_01")) is True
    cats = {r.object_query.category for r in orch.standing_rules}
    assert cats == {"padlock", "clamp"}
    # append 不得增代替换整表
    assert orch._standing_generation == gen0


def test_double_replace_keeps_last():
    session = _mock_session()
    orch = Orchestrator(session, continuous=True, auto_start=False)
    orch.control = session.control
    orch._monitor_thread = SimpleNamespace(is_alive=lambda: True)
    orch.state = RobotState.MONITORING
    orch.replace_standing([_rule("padlock", "defect_bin_01", "r1")])
    orch.replace_standing([_rule("clamp", "good_bin_01", "r2")])
    assert len(orch.standing_rules) == 1
    assert orch.standing_rules[0].description == "r2"
    assert orch._standing_done == set()


def test_user_cancel_clears_and_bumps_generation():
    session = _mock_session()
    orch = Orchestrator(session, continuous=True, auto_start=False)
    orch.control = session.control
    orch._monitor_thread = SimpleNamespace(is_alive=lambda: True)
    orch.state = RobotState.MONITORING
    orch._standing_rules = [_rule("padlock", "defect_bin_01")]
    gen0 = orch._standing_generation
    assert orch.cancel() is True
    assert orch._standing_generation == gen0 + 1
    assert orch.standing_rules == []
    assert orch._cancel_reason == "user"


def test_toctou_replace_between_match_and_accept_never_executes():
    """卡在 match-commit 与 accept 之间 replace → 旧 plan 丢弃，_execute_plan 从不调用。"""
    session = _mock_session()
    events = []
    orch = Orchestrator(
        session, continuous=True, auto_start=False,
        on_event=lambda e: events.append(e))
    orch.control = session.control
    orch._standing_rules = [_rule("padlock", "defect_bin_01", "old")]
    orch.state = RobotState.MONITORING

    matched = threading.Event()
    allow_accept = threading.Event()
    execute_calls: list = []

    from lingxi.agent.planner import Plan
    from lingxi.dialogue.manager import TaskGoal

    stale_plan = Plan(
        goal=TaskGoal(ActionType.PLACE_IN, "part_padlock_01", "defect_bin_01"),
        steps=[], explanation="stale")
    stale_plan._standing_gen = orch._standing_generation
    stale_plan._standing_say = "发现挂锁，开始处理。"
    match_once = {"done": False}

    def fake_match():
        if match_once["done"]:
            return None
        match_once["done"] = True
        return stale_plan

    def barrier(plan):
        if plan is None:
            return None
        matched.set()
        assert allow_accept.wait(5.0), "timed out in pre-accept barrier"
        return plan

    def fake_execute(plan):
        execute_calls.append(plan)
        return "plan_done"

    orch._match_standing_rules = fake_match  # type: ignore[method-assign]
    orch._pre_accept_standing_plan = barrier  # type: ignore[method-assign]
    orch._execute_plan = fake_execute  # type: ignore[method-assign]
    session.settle = lambda t=8: time.sleep(0.01)

    th = threading.Thread(target=orch._standing_loop, daemon=True)
    orch._monitor_thread = th
    th.start()
    assert matched.wait(5.0), "never reached pre-accept barrier"
    assert orch.replace_standing([_rule("clamp", "good_bin_01", "new")]) is True
    allow_accept.set()

    deadline = time.time() + 3.0
    while time.time() < deadline:
        if orch.standing_rules and orch.standing_rules[0].object_query.category == "clamp":
            if not orch._in_plan:
                break
        time.sleep(0.02)

    assert execute_calls == [], "stale plan must not reach _execute_plan"
    assert not any(getattr(e, "message", "") == "发现挂锁，开始处理。" for e in events)
    assert [r.object_query.category for r in orch.standing_rules] == ["clamp"]

    orch._continuous = False
    with orch._lock:
        orch._standing_rules = []
    session.control.request_cancel()
    th.join(3.0)


def test_non_continuous_replace_keeps_new_rules_after_cancel():
    """continuous=False：replace 后旧 plan 取消，不得 finally 清掉新规则。"""
    session = _mock_session()
    orch = Orchestrator(session, continuous=False, auto_start=False)
    orch.control = session.control
    orch._standing_rules = [_rule("padlock", "defect_bin_01", "old")]
    orch.state = RobotState.MONITORING

    entered = threading.Event()
    allow_finish = threading.Event()

    def fake_execute(plan):
        entered.set()
        assert allow_finish.wait(5.0)
        try:
            session.control.checkpoint()
        except SkillCancelled:
            pass
        return "plan_cancelled"

    orch._execute_plan = fake_execute  # type: ignore[method-assign]
    orch._match_standing_rules = lambda: None  # type: ignore[method-assign]
    session.settle = lambda t=8: time.sleep(0.01)

    from lingxi.agent.planner import Plan
    from lingxi.dialogue.manager import TaskGoal

    dummy = Plan(
        goal=TaskGoal(ActionType.PLACE_IN, "part_padlock_01", "defect_bin_01"),
        steps=[], explanation="dummy")
    with orch._lock:
        orch._queue.append(dummy)

    th = threading.Thread(target=orch._standing_loop, daemon=True)
    orch._monitor_thread = th
    th.start()
    assert entered.wait(5.0)
    assert orch.replace_standing([_rule("clamp", "good_bin_01", "new")]) is True
    allow_finish.set()

    deadline = time.time() + 5.0
    while time.time() < deadline:
        rules = orch.standing_rules
        if (len(rules) == 1 and rules[0].object_query.category == "clamp"
                and th.is_alive() and not orch._in_plan):
            break
        time.sleep(0.02)
    else:
        raise AssertionError(
            f"non-continuous replace lost rules: "
            f"{[r.description for r in orch.standing_rules]} alive={th.is_alive()}")

    assert [r.object_query.category for r in orch.standing_rules] == ["clamp"]
    with orch._lock:
        orch._standing_rules = []
    session.control.request_cancel()
    th.join(3.0)


def test_thread_replace_during_inflight_keeps_new_rules_and_resets_done():
    """旧计划已进入执行 → replace → 旧取消收尾 → 新规则唯一且 done 复位。"""
    session = _mock_session()
    orch = Orchestrator(session, continuous=True, auto_start=False)
    orch.control = session.control
    orch._standing_rules = [_rule("padlock", "defect_bin_01", "old")]
    orch._standing_done = {"part_padlock_01"}
    orch.state = RobotState.MONITORING

    entered = threading.Event()
    allow_finish = threading.Event()
    finished = threading.Event()

    def fake_execute(plan):
        with orch._lock:
            orch._in_plan = True
            orch._plan_standing_gen = orch._standing_generation
        entered.set()
        # 等到主线程 replace 后再以取消收尾
        assert allow_finish.wait(5.0), "timed out waiting allow_finish"
        # 模拟技能看到 cancel
        try:
            session.control.checkpoint()
        except SkillCancelled:
            pass
        return "plan_cancelled"

    orch._execute_plan = fake_execute  # type: ignore[method-assign]
    orch._match_standing_rules = lambda: None  # type: ignore[method-assign]

    # 直接塞队列，让 standing_loop 取到
    from lingxi.agent.planner import Plan
    from lingxi.dialogue.manager import TaskGoal

    dummy = Plan(
        goal=TaskGoal(ActionType.PLACE_IN, "part_padlock_01", "defect_bin_01"),
        steps=[], explanation="dummy")
    with orch._lock:
        orch._queue.append(dummy)

    def settle_ok(t=8):
        time.sleep(0.01)

    session.settle = settle_ok

    def run():
        try:
            orch._standing_loop()
        finally:
            finished.set()

    th = threading.Thread(target=run, daemon=True)
    orch._monitor_thread = th
    th.start()
    assert entered.wait(5.0), "monitor never entered execute"
    new = [_rule("clamp", "good_bin_01", "new")]
    assert orch.replace_standing(new) is True
    allow_finish.set()
    # 等收尾处理完（规则应仍为 new）
    deadline = time.time() + 5.0
    while time.time() < deadline:
        rules = orch.standing_rules
        if (len(rules) == 1 and rules[0].object_query.category == "clamp"
                and orch._standing_done == set() and not orch._in_plan):
            break
        time.sleep(0.02)
    else:
        raise AssertionError(
            f"post-replace state bad rules={[r.description for r in orch.standing_rules]} "
            f"done={orch._standing_done} in_plan={orch._in_plan}")

    # 停监控线程
    orch._continuous = False
    with orch._lock:
        orch._standing_rules = []
    session.control.request_cancel()
    th.join(3.0)


def test_thread_plan_done_then_stale_cancel_on_settle_keeps_new_rules():
    """旧 plan 刚完成 → cancel 落到 idle settle → 不得清掉 replace 后的新规则。"""
    session = _mock_session()
    orch = Orchestrator(session, continuous=True, auto_start=False)
    orch.control = session.control
    orch._standing_rules = [_rule("padlock", "defect_bin_01", "old")]
    orch.state = RobotState.MONITORING

    entered = threading.Event()
    allow_finish = threading.Event()
    settle_hits = {"n": 0}

    def fake_execute(plan):
        with orch._lock:
            orch._in_plan = True
            orch._plan_standing_gen = orch._standing_generation
        entered.set()
        assert allow_finish.wait(5.0)
        # 计划“成功完成”，cancel 标志可能仍在（replace 已请求）
        return "plan_done"

    def settle_may_cancel(t=8):
        settle_hits["n"] += 1
        if session.control._cancel.is_set():
            raise SkillCancelled()
        time.sleep(0.01)

    orch._execute_plan = fake_execute  # type: ignore[method-assign]
    orch._match_standing_rules = lambda: None  # type: ignore[method-assign]
    session.settle = settle_may_cancel

    from lingxi.agent.planner import Plan
    from lingxi.dialogue.manager import TaskGoal

    dummy = Plan(
        goal=TaskGoal(ActionType.PLACE_IN, "part_padlock_01", "defect_bin_01"),
        steps=[], explanation="dummy")
    with orch._lock:
        orch._queue.append(dummy)

    th = threading.Thread(target=orch._standing_loop, daemon=True)
    orch._monitor_thread = th
    th.start()
    assert entered.wait(5.0)
    assert orch.replace_standing([_rule("clamp", "good_bin_01", "new")]) is True
    allow_finish.set()

    deadline = time.time() + 5.0
    while time.time() < deadline:
        if settle_hits["n"] >= 1 and orch.standing_rules:
            cats = [r.object_query.category for r in orch.standing_rules]
            if cats == ["clamp"]:
                break
        time.sleep(0.02)
    else:
        raise AssertionError(
            f"expected clamp kept after settle-cancel; "
            f"rules={[r.description for r in orch.standing_rules]} "
            f"settle_hits={settle_hits['n']}")

    orch._continuous = False
    with orch._lock:
        orch._standing_rules = []
    session.control.request_cancel()
    th.join(3.0)


def test_dialogue_replace_flag_from_utterance():
    from lingxi.agent.schemas import UserIntent, IntentType, TaskSpec, TargetQuery
    from lingxi.scene.registry import SCENES

    dm = DialogueManager(scene=SCENES["conveyor"])
    intent = UserIntent(
        intent=IntentType.TASK,
        standing_mode="replace",
        tasks=[TaskSpec(
            action=ActionType.PLACE_IN,
            object_query=ObjectQuery(category="clamp"),
            target_query=TargetQuery(color="yellow"),
            standing=True, all_matching=True,
        )],
    )
    snap = [
        {"id": "good_bin_01", "category": "bin", "affordances": ["container"],
         "attributes": {"color": "yellow", "shape": "box", "position_hint": "right"},
         "state": {"position": [-0.28, 0.48, 0.0], "grasped": False, "inside": None}},
        {"id": "defect_bin_01", "category": "bin", "affordances": ["container"],
         "attributes": {"color": "gray", "shape": "box", "position_hint": "left"},
         "state": {"position": [-0.28, -0.48, 0.0], "grasped": False, "inside": None}},
    ]
    turn = dm._start_standing(intent.tasks, snap, user_text="别再抓挂锁改把夹钳放黄盒",
                              standing_mode=intent.standing_mode)
    assert turn.standing_replace is True
    assert turn.standing_rules[0].target_id == "good_bin_01"
    assert turn.standing_rules[0].object_query.category == "clamp"


def test_dialogue_append_default():
    from lingxi.agent.schemas import TaskSpec, TargetQuery
    from lingxi.scene.registry import SCENES

    dm = DialogueManager(scene=SCENES["conveyor"])
    tasks = [TaskSpec(
        action=ActionType.PLACE_IN,
        object_query=ObjectQuery(category="padlock"),
        target_query=TargetQuery(position_hint="left"),
        standing=True, all_matching=True,
    )]
    snap = [
        {"id": "defect_bin_01", "category": "bin", "affordances": ["container"],
         "attributes": {"color": "gray", "shape": "box", "position_hint": "left"},
         "state": {"position": [-0.28, -0.48, 0.0], "grasped": False, "inside": None}},
        {"id": "good_bin_01", "category": "bin", "affordances": ["container"],
         "attributes": {"color": "yellow", "shape": "box", "position_hint": "right"},
         "state": {"position": [-0.28, 0.48, 0.0], "grasped": False, "inside": None}},
    ]
    turn = dm._start_standing(tasks, snap, user_text="再加一条：挂锁放废料盒",
                              standing_mode="append")
    assert turn.standing_replace is False
