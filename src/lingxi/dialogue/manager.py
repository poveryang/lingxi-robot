"""对话管理器：阶段 C 的交互状态机（不含执行；阶段 D 接入执行器）。

状态：
  IDLE                  等待新任务
  WAITING_CLARIFICATION 已发出澄清问题，等用户回答
  READY_TO_EXECUTE      意图完全解析，产出结构化任务目标（阶段 D 消费）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from lingxi.agent.parser import IntentParser
from lingxi.agent.schemas import ActionType, IntentType, ObjectQuery, TargetQuery, UserIntent
from lingxi.dialogue.resolver import (
    Resolution,
    ResolutionStatus,
    describe,
    resolve_object,
    resolve_target,
)


class DialogueState(str, Enum):
    IDLE = "idle"
    WAITING_CLARIFICATION = "waiting_clarification"
    READY_TO_EXECUTE = "ready_to_execute"


@dataclass
class TaskGoal:
    """完全解析后的结构化任务目标（阶段 D 的规划输入）。"""
    action: ActionType
    object_id: str
    target_id: Optional[str] = None


@dataclass
class DialogueTurn:
    """一轮交互的输出。"""
    reply: str
    state: DialogueState
    goal: Optional[TaskGoal] = None
    control: Optional[str] = None
    patch_target_id: Optional[str] = None  # control=modify 时解析出的新目标容器


@dataclass
class _PendingTask:
    action: ActionType
    object_query: ObjectQuery
    target_query: Optional[TargetQuery]
    object_id: Optional[str] = None
    target_id: Optional[str] = None
    clarify_question: str = ""
    candidates: list = field(default_factory=list)


class DialogueManager:
    def __init__(self, parser: IntentParser | None = None):
        self.parser = parser or IntentParser()
        self.state = DialogueState.IDLE
        self._pending: Optional[_PendingTask] = None

    def handle(self, user_text: str, snapshot: list[dict]) -> DialogueTurn:
        awaiting = (self._pending.clarify_question
                    if self.state == DialogueState.WAITING_CLARIFICATION and self._pending
                    else None)
        intent = self.parser.parse(user_text, snapshot, awaiting_clarification=awaiting)

        if intent.intent == IntentType.CONTROL and intent.control:
            patch_id = None
            if intent.control.value == "modify" and intent.target_query:
                res = resolve_target(intent.target_query, snapshot)
                if res.status != ResolutionStatus.RESOLVED:
                    return DialogueTurn(
                        reply="你想改放到哪个盒子？左边的灰色盒子还是右边的黄色盒子？",
                        state=self.state)
                patch_id = res.matched_id
            return DialogueTurn(reply=f"收到，{self._control_ack(intent)}",
                                state=self.state, control=intent.control.value,
                                patch_target_id=patch_id)
        if intent.intent in (IntentType.CHITCHAT, IntentType.UNSUPPORTED):
            return DialogueTurn(reply=intent.reply_text or "好的。", state=self.state)
        if intent.intent == IntentType.CLARIFY_ANSWER and self._pending:
            return self._continue_pending(intent, snapshot)
        if intent.intent == IntentType.TASK:
            return self._start_task(intent, snapshot)
        return DialogueTurn(reply="我没太理解，你可以说：把红色方块放进左边盒子。", state=self.state)

    # ---------------- 任务解析流程 ----------------
    def _start_task(self, intent: UserIntent, snapshot: list[dict]) -> DialogueTurn:
        if not intent.action or not intent.object_query:
            return DialogueTurn(reply="你想让我抓取哪个物体？", state=self.state)
        self._pending = _PendingTask(
            action=intent.action,
            object_query=intent.object_query,
            target_query=intent.target_query,
        )
        return self._resolve_pending(snapshot)

    def _continue_pending(self, intent: UserIntent, snapshot: list[dict]) -> DialogueTurn:
        assert self._pending is not None
        if intent.object_query and self._pending.object_id is None:
            merged = self._pending.object_query.model_copy(
                update={k: v for k, v in intent.object_query.model_dump().items() if v})
            self._pending.object_query = merged
        elif intent.target_query and self._pending.target_id is None:
            self._pending.target_query = intent.target_query
        return self._resolve_pending(snapshot)

    def _resolve_pending(self, snapshot: list[dict]) -> DialogueTurn:
        p = self._pending
        assert p is not None

        if p.object_id is None:
            res = resolve_object(p.object_query, snapshot)
            turn = self._apply_resolution(res, kind="object")
            if turn:
                return turn
            p.object_id = res.matched_id

        if p.action == ActionType.PLACE_IN:
            if p.target_query is None:
                p.clarify_question = "你希望我放进哪个盒子？左边的灰色盒子还是右边的黄色盒子？"
                self.state = DialogueState.WAITING_CLARIFICATION
                return DialogueTurn(reply=p.clarify_question, state=self.state)
            if p.target_id is None:
                res = resolve_target(p.target_query, snapshot)
                turn = self._apply_resolution(res, kind="target")
                if turn:
                    return turn
                p.target_id = res.matched_id

        goal = TaskGoal(action=p.action, object_id=p.object_id, target_id=p.target_id)
        self.state = DialogueState.READY_TO_EXECUTE
        self._pending = None
        plan_desc = (f"我将抓取{describe(goal.object_id)}"
                     + (f"，并把它放入{describe(goal.target_id)}" if goal.target_id else ""))
        return DialogueTurn(reply=f"好的。{plan_desc}。", state=self.state, goal=goal)

    def _apply_resolution(self, res: Resolution, kind: str) -> Optional[DialogueTurn]:
        """NOT_FOUND / AMBIGUOUS 时生成回复并停在等待状态；RESOLVED 返回 None 继续。"""
        p = self._pending
        if res.status == ResolutionStatus.RESOLVED:
            return None
        if res.status == ResolutionStatus.NOT_FOUND:
            self.state = DialogueState.IDLE
            self._pending = None
            what = "符合描述的物体" if kind == "object" else "符合描述的容器"
            return DialogueTurn(reply=f"我在桌面上没有找到{what}。", state=self.state)
        names = "和".join(describe(c) for c in res.candidates)
        p.clarify_question = f"我看到了{names}。你希望我{'移动哪一个' if kind == 'object' else '放进哪一个'}？"
        self.state = DialogueState.WAITING_CLARIFICATION
        return DialogueTurn(reply=p.clarify_question, state=self.state)

    def _control_ack(self, intent: UserIntent) -> str:
        return {"pause": "先暂停当前动作。", "resume": "继续执行。",
                "cancel": "取消当前任务。", "modify": "按新的要求调整。"}[intent.control.value]

    def reset(self):
        self.state = DialogueState.IDLE
        self._pending = None
