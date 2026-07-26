"""对话管理器：任务队列版交互状态机。

支持：
- 复合指令（一句话多个子任务，按顺序解析成 TaskGoal 列表）；
- "所有/全部"展开（all_matching）与澄清时"都要"（select_all）；
- 歧义逐个澄清：队列中前面的任务先问，已解析的任务先交付执行；
- OVD-01-A：客座魔方 NOT_FOUND → 事件 YOLOE → 最多三次 yes/no 确认 →
  绑定预加载 rubiks_01；再问是否学习（仅待采集，不伪称已训练）。

状态：
  IDLE / WAITING_CLARIFICATION / READY_TO_EXECUTE /
  WAITING_OVD_CONFIRM / WAITING_LEARN_CONFIRM
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional

from lingxi.agent.parser import IntentParser
from lingxi.agent.schemas import (
    ActionType,
    ControlType,
    IntentType,
    ObjectQuery,
    TargetQuery,
    UserIntent,
)
from lingxi.scene.catalog import is_ng
from lingxi.scene.catalog import is_ng as catalog_is_ng
from lingxi.dialogue.resolver import (
    Resolution,
    ResolutionStatus,
    describe,
    resolve_object,
    resolve_reference,
    resolve_target,
)
from lingxi.dialogue.target_guard import (
    sanitize_target_query,
    target_clarify_question,
)
from lingxi.perception.ovd import (
    OVDCandidate,
    confirm_question,
    is_guest_object_query,
    learning_ack_declined,
    learning_ack_requested,
    learning_question,
    parse_yes_no,
)

# 澄清时用户说"都要/都移…"的关键词（不依赖 LLM 是否正确置 select_all）
_SELECT_ALL_MARKERS = ("都移", "都要", "两个都", "全都", "全部都", "所有都", "都放过去", "都过去")
def _looks_like_select_all(text: str) -> bool:
    t = text.strip().replace(" ", "").replace("　", "")
    return any(m in t for m in _SELECT_ALL_MARKERS)


_SINGLE_PRONOUNS = ("它", "这个", "那个")
_PLURAL_PRONOUNS = ("它们", "这些", "那些", "这两个", "那两个")


def _looks_like_standing_replace(text: str) -> bool:
    t = text.strip().replace(" ", "").replace("　", "")
    if "再加" in t or "另外" in t or "还有" in t:
        return False
    has_stopish = any(m in t for m in ("别再", "不要再", "停止抓", "别抓", "停掉", "不再"))
    has_new = any(m in t for m in ("改把", "改成", "换成", "改为"))
    return has_stopish and has_new


def _looks_like_explicit_task(text: str) -> bool:
    """完整动作句不能被旧澄清状态吞掉；短名词/方位回答仍按澄清处理。"""
    t = text.strip().replace(" ", "").replace("　", "")
    return any(marker in t for marker in (
        "放到", "放进", "放入", "拿起来", "拿起", "抓取", "抓起来",
        "移到", "移动到", "搬到", "叠到", "放回", "捡起来", "质检", "检查",
    ))


# INTERRUPT-01：打断口令确定性映射到 control=cancel（不经 LLM）
CANCEL_ACK = "已暂停，等你下一句。"
_CANCEL_EXACT = frozenset({
    "停", "停下", "停下吧", "停止", "取消", "取消吧", "算了",
    "等一下", "等下", "稍等", "稍等一下",
    "先别动", "别动", "别做了", "不用做了", "不要做了",
    "结束", "全部停止", "停止分拣", "停止任务", "取消任务",
})


def _normalize_utterance(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]", "", (text or "").strip().lower())


def _canonicalize_parse_text(text: str) -> str:
    """解析前同义归一：保留用户原话，仅提升旧口语兼容性。"""
    normalized = text or ""
    return normalized.replace("易碎盘", "盘子")


def _looks_like_cancel(text: str) -> bool:
    """停/停止/等一下/取消/先别动等同义短句 → cancel；不吞 stop_rule / 换规则。"""
    t = _normalize_utterance(text)
    if not t:
        return False
    if _looks_like_standing_replace(text):
        return False
    # 指明类别的停规则：停止抓挂锁 / 别再抓X …
    if re.search(r"(停止抓|别再抓|不要再抓|别抓|停掉).+", t):
        return False
    if t in _CANCEL_EXACT:
        return True
    # 「取消刚才的任务」等：含取消且无新动作
    if "取消" in t and not _looks_like_explicit_task(text):
        return True
    if any(m in t for m in ("全部停止", "停止分拣", "先别动", "等一下", "等下", "稍等")):
        return not _looks_like_explicit_task(text)
    return False


def _parse_learning_yes_no(text: str) -> str | None:
    """学习确认专用口令；不污染 OVD 候选位置的是/否确认。"""
    t = (text or "").strip().lower().replace(" ", "").replace("　", "")
    no_markers = ("不学习", "先不学", "不用学习", "不要学习", "不记住", "先不记",
                  "不用了", "算了", "先这样", "暂时不", "下次再学")
    if any(m in t for m in no_markers):
        return "no"
    yes_markers = ("学习", "开始学习", "要学习", "学一下", "学吧", "记住", "记下来",
                   "记住它", "要记住", "可以学", "那就学")
    if any(m in t for m in yes_markers):
        return "yes"
    return parse_yes_no(text)


class DialogueState(str, Enum):
    IDLE = "idle"
    WAITING_CLARIFICATION = "waiting_clarification"
    READY_TO_EXECUTE = "ready_to_execute"
    WAITING_OVD_CONFIRM = "waiting_ovd_confirm"
    WAITING_LEARN_CONFIRM = "waiting_learn_confirm"


# 桌面单 guest 演示绑定：确认后只绑预加载 actor（非通用 data association）
GUEST_BIND_ID = "rubiks_01"


@dataclass
class TaskGoal:
    """完全解析后的结构化任务目标（计划器输入）。"""
    action: ActionType
    object_id: str
    target_id: Optional[str] = None


@dataclass
class InteractionState:
    """对话侧只读交互状态：手持来自执行侧快照，recent 仅作指代上下文。"""

    held_object: str | None = None
    recent_entities: list[str] = field(default_factory=list)


@dataclass
class ReferenceResolution:
    """代词确定性消解结果。"""

    pronoun: str
    object_id: str | None
    source: Literal["held", "recent_entity", "none"]


@dataclass
class PreconditionCheck:
    """动作前置条件检查结果（确定性）。"""

    ok: bool
    reason: Literal["", "already_holding", "empty_hand"]
    suggestion: str


@dataclass
class DialogueTurn:
    """一轮交互的输出。goals 可能包含多个已解析任务（按执行顺序）。"""
    reply: str
    state: DialogueState
    goals: list[TaskGoal] = field(default_factory=list)
    control: Optional[str] = None
    patch_target_id: Optional[str] = None
    standing_rules: list = field(default_factory=list)  # StandingRule 列表（可一句话多条）
    standing_replace: bool = False  # True=原子替换整套规则；False=append
    rule_query: Optional[object] = None     # ObjectQuery：control=stop_rule 时指明停哪一类
    need_ovd: bool = False  # UI：在所有者线程事件触发一次已预热 YOLOE
    ovd_ui: Optional[dict] = None  # UI 只读：OVD/未学会、相对位置、学习状态
    references: list[ReferenceResolution] = field(default_factory=list)
    precondition: Optional[PreconditionCheck] = None

    @property
    def standing_rule(self):
        return self.standing_rules[0] if self.standing_rules else None

    @property
    def goal(self) -> Optional[TaskGoal]:
        return self.goals[0] if self.goals else None


@dataclass
class _PendingTask:
    action: ActionType
    object_query: ObjectQuery
    target_query: Optional[TargetQuery]
    reference_query: Optional[ObjectQuery] = None   # place_on / place_next_to 的参照物
    all_matching: bool = False
    object_id: Optional[str] = None
    target_id: Optional[str] = None
    candidates: list = field(default_factory=list)
    clarify_kind: str = ""       # "object" | "target" | "reference"
    pronoun: str = ""
    contains_plural_pronoun: bool = False


class DialogueManager:
    HISTORY_TURNS = 10  # 滚动对话窗口（指代消解用），user+assistant 共 10 条
    RECENT_ENTITY_LIMIT = 5

    def __init__(self, parser: IntentParser | None = None, logger=None, scene=None):
        self.parser = parser or IntentParser()
        self.state = DialogueState.IDLE
        self._queue: list[_PendingTask] = []
        self._last_question: str = ""
        self.logger = logger  # JsonlLogger | None
        self.scene = scene    # SceneSpec | None：场景说明注入 prompt、常驻指令门限
        # 当前生效的常驻规则描述（UI 每轮喂入）：注入解析上下文，
        # "交换/调整规则去向"这类指令必须知道现有规则才有语义
        self.standing_desc: list[str] = []
        self.robot_busy: bool = False   # UI 每轮喂入：是否有执行中任务（modify 门限）
        from collections import deque
        self.history = deque(maxlen=self.HISTORY_TURNS)
        self.interaction_state = InteractionState()
        # ---- OVD 确认状态（拒绝/超时/reset/切场景必须 clear_ovd）----
        self._ovd_candidates: list[OVDCandidate] = []
        self._ovd_index: int = 0
        self._ovd_pending: Optional[_PendingTask] = None
        self.confirmed_guest_id: Optional[str] = None
        self.confirmed_guest_position: Optional[list[float]] = None
        self.learning_requested: bool = False
        self.enroll_display_name: Optional[str] = None
        self.enroll_slug: Optional[str] = None
        self._ovd_relative: str = ""
        self._ovd_conflict: str = ""
        self._ovd_conflict_definite: bool = False
        self._deferred_goals: list[TaskGoal] = []
        self._turn_user_text: str = ""

    def handle(self, user_text: str, snapshot: list[dict]) -> DialogueTurn:
        import time as _time

        t0 = _time.time()
        state_before = self.state.value
        self._turn_user_text = user_text or ""
        turn = self._handle(user_text, snapshot)
        # 对话历史跨任务保留（reset 不清除），是"也/另一个/最后一个"指代消解的依据
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": turn.reply})
        if self.logger:
            self.logger.log(
                "dialogue", "turn",
                user_text=user_text, state_before=state_before,
                state_after=self.state.value, reply=turn.reply,
                goals=[(g.action.value, g.object_id, g.target_id) for g in turn.goals],
                control=turn.control, patch_target=turn.patch_target_id,
                pending_queue=len(self._queue),
                clarify_kind=(self._queue[0].clarify_kind if self._queue else ""),
                queue=[{
                    "action": p.action.value,
                    "object_query": p.object_query.model_dump(exclude_none=True),
                    "target_query": (p.target_query.model_dump(exclude_none=True)
                                     if p.target_query else None),
                    "reference_query": (p.reference_query.model_dump(exclude_none=True)
                                        if p.reference_query else None),
                    "object_id": p.object_id,
                    "target_id": p.target_id,
                    "clarify_kind": p.clarify_kind,
                } for p in self._queue],
                latency_ms=int((_time.time() - t0) * 1000),
            )
        return turn

    def amend_last_reply(self, final_text: str):
        """UI 层改写了最终回复（如规划拒绝替换了"好的我将…"）时，同步进对话历史——
        否则 LLM 看不到拒绝理由和替代建议，后续"那就放旁边吧"无从消解。"""
        if self.history and self.history[-1]["role"] == "assistant":
            self.history[-1]["content"] = final_text

    def _sync_interaction_state(self, snapshot: list[dict]) -> None:
        held = next((e["id"] for e in snapshot if e["state"].get("grasped")), None)
        self.interaction_state.held_object = held

    def _remember_entity(self, object_id: str | None) -> None:
        if not object_id:
            return
        recent = [x for x in self.interaction_state.recent_entities if x != object_id]
        recent.insert(0, object_id)
        self.interaction_state.recent_entities = recent[: self.RECENT_ENTITY_LIMIT]

    def _remember_mentions(self, user_text: str, snapshot: list[dict]) -> None:
        category_map = {
            "苹果": "apple",
            "香蕉": "banana",
            "罐头": "can",
            "果冻盒": "box",
            "易碎盘": "plate",
            "盘子": "plate",
            "魔方": "cube",
            "挂锁": "padlock",
            "泡棉块": "foam_brick",
            "夹钳": "clamp",
        }
        for phrase, category in category_map.items():
            if phrase not in user_text:
                continue
            res = resolve_object(ObjectQuery(category=category), snapshot, prefer_grasped=True)
            if res.status == ResolutionStatus.RESOLVED:
                self._remember_entity(res.matched_id)

    @staticmethod
    def _detect_pronouns(user_text: str) -> tuple[str, bool]:
        pronoun = next((p for p in _SINGLE_PRONOUNS if p in user_text), "")
        plural = any(p in user_text for p in _PLURAL_PRONOUNS)
        return pronoun, plural

    @staticmethod
    def _is_under_specified_object_query(query: ObjectQuery) -> bool:
        return (query.object_id is None
                and query.color is None
                and query.shape is None
                and query.category is None
                and query.on_table is None)

    @staticmethod
    def _infer_object_query_from_text(user_text: str) -> ObjectQuery | None:
        mapping = (
            ("果冻盒", "box"),
            ("苹果", "apple"),
            ("香蕉", "banana"),
            ("罐头", "can"),
            ("易碎盘", "plate"),
            ("盘子", "plate"),
            ("挂锁", "padlock"),
            ("泡棉块", "foam_brick"),
            ("夹钳", "clamp"),
            ("魔方", "cube"),
        )
        for phrase, category in mapping:
            if phrase in user_text:
                return ObjectQuery(category=category)
        return None

    def _resolve_pronoun_reference(
        self,
        pronoun: str,
        *,
        prefer_held: bool,
    ) -> ReferenceResolution:
        held = self.interaction_state.held_object
        recent = self.interaction_state.recent_entities
        if prefer_held and held:
            return ReferenceResolution(pronoun=pronoun, object_id=held, source="held")
        if recent:
            src = "held" if held and recent[0] == held else "recent_entity"
            return ReferenceResolution(pronoun=pronoun, object_id=recent[0], source=src)
        if held:
            return ReferenceResolution(pronoun=pronoun, object_id=held, source="held")
        return ReferenceResolution(pronoun=pronoun, object_id=None, source="none")

    def _check_pick_precondition(self) -> PreconditionCheck:
        held = self.interaction_state.held_object
        if held:
            return PreconditionCheck(
                ok=False,
                reason="already_holding",
                suggestion=f"手里还拿着{describe(held)}，要先放下吗？",
            )
        return PreconditionCheck(ok=True, reason="", suggestion="")

    @staticmethod
    def _make_empty_hand_check() -> PreconditionCheck:
        return PreconditionCheck(
            ok=False,
            reason="empty_hand",
            suggestion="现在手里没有东西，你指的是哪个？",
        )

    def _handle(self, user_text: str, snapshot: list[dict]) -> DialogueTurn:
        from lingxi.agent.llm_client import LLMCacheMiss
        from lingxi.agent.parser import ParseError

        # 执行侧快照是手持状态权威来源：每轮先同步。
        self._sync_interaction_state(snapshot)

        # INTERRUPT-01：取消口令优先于澄清 / OVD / 学习确认 / LLM
        if _looks_like_cancel(user_text):
            self.clear_ovd()
            return self._handle_control(
                UserIntent(intent=IntentType.CONTROL, control=ControlType.CANCEL),
                snapshot,
            )

        # OVD yes/no：优先确定性关键词，避免 LLM 覆盖确认门
        if self.state in (DialogueState.WAITING_OVD_CONFIRM,
                         DialogueState.WAITING_LEARN_CONFIRM):
            yn = (_parse_learning_yes_no(user_text)
                  if self.state == DialogueState.WAITING_LEARN_CONFIRM
                  else parse_yes_no(user_text))
            if yn is not None:
                if self.state == DialogueState.WAITING_OVD_CONFIRM:
                    return self._handle_ovd_yes_no(yn, snapshot)
                return self._handle_learn_yes_no(yn, snapshot)

        awaiting = (self._last_question
                    if self.state in (DialogueState.WAITING_CLARIFICATION,
                                    DialogueState.WAITING_OVD_CONFIRM,
                                    DialogueState.WAITING_LEARN_CONFIRM)
                    else None)
        parse_text = _canonicalize_parse_text(user_text)
        try:
            intent = self.parser.parse(parse_text, snapshot, awaiting_clarification=awaiting,
                                       history=list(self.history),
                                       scene_desc=self.scene.description if self.scene else None,
                                       standing_rules=self.standing_desc or None,
                                       robot_busy=self.robot_busy)
        except ParseError as e:
            if self.logger:
                self.logger.log("dialogue", "parse_error", user_text=user_text, error=str(e))
            return DialogueTurn(reply="抱歉，这句话我没有理解，能换一种说法吗？",
                                state=self.state, ovd_ui=self.ovd_ui_status())
        except LLMCacheMiss:
            return DialogueTurn(reply="（离线模式下没有这句话的缓存，请换用已彩排的话术）",
                                state=self.state, ovd_ui=self.ovd_ui_status())
        intent = self._coerce_clarification(user_text, intent, snapshot=snapshot)
        if self.logger:
            self.logger.log(
                "dialogue", "intent_normalized",
                user_text=user_text,
                state=self.state.value,
                clarify_kind=(self._queue[0].clarify_kind if self._queue else ""),
                intent=intent.model_dump(mode="json", exclude_none=True),
            )
        self._remember_mentions(user_text, snapshot)

        # 确认态中的模糊短句不应被 LLM 擅自改写成新任务。允许用户直接说完整新指令；
        # 其余情况用自然选项重问，不要求背固定“是/不是”口令。
        if (self.state in (DialogueState.WAITING_OVD_CONFIRM,
                           DialogueState.WAITING_LEARN_CONFIRM)
                and intent.intent not in (IntentType.CLARIFY_ANSWER, IntentType.CONTROL)
                and not _looks_like_explicit_task(user_text)):
            reply = (
                "我没听清。这个位置对吗，还是看下一个？"
                if self.state == DialogueState.WAITING_OVD_CONFIRM
                else "你想让我记住这个魔方，还是先不学？"
            )
            self._last_question = reply
            return DialogueTurn(reply=reply, state=self.state,
                                ovd_ui=self.ovd_ui_status())

        if intent.intent == IntentType.CONTROL and intent.control:
            # 取消/重置类控制清 OVD（切场景由 UI 调 clear_ovd）
            if intent.control.value in ("cancel",):
                self.clear_ovd()
            return self._handle_control(intent, snapshot)
        if intent.intent == IntentType.TEACH and intent.taught:
            return self._handle_teach(intent, snapshot)
        if intent.intent == IntentType.CORRECT:
            return self._handle_correct(intent, snapshot)
        if intent.intent in (IntentType.CHITCHAT, IntentType.UNSUPPORTED):
            reply = intent.reply_text or "好的。"
            if intent.intent == IntentType.UNSUPPORTED:
                reply = self._unsupported_reply(user_text, reply, snapshot)
            return DialogueTurn(reply=reply, state=self.state,
                                ovd_ui=self.ovd_ui_status())
        if (intent.intent == IntentType.CLARIFY_ANSWER
                and self.state == DialogueState.WAITING_OVD_CONFIRM):
            yn = parse_yes_no(user_text)
            if yn is None and intent.reply_text:
                yn = parse_yes_no(intent.reply_text)
            if yn is not None:
                return self._handle_ovd_yes_no(yn, snapshot)
        if (intent.intent == IntentType.CLARIFY_ANSWER
                and self.state == DialogueState.WAITING_LEARN_CONFIRM):
            yn = parse_yes_no(user_text)
            if yn is not None:
                return self._handle_learn_yes_no(yn, snapshot)
        if intent.intent == IntentType.CLARIFY_ANSWER and self._queue:
            self._apply_clarification(intent)
            return self._resolve_queue(snapshot)
        if intent.intent == IntentType.TASK:
            if not intent.tasks:
                return DialogueTurn(reply="你想让我抓取哪个物体？", state=self.state,
                                    ovd_ui=self.ovd_ui_status())
            standing = [t for t in intent.tasks if t.standing]
            if standing:
                return self._start_standing(standing, snapshot, user_text=user_text,
                                            standing_mode=intent.standing_mode)
            pronoun, plural = self._detect_pronouns(user_text)
            if intent.contains_pronoun and not pronoun:
                pronoun = "它"
            plural = bool(plural or intent.contains_plural_pronoun)
            tasks = self._coerce_action_words(user_text, intent.tasks)
            tasks = self._merge_pick_place(tasks)
            self._queue = [
                _PendingTask(action=t.action, object_query=t.object_query,
                             target_query=t.target_query,
                             reference_query=t.reference_query,
                             all_matching=t.all_matching,
                             pronoun=(pronoun if (
                                 t.action == ActionType.PLACE_ON_TABLE
                                 or self._is_under_specified_object_query(t.object_query)
                             ) else ""),
                             contains_plural_pronoun=plural)
                for t in tasks
            ]
            self._interleave_per_item_pipeline(user_text, snapshot)
            return self._resolve_queue(snapshot)
        return DialogueTurn(reply="我没太理解，你可以说：把苹果放进左边盒子。",
                            state=self.state, ovd_ui=self.ovd_ui_status())

    def ask_low_conf(self, position, snapshot: list[dict],
                     guessed_label: str | None = None) -> DialogueTurn:
        """感知层检出低置信时主动问询（相对空间锚定）。"""
        from lingxi.dialogue.spatial import low_conf_question

        reply = low_conf_question(position, snapshot, guessed_label=guessed_label)
        self.state = DialogueState.WAITING_CLARIFICATION
        self._last_question = reply
        return DialogueTurn(reply=reply, state=self.state)

    def _handle_correct(self, intent, snapshot: list[dict]) -> DialogueTurn:
        """用户纠错：记下对象与正确标签，提示可进入教学采集（O3 另接）。"""
        from lingxi.dialogue.spatial import correction_ack

        desc = "那个物体"
        if intent.object_query is not None:
            res = resolve_object(intent.object_query, snapshot)
            if res.status == ResolutionStatus.RESOLVED:
                desc = describe(res.matched_id)
            elif res.status == ResolutionStatus.AMBIGUOUS:
                names = "、".join(describe(c) for c in res.candidates[:3])
                return DialogueTurn(
                    reply=f"你说的是哪一个？我看到：{names}。",
                    state=self.state)
            elif res.status == ResolutionStatus.NOT_FOUND:
                return DialogueTurn(reply="我没找到你说的那个物体。", state=self.state)
        return DialogueTurn(
            reply=correction_ack(desc, intent.correct_label),
            state=self.state)

    @staticmethod
    def _coerce_action_words(user_text: str, tasks: list) -> list:
        """确定性纠正 LLM 的方位词-动作错配（实测：拒后改述"那就放旁边吧"
        被复读成 place_on）。只在方位词无歧义时生效。"""
        has_beside = "旁边" in user_text
        has_on = ("上面" in user_text) or ("叠" in user_text)
        if has_beside and not has_on:
            for t in tasks:
                if t.action == ActionType.PLACE_ON:
                    t.action = ActionType.PLACE_NEXT_TO
        elif has_on and not has_beside:
            for t in tasks:
                if t.action == ActionType.PLACE_NEXT_TO:
                    t.action = ActionType.PLACE_ON
        return tasks

    @staticmethod
    def _merge_pick_place(tasks: list) -> list:
        """确定性归并：LLM 偶尔把"放"拆成 pick+place 两个任务，
        同一对象的 pick 紧跟 place_* 时丢弃冗余的 pick（place 已含抓取）。"""
        merged = []
        i = 0
        while i < len(tasks):
            t = tasks[i]
            if (t.action == ActionType.PICK and i + 1 < len(tasks)
                    and tasks[i + 1].action in (
                        ActionType.PLACE_IN,
                        ActionType.PLACE_ON,
                        ActionType.PLACE_NEXT_TO,
                        ActionType.PLACE_ON_TABLE,
                    )
                    and tasks[i + 1].object_query == t.object_query):
                i += 1  # 跳过 pick，place 自带抓取
                continue
            merged.append(t)
            i += 1
        return merged

    @staticmethod
    def _compose_reply(parts: list[str]) -> str:
        """统一拼接回复，避免出现 '？。' 这类双标点。"""
        segments = [p.strip() for p in parts if p and p.strip()]
        if not segments:
            return "好的。"
        out = segments[0]
        for seg in segments[1:]:
            if out and out[-1] not in "。！？!?":
                out += "。"
            out += seg
        if out and out[-1] not in "。！？!?":
            out += "。"
        return out

    @staticmethod
    def _snapshot_mentions_noun(snapshot: list[dict], noun: str) -> bool:
        """基于当前快照事实判断名词是否可落到某个实体。"""
        needle = (noun or "").strip()
        if not needle:
            return False
        for entity in snapshot:
            eid = str(entity.get("id") or "")
            attrs = entity.get("attributes") or {}
            labels = {
                describe(eid),
                describe(attrs.get("category") or ""),
                describe(attrs.get("shape") or ""),
            }
            for label in labels:
                text = (label or "").strip()
                if not text:
                    continue
                if needle == text or needle in text or text in needle:
                    return True
        return False

    @classmethod
    def _unsupported_reply(cls, user_text: str, fallback: str, snapshot: list[dict]) -> str:
        """超能力边界统一话术：先看场景事实，再补充能力限制。"""
        text = user_text or ""
        match = re.search(r"把([^，。！？,!? ]+?)(拿起来|拿起|抓起来|抓取|搬起来|搬走|搬动|抬起来)", text)
        if not match:
            return fallback
        noun = match.group(1)
        if cls._snapshot_mentions_noun(snapshot, noun):
            return fallback
        return f"场景里没有{noun}，而且我也搬不动{noun}。我只能操作桌面上的小型物体。"

    def _coerce_clarification(self, user_text: str, intent: UserIntent,
                              snapshot: list[dict] | None = None) -> UserIntent:
        """等待澄清时：纠正 LLM 常见误判，避免覆盖队列或漏掉 select_all。"""
        if self.state != DialogueState.WAITING_CLARIFICATION or not self._queue:
            return intent
        pending_kind = self._queue[0].clarify_kind or ""
        compact = user_text.strip().replace(" ", "").replace("　", "")

        def _answers_pending(ans: UserIntent) -> bool:
            if pending_kind == "object":
                return bool(ans.select_all or ans.object_query is not None)
            if pending_kind == "target":
                return bool(ans.target_query is not None)
            if pending_kind == "reference":
                # 参照物澄清只认 reference_query（或非空 object_query 且不像新任务）
                ref = ans.reference_query
                if ref is not None and ref.model_dump(exclude_none=True):
                    return True
                return False
            return False

        def _looks_like_fresh_task_over_clarify() -> bool:
            """完整新任务（尤其质检）不得被旧澄清吞掉。"""
            if any(m in compact for m in (
                "逐个质检", "一个个质检", "挨个检查", "逐个检查", "一个个检查",
            )):
                return True
            if "质检" in compact and any(m in compact for m in ("把", "对所有", "所有")):
                return True
            # 「把…放到/放进…」完整新句（短答「放到左边」通常更短且无「把」）
            if compact.startswith("把") and _looks_like_explicit_task(user_text) and len(compact) >= 8:
                return True
            return False

        if _looks_like_explicit_task(user_text):
            if intent.intent == IntentType.TASK and intent.tasks:
                # 用户给了完整的新动作句：后续 TASK 分支会原子替换旧队列。
                return intent
            if intent.intent == IntentType.CLARIFY_ANSWER and intent.tasks:
                # LLM 偶尔把“算了，改成……”标成 clarify_answer；有完整 tasks 时
                # 确定性转回 TASK，保证新指令能取代待答澄清。
                return UserIntent(
                    intent=IntentType.TASK,
                    tasks=intent.tasks,
                    standing_mode=intent.standing_mode,
                    contains_pronoun=intent.contains_pronoun,
                    contains_plural_pronoun=intent.contains_plural_pronoun,
                    reply_text=intent.reply_text,
                )
            # 完整新任务被标成空壳 clarify_answer → 去掉澄清偏置重解析
            if (intent.intent == IntentType.CLARIFY_ANSWER
                    and not intent.tasks
                    and (_looks_like_fresh_task_over_clarify() or not _answers_pending(intent))
                    and snapshot is not None
                    and hasattr(self.parser, "parse")):
                try:
                    fresh = self.parser.parse(
                        _canonicalize_parse_text(user_text),
                        snapshot,
                        awaiting_clarification=None,
                        history=list(self.history),
                        scene_desc=self.scene.description if self.scene else None,
                        standing_rules=self.standing_desc or None,
                        robot_busy=self.robot_busy,
                    )
                except Exception:  # noqa: BLE001 - 重解析失败则保留原 intent
                    fresh = None
                if (fresh is not None
                        and fresh.intent == IntentType.TASK
                        and fresh.tasks):
                    return fresh
        if _looks_like_select_all(user_text) and not intent.select_all:
            # 关键词兜底：置 select_all，但保留 LLM 解析出的追加任务
            extra = [t for t in intent.tasks
                     if not self._duplicates_pending(t)] if intent.tasks else []
            return UserIntent(intent=IntentType.CLARIFY_ANSWER, select_all=True,
                              tasks=extra)
        if (intent.intent == IntentType.CLARIFY_ANSWER
                and not intent.select_all
                and intent.object_query is None
                and intent.target_query is None
                and intent.reference_query is None
                and not intent.tasks):
            inferred = self._infer_object_query_from_text(user_text)
            if inferred is not None:
                return UserIntent(intent=IntentType.CLARIFY_ANSWER, object_query=inferred)
        if (intent.intent == IntentType.CLARIFY_ANSWER
                and intent.tasks
                and intent.object_query is None
                and intent.target_query is None
                and intent.reference_query is None):
            # 模型会把"果冻盒"这类澄清回答塞进 tasks[0]；提炼回澄清载荷。
            t0 = intent.tasks[0]
            return UserIntent(
                intent=IntentType.CLARIFY_ANSWER,
                object_query=t0.object_query,
                target_query=t0.target_query,
                reference_query=t0.reference_query,
                select_all=intent.select_all,
                tasks=intent.tasks[1:],
            )
        # 把"红色方块"这类回答误标成 task 时，当作澄清，保留后续排队任务
        if intent.intent == IntentType.TASK and intent.tasks:
            t0 = intent.tasks[0]
            return UserIntent(
                intent=IntentType.CLARIFY_ANSWER,
                object_query=t0.object_query,
                target_query=t0.target_query,
                reference_query=t0.reference_query,
                select_all=intent.select_all,
                tasks=intent.tasks[1:],  # 澄清之外追加的新任务保留
            )
        return intent

    _COLOR_CN = {"red": "红色", "blue": "蓝色", "gray": "灰色", "yellow": "黄色",
                 "green": "绿色"}
    _MATERIAL_CN = {"glass": "玻璃", "ceramic": "陶瓷", "metal": "金属",
                    "wood": "木质", "plastic": "塑料"}

    def _handle_teach(self, intent, snapshot: list[dict]) -> DialogueTurn:
        """教属性：解析对象 → 写入运行时覆盖层 → 复述记住了什么（可播报）。"""
        from lingxi.scene.catalog import teach_attributes

        if intent.object_query is None:
            return DialogueTurn(reply="你说的是哪个物体？", state=self.state)
        res = resolve_object(intent.object_query, snapshot, prefer_grasped=True)
        if res.status != ResolutionStatus.RESOLVED:
            # teach 不应只限可抓物：如盘子这类不可抓对象需要回退到全对象解析。
            res = resolve_reference(intent.object_query, snapshot)
        if res.status != ResolutionStatus.RESOLVED:
            return DialogueTurn(reply="你说的是哪个物体？可以说颜色和形状。",
                                state=self.state)
        merged = teach_attributes(res.matched_id, intent.taught.model_dump())
        notes = []
        if merged.get("material"):
            notes.append(f"{self._MATERIAL_CN.get(merged['material'], '')}材质")
        if merged.get("fragile"):
            notes.append("易碎")
        if merged.get("breakable"):
            notes.append("易破")
        if merged.get("weight") == "heavy":
            notes.append("比较重")
        consequences = []
        # 如实：轻柔轨迹话术；不宣称力控/调夹爪力度
        if merged.get("fragile") or merged.get("breakable"):
            consequences.append("我会轻柔夹取、轻拿轻放，较重的物体不会往它上面放")
        if merged.get("weight") == "heavy":
            consequences.append("我不会把它叠到别的物体上")
        reply = (f"记住了，{describe(res.matched_id)}是{('、'.join(notes) or '特殊物品')}。"
                 + ("；".join(consequences) + "。" if consequences else ""))
        if self.logger:
            self.logger.log("dialogue", "teach", object=res.matched_id, attrs=merged)
        return DialogueTurn(reply=reply, state=self.state)

    def _start_standing(self, tasks: list, snapshot: list[dict],
                        user_text: str = "",
                        standing_mode: str | None = None) -> DialogueTurn:
        """常驻指令：解析目标容器后产出 StandingRule 列表（一句话可含多条，
        如"红色放黄盒、蓝色放灰盒"；匹配触发由编排器确定性执行）。

        standing_mode=replace：原子替换整套规则；append（默认）：热追加。
        """
        from lingxi.agent.schemas import StandingRule

        rules = []
        for task in tasks:
            if task.action != ActionType.PLACE_IN or task.target_query is None:
                return DialogueTurn(reply="持续任务目前支持'把某类物体放进某个容器'，"
                                          "请告诉我放进哪个容器。", state=self.state)
            decision = self._guard_target(task.target_query, snapshot, user_text)
            task.target_query = decision.sanitized
            if decision.clarify or decision.matched_id is None:
                return DialogueTurn(
                    reply=target_clarify_question(decision.candidates)
                    if decision.clarify else "你希望持续放进哪个容器？",
                    state=self.state)
            q = task.object_query
            what = ((self._COLOR_CN.get(q.color, "") if q.color else "")
                    + ("零件" if self.scene and self.scene.key == "conveyor" else "物体"))
            rules.append(StandingRule(
                action=task.action, object_query=q, target_id=decision.matched_id,
                description=f"{what} → {describe(decision.matched_id)}",
                zone=self.scene.pickup_zone if self.scene else None,
            ))
        replace = (standing_mode == "replace") or _looks_like_standing_replace(user_text)
        # 有现行规则且一句话给出完整去向交换 → 也视为 replace
        if (not replace and standing_mode != "append" and self.standing_desc
                and len(rules) >= 1 and any(m in (user_text or "") for m in ("现在把", "改成", "换成"))):
            replace = True
        summary = "；".join(r.description for r in rules)
        if replace:
            reply = f"好，规则已改为：{summary}。"
        else:
            reply = f"好，规则已更新：{summary}。"
        return DialogueTurn(reply=reply, state=self.state, standing_rules=rules,
                            standing_replace=replace)

    def _duplicates_pending(self, task) -> bool:
        """追加任务是否只是当前待澄清任务的复述（避免展开后重复执行）。"""
        p = self._queue[0] if self._queue else None
        return bool(p and task.object_query == p.object_query
                    and task.target_query == p.target_query)

    def _log_resolution(self, role: str, query, result) -> None:
        """记录确定性匹配证据，便于区分语言解析错与场景匹配错。"""
        if not self.logger:
            return
        self.logger.log(
            "dialogue", "resolution",
            role=role,
            query=query.model_dump(mode="json", exclude_none=True),
            status=result.status.value,
            matched_id=result.matched_id,
            candidate_ids=[c.get("id") for c in result.candidates],
        )

    def _target_dup_flags(self) -> tuple[bool, bool]:
        meta = getattr(self.parser, "last_meta", None)
        if meta is None:
            return False, False
        return meta.position_hint_flags()

    def _guard_target(self, query: TargetQuery | None, snapshot: list[dict],
                      user_text: str = ""):
        dup, conflict = self._target_dup_flags()
        decision = sanitize_target_query(
            query,
            user_text=user_text,
            snapshot=snapshot,
            history=list(self.history),
            duplicate_position_hint=dup,
            conflict_position_hint=conflict,
        )
        if self.logger:
            self.logger.log("dialogue", "target_guard", **decision.log_fields())
        return decision

    # ---------------- 澄清回答 ----------------
    def _apply_clarification(self, intent: UserIntent):
        p = self._queue[0]
        if p.clarify_kind == "object":
            if intent.select_all and p.candidates:
                # "都移过去"：把当前任务按候选展开为多个任务
                expanded = [
                    _PendingTask(action=p.action,
                                 object_query=ObjectQuery(object_id=c["id"]),
                                 target_query=p.target_query,
                                 reference_query=p.reference_query)
                    for c in p.candidates
                ]
                self._queue = expanded + self._queue[1:]
            else:
                obj_query = intent.object_query
                if obj_query is None or self._is_under_specified_object_query(obj_query):
                    obj_query = self._infer_object_query_from_text(self._turn_user_text)
                if obj_query:
                    merged = p.object_query.model_copy(
                        update={k: v for k, v in obj_query.model_dump().items() if v})
                    p.object_query = merged
                    p.candidates = []
        elif p.clarify_kind == "target" and intent.target_query:
            p.target_query = intent.target_query
        elif p.clarify_kind == "reference":
            # 参照物澄清：用户描述的是一个物体（object_query 或 reference_query 均可）
            ref = intent.reference_query or intent.object_query
            if ref:
                p.reference_query = ref
                p.candidates = []
        p_first = self._queue[0]
        p_first.clarify_kind = ""
        # 澄清回答里追加的新任务（"都移进去，然后剩下的放右边"）排到队尾
        if intent.tasks:
            for t in self._merge_pick_place(intent.tasks):
                self._queue.append(_PendingTask(
                    action=t.action, object_query=t.object_query,
                    target_query=t.target_query, reference_query=t.reference_query,
                    all_matching=t.all_matching))

    # ---------------- 按件交错（逐个上平台质检） ----------------
    def _interleave_per_item_pipeline(
            self, user_text: str, snapshot: list[dict]) -> None:
        """「逐个/一个个 + 上平台质检」→ 一件：place_on→inspect→place_in，而非先堆满平台。

        仍只用既有原语；只改展开顺序。无平台时的「逐个质检+分盒」同样按件交错。
        """
        text = user_text or ""
        if not any(m in text for m in ("逐个", "一个个", "挨个")):
            return
        if not self._queue:
            return

        place_on = next(
            (p for p in self._queue
             if p.action == ActionType.PLACE_ON and p.all_matching
             and p.reference_query is not None
             and (p.reference_query.category == "platform"
                  or (p.reference_query.object_id or "").startswith(
                      "inspect_platform"))),
            None,
        )
        inspect_t = next(
            (p for p in self._queue
             if p.action == ActionType.INSPECT and p.all_matching),
            None,
        )
        ok_route = next(
            (p for p in self._queue
             if p.action == ActionType.PLACE_IN and p.all_matching
             and p.object_query is not None
             and p.object_query.is_ng is False),
            None,
        )
        ng_route = next(
            (p for p in self._queue
             if p.action == ActionType.PLACE_IN and p.all_matching
             and p.object_query is not None
             and p.object_query.is_ng is True),
            None,
        )
        # 需要平台质检管线，或「逐个质检+分盒」管线
        if inspect_t is None:
            return
        if place_on is None and ok_route is None and ng_route is None:
            return
        if place_on is None and not any(m in text for m in ("平台", "检视")):
            # 无平台句：仅当同时有分盒才交错 inspect+place_in
            if ok_route is None and ng_route is None:
                return

        seed_query = (
            place_on.object_query if place_on is not None else inspect_t.object_query
        )
        res = resolve_object(seed_query, snapshot, exclude_ids=None)
        if res.status == ResolutionStatus.NOT_FOUND:
            return
        hits = res.candidates or []
        if res.matched_id:
            hits = [{"id": res.matched_id}]
        oids = [h["id"] for h in hits if h.get("id")]
        if not oids:
            return

        # 平台参照解析一次，写入每件 place_on
        platform_id = None
        if place_on is not None and place_on.reference_query is not None:
            pref = resolve_reference(place_on.reference_query, snapshot)
            if pref.status == ResolutionStatus.RESOLVED:
                platform_id = pref.matched_id

        interleaved: list[_PendingTask] = []
        for oid in oids:
            if place_on is not None:
                interleaved.append(_PendingTask(
                    action=ActionType.PLACE_ON,
                    object_query=ObjectQuery(object_id=oid),
                    target_query=None,
                    reference_query=place_on.reference_query,
                    object_id=oid,
                    target_id=platform_id,
                ))
            interleaved.append(_PendingTask(
                action=ActionType.INSPECT,
                object_query=ObjectQuery(object_id=oid),
                target_query=None,
                object_id=oid,
            ))
            route = ng_route if is_ng(oid) else ok_route
            if route is not None:
                interleaved.append(_PendingTask(
                    action=ActionType.PLACE_IN,
                    object_query=ObjectQuery(object_id=oid),
                    target_query=route.target_query,
                    object_id=oid,
                ))

        # 保留队列里非本管线的其它任务（若有）接在后面
        pipeline_ids = {id(p) for p in (place_on, inspect_t, ok_route, ng_route) if p}
        rest = [p for p in self._queue if id(p) not in pipeline_ids]
        self._queue = interleaved + rest

    # ---------------- 队列解析 ----------------
    def _resolve_queue(self, snapshot: list[dict]) -> DialogueTurn:
        goals: list[TaskGoal] = []
        notes: list[str] = []
        references: list[ReferenceResolution] = []
        question = ""
        precondition: PreconditionCheck | None = None
        # 本轮已认领：按「动作类型」排他。place_on→inspect→place_in 同批物体合法；
        # 同一动作重复认领同一物体仍互斥（如两次 place_in 同一盒）。
        claimed_by_action: dict[str, set[ActionType]] = {}
        for pending in self._queue:
            if pending.object_id:
                claimed_by_action.setdefault(pending.object_id, set()).add(
                    pending.action)

        while self._queue:
            p = self._queue[0]
            if p.contains_plural_pronoun and p.object_id is None \
                    and self._is_under_specified_object_query(p.object_query):
                question = "我暂时只支持单个对象指代，请先说具体是哪一个。"
                p.clarify_kind = "object"
                break

            if p.action == ActionType.PICK and p.object_id is None:
                check = self._check_pick_precondition()
                if not check.ok:
                    self._queue = []
                    self.state = DialogueState.IDLE
                    self._last_question = ""
                    return DialogueTurn(
                        reply=check.suggestion,
                        state=self.state,
                        goals=[],
                        precondition=check,
                        references=references,
                        ovd_ui=self.ovd_ui_status(),
                    )

            # -- 物体 --
            if p.object_id is None:
                under_specified = self._is_under_specified_object_query(p.object_query)
                implicit_drop = (p.action == ActionType.PLACE_ON_TABLE and under_specified)
                handled_drop_pronoun = False
                # parser 偶尔会给代词句误注入类别；drop 语义优先用手持对象。
                if p.action == ActionType.PLACE_ON_TABLE and p.pronoun:
                    ref = self._resolve_pronoun_reference(p.pronoun, prefer_held=True)
                    references.append(ref)
                    handled_drop_pronoun = True
                    if ref.object_id is not None:
                        p.object_query = ObjectQuery(object_id=ref.object_id)
                        under_specified = False
                        implicit_drop = False
                if p.pronoun and under_specified and not handled_drop_pronoun:
                    ref = self._resolve_pronoun_reference(
                        p.pronoun, prefer_held=(p.action != ActionType.PICK))
                    references.append(ref)
                    if ref.object_id is not None:
                        p.object_query = ObjectQuery(object_id=ref.object_id)
                    elif implicit_drop:
                        precondition = self._make_empty_hand_check()
                        self._queue = []
                        self.state = DialogueState.IDLE
                        self._last_question = ""
                        return DialogueTurn(
                            reply=precondition.suggestion,
                            state=self.state,
                            goals=[],
                            precondition=precondition,
                            references=references,
                            ovd_ui=self.ovd_ui_status(),
                        )
                    else:
                        question = "你指的是哪个？"
                        p.clarify_kind = "object"
                        break
                elif implicit_drop:
                    held = self.interaction_state.held_object
                    if held is not None:
                        ref = ReferenceResolution(
                            pronoun="(implicit_drop)", object_id=held, source="held")
                        references.append(ref)
                        p.object_query = ObjectQuery(object_id=held)
                    else:
                        precondition = self._make_empty_hand_check()
                        self._queue = []
                        self.state = DialogueState.IDLE
                        self._last_question = ""
                        return DialogueTurn(
                            reply=precondition.suggestion,
                            state=self.state,
                            goals=[],
                            precondition=precondition,
                            references=references,
                            ovd_ui=self.ovd_ui_status(),
                        )

                same_action_claimed = {
                    oid for oid, acts in claimed_by_action.items()
                    if p.action in acts
                }
                res = resolve_object(
                    p.object_query, snapshot,
                    # inspect 永不吃排他；其它动作只排除「同动作」已认领对象。
                    exclude_ids=(None if p.action == ActionType.INSPECT
                                 else (same_action_claimed or None)),
                    prefer_grasped=p.action != ActionType.PICK)
                self._log_resolution("object", p.object_query, res)
                if p.all_matching and res.status != ResolutionStatus.NOT_FOUND:
                    hits = res.candidates or []
                    if res.matched_id:
                        hits = [{"id": res.matched_id}]
                    expanded = [
                        _PendingTask(action=p.action,
                                     object_query=ObjectQuery(object_id=c["id"]),
                                     target_query=p.target_query,
                                     reference_query=p.reference_query)
                        for c in hits
                    ]
                    self._queue = expanded + self._queue[1:]
                    continue
                if res.status == ResolutionStatus.NOT_FOUND:
                    # 客座魔方/彩色方块：闭集 NOT_FOUND → 事件触发 OVD（确认前不抓取）
                    if is_guest_object_query(p.object_query):
                        self._ovd_pending = p
                        self._queue.pop(0)
                        self.state = DialogueState.WAITING_OVD_CONFIRM
                        self._last_question = "正在用开放词汇检测查找彩色方块…"
                        return DialogueTurn(
                            reply="我还不认识这个魔方，正在找它。",
                            state=self.state, need_ovd=True,
                            ovd_ui=self.ovd_ui_status())
                    notes.append("我没有找到符合描述的物体，先跳过这一项")
                    self._queue.pop(0)
                    continue
                if res.status == ResolutionStatus.AMBIGUOUS:
                    p.candidates = res.candidates
                    p.clarify_kind = "object"
                    names = "和".join(describe(c) for c in res.candidates)
                    question = f"我看到了{names}。你希望我移动哪一个，还是都要？"
                    break
                p.object_id = res.matched_id
                claimed_by_action.setdefault(p.object_id, set()).add(p.action)

            # -- 参照物（place_on / place_next_to）--
            if p.action in (ActionType.PLACE_ON, ActionType.PLACE_NEXT_TO) \
                    and p.target_id is None:
                rel = "上面" if p.action == ActionType.PLACE_ON else "旁边"
                if p.reference_query is None:
                    p.clarify_kind = "reference"
                    question = f"你希望放到哪个物体的{rel}？"
                    break
                res = resolve_reference(p.reference_query, snapshot,
                                        exclude_id=p.object_id)
                self._log_resolution("reference", p.reference_query, res)
                if res.status == ResolutionStatus.NOT_FOUND:
                    notes.append("我没有找到符合描述的参照物体，先跳过这一项")
                    self._queue.pop(0)
                    continue
                if res.status == ResolutionStatus.AMBIGUOUS:
                    p.candidates = res.candidates
                    p.clarify_kind = "reference"
                    names = "和".join(describe(c) for c in res.candidates)
                    question = f"我看到了{names}。你希望放到哪一个的{rel}？"
                    break
                p.target_id = res.matched_id

            # -- 容器 --
            if p.action == ActionType.PLACE_IN and p.target_id is None:
                decision = self._guard_target(
                    p.target_query, snapshot, self._turn_user_text)
                p.target_query = decision.sanitized
                if decision.clarify:
                    p.candidates = decision.candidates
                    p.clarify_kind = "target"
                    question = target_clarify_question(decision.candidates)
                    break
                if decision.matched_id is None:
                    notes.append("我没有找到符合描述的容器，先跳过这一项")
                    self._queue.pop(0)
                    continue
                self._log_resolution(
                    "target",
                    p.target_query or TargetQuery(),
                    Resolution(
                        status=ResolutionStatus.RESOLVED,
                        matched_id=decision.matched_id,
                        candidates=decision.candidates,
                    ),
                )
                p.target_id = decision.matched_id

            goals.append(TaskGoal(p.action, p.object_id, p.target_id))
            self._remember_entity(p.object_id)
            self._queue.pop(0)

        # -- 组装回复与状态 --
        parts = []
        if goals:
            descs = []
            for g in goals:
                if g.action == ActionType.PLACE_ON:
                    d = f"把{describe(g.object_id)}放到{describe(g.target_id)}上面"
                elif g.action == ActionType.PLACE_NEXT_TO:
                    d = f"把{describe(g.object_id)}放到{describe(g.target_id)}旁边"
                elif g.action == ActionType.PLACE_ON_TABLE:
                    d = f"把{describe(g.object_id)}拿出来放回桌面"
                elif g.action == ActionType.INSPECT:
                    d = f"对{describe(g.object_id)}做腕拍质检留档"
                elif g.target_id:
                    d = f"把{describe(g.object_id)}放入{describe(g.target_id)}"
                else:
                    d = f"抓取{describe(g.object_id)}"
                descs.append(d)
            parts.append("好，我依次" + "，再".join(descs) if len(descs) > 1
                         else f"好，我来{descs[0]}")
        parts.extend(notes)
        if question:
            parts.append(question)
            self.state = DialogueState.WAITING_CLARIFICATION
            self._last_question = question
        else:
            self.state = (DialogueState.READY_TO_EXECUTE if goals else DialogueState.IDLE)
            self._last_question = ""
        reply = self._compose_reply(parts)
        return DialogueTurn(reply=reply, state=self.state, goals=goals,
                            references=references, precondition=precondition,
                            ovd_ui=self.ovd_ui_status())

    # ---------------- OVD 确认 ----------------
    def _set_ovd_conflict(self, overlap) -> str:
        """写入冲突话术与展示门标志；永不合成已知实例 ID。"""
        from lingxi.perception.ovd import conflict_phrase, is_definite_known_overlap

        self._ovd_conflict = conflict_phrase(overlap)
        self._ovd_conflict_definite = is_definite_known_overlap(overlap)
        return self._ovd_conflict

    def ovd_ui_status(self) -> dict:
        """UI 只读状态：确认前不暴露 guest；确认后明示 OVD/未学会。

        冲突字段仅为展示门产出的话术；低置信不得当作已知实例绑定。
        """
        conflict_bits = {
            "conflict": self._ovd_conflict,
            "conflict_definite_known": self._ovd_conflict_definite,
            "known_instance_id": None,  # 禁止合成 apple_2 等
        }
        if self.confirmed_guest_id:
            learn = ("learning_requested/待采集" if self.learning_requested
                     else "未请求学习")
            return {
                "label": "OVD/未学会",
                "object_id": self.confirmed_guest_id,
                "relative": self._ovd_relative,
                "learning": learn,
                "learning_requested": self.learning_requested,
                "enroll_ready": bool(self.learning_requested),
                "enroll_display_name": self.enroll_display_name or "魔方",
                "enroll_slug": self.enroll_slug or "rubiks",
                "bind_note": "桌面单 guest 演示绑定预加载 rubiks_01，非通用新物体关联",
                **conflict_bits,
            }
        if self.state == DialogueState.WAITING_OVD_CONFIRM and self._ovd_candidates:
            return {
                "label": "OVD确认中",
                "index": self._ovd_index,
                "total": len(self._ovd_candidates),
                "relative": self._ovd_relative,
                "learning_requested": False,
                "enroll_ready": False,
                **conflict_bits,
            }
        return {"label": None, "learning_requested": self.learning_requested,
                "enroll_ready": bool(self.learning_requested),
                "known_instance_id": None}

    def clear_ovd(self):
        """拒绝/超时/reset/切场景：清候选与确认，不产生动作。"""
        self._ovd_candidates = []
        self._ovd_index = 0
        self._ovd_pending = None
        self.confirmed_guest_id = None
        self.confirmed_guest_position = None
        self.learning_requested = False
        self.enroll_display_name = None
        self.enroll_slug = None
        self._ovd_relative = ""
        self._ovd_conflict = ""
        self._ovd_conflict_definite = False
        self._deferred_goals = []
        if self.state in (DialogueState.WAITING_OVD_CONFIRM,
                         DialogueState.WAITING_LEARN_CONFIRM):
            self.state = DialogueState.IDLE
            self._last_question = ""

    def ingest_ovd_candidates(self, candidates: list[OVDCandidate],
                              snapshot: list[dict]) -> DialogueTurn:
        """所有者线程跑完 YOLOE 后由 UI 喂入；最多展示 top-3。"""
        from lingxi.dialogue.spatial import relative_phrase

        # 保持 YOLOE conf 序；贴容器的候选由 relative_phrase 说「本身」，不改排序
        self._ovd_candidates = list(candidates[:3])
        self._ovd_index = 0
        if not self._ovd_candidates:
            self.clear_ovd()
            self.state = DialogueState.IDLE
            return DialogueTurn(
                reply="我没找到像魔方的物体。",
                state=self.state, ovd_ui=self.ovd_ui_status())
        c0 = self._ovd_candidates[0]
        where = "桌上某个位置"
        if c0.position is not None:
            where = relative_phrase(c0.position, snapshot, prefer_containers=True)
        self._ovd_relative = where
        self._set_ovd_conflict(c0.closed_overlap)
        q = confirm_question(where, c0.closed_overlap, 0, len(self._ovd_candidates))
        self.state = DialogueState.WAITING_OVD_CONFIRM
        self._last_question = q
        return DialogueTurn(reply=q, state=self.state, ovd_ui=self.ovd_ui_status())

    def _handle_ovd_yes_no(self, yn: str, snapshot: list[dict]) -> DialogueTurn:
        if yn == "no":
            self._ovd_index += 1
            if self._ovd_index >= len(self._ovd_candidates) or self._ovd_index >= 3:
                self.clear_ovd()
                return DialogueTurn(
                    reply="都不是，我先不抓。",
                    state=self.state, ovd_ui=self.ovd_ui_status())
            from lingxi.dialogue.spatial import relative_phrase
            c = self._ovd_candidates[self._ovd_index]
            where = ("桌上某个位置" if c.position is None
                     else relative_phrase(c.position, snapshot, prefer_containers=True))
            self._ovd_relative = where
            self._set_ovd_conflict(c.closed_overlap)
            q = confirm_question(where, c.closed_overlap, self._ovd_index,
                                 len(self._ovd_candidates))
            self._last_question = q
            return DialogueTurn(reply=q, state=self.state, ovd_ui=self.ovd_ui_status())

        # yes：绑定预加载 rubiks_01；确认前不产生 goals；学习问完再放行执行
        confirmed = self._ovd_candidates[self._ovd_index]
        self.confirmed_guest_id = GUEST_BIND_ID
        self.confirmed_guest_position = (
            list(confirmed.position) if confirmed.position is not None else None)
        pending = self._ovd_pending
        self._ovd_pending = None
        self._ovd_candidates = []
        self._ovd_index = 0
        goals: list[TaskGoal] = []
        if pending is not None:
            target_id = pending.target_id
            if (pending.action == ActionType.PLACE_IN and target_id is None
                    and pending.target_query is not None):
                tres = resolve_target(pending.target_query, snapshot)
                if tres.status == ResolutionStatus.RESOLVED:
                    target_id = tres.matched_id
            if pending.action in (ActionType.PLACE_ON, ActionType.PLACE_NEXT_TO):
                if pending.reference_query is not None:
                    rres = resolve_reference(
                        pending.reference_query, snapshot, exclude_id=GUEST_BIND_ID)
                    if rres.status == ResolutionStatus.RESOLVED:
                        target_id = rres.matched_id
            goals = [TaskGoal(pending.action, GUEST_BIND_ID, target_id)]
        self._deferred_goals = goals
        learn_q = learning_question()
        self.state = DialogueState.WAITING_LEARN_CONFIRM
        self._last_question = learn_q
        bind_note = f"找到了，就是{self._ovd_relative or '桌上'}这个。"
        if self._ovd_conflict:
            conflict = self._ovd_conflict.replace("疑似", "")
            bind_note += f"当前模型曾把它看成{conflict}。"
        return DialogueTurn(
            reply=bind_note + learn_q, state=self.state, goals=[],
            ovd_ui=self.ovd_ui_status())

    def _handle_learn_yes_no(self, yn: str, snapshot: list[dict]) -> DialogueTurn:
        goals = list(getattr(self, "_deferred_goals", []) or [])
        self._deferred_goals = []
        if yn == "yes":
            self.learning_requested = True
            # 名称/slug 走程序侧白名单，不把任意用户字符串写进路径
            from lingxi.perception.enrollment import sanitize_enroll_slug
            self.enroll_display_name = "魔方"
            self.enroll_slug = sanitize_enroll_slug("魔方")
            ack = learning_ack_requested() + "请在右侧选择它，再采集或训练。"
            # 学习确认是流程分叉，不得继续执行此前暂存的抓取/放置目标。
            # 否则物体会先被搬走，UI 随后只能看到历史数据并跳过采集。
            goals = []
        else:
            self.learning_requested = False
            self.enroll_display_name = None
            self.enroll_slug = None
            ack = learning_ack_declined()
        if goals:
            self.state = DialogueState.READY_TO_EXECUTE
            self._last_question = ""
            descs = []
            for g in goals:
                if g.target_id:
                    descs.append(f"把{describe(g.object_id)}放入{describe(g.target_id)}")
                else:
                    descs.append(f"抓取{describe(g.object_id)}")
            act = ("好的。我将" + "，然后".join(descs)) if descs else ""
            reply = ack + (act if act else "")
            return DialogueTurn(reply=reply, state=self.state, goals=goals,
                                ovd_ui=self.ovd_ui_status())
        self.state = DialogueState.IDLE
        self._last_question = ""
        return DialogueTurn(reply=ack, state=self.state, ovd_ui=self.ovd_ui_status())

    def set_enroll_name(self, display_name: str) -> str:
        """UI 侧选名：仅白名单 alias；返回 slug。"""
        from lingxi.perception.enrollment import sanitize_enroll_slug
        slug = sanitize_enroll_slug(display_name)
        self.enroll_display_name = display_name.strip() or "魔方"
        self.enroll_slug = slug
        return slug

    # ---------------- 控制 ----------------
    def _handle_control(self, intent: UserIntent, snapshot: list[dict]) -> DialogueTurn:
        patch_id = None
        if intent.control.value == "modify" and intent.target_query:
            res = resolve_target(intent.target_query, snapshot)
            if res.status != ResolutionStatus.RESOLVED:
                return DialogueTurn(
                    reply="你想改放到哪个盒子？左边的灰色盒子还是右边的黄色盒子？",
                    state=self.state)
            patch_id = res.matched_id
        if intent.control.value == "stop_rule":
            if intent.object_query is None:
                # 没说清停哪类 → 当作全部停止
                return self._handle_control(
                    UserIntent(intent=IntentType.CONTROL, control=ControlType.CANCEL),
                    snapshot,
                )
            what = (self._COLOR_CN.get(intent.object_query.color, "")
                    + ("零件" if self.scene and self.scene.key == "conveyor" else "物体"))
            return DialogueTurn(reply=f"收到，不再处理{what}，其余持续任务继续。",
                                state=self.state, control="stop_rule",
                                rule_query=intent.object_query)
        if intent.control.value == "cancel":
            self.state = DialogueState.IDLE
            self._queue = []
            self._last_question = ""
            self.clear_ovd()
            return DialogueTurn(
                reply=CANCEL_ACK, state=self.state, control="cancel",
                ovd_ui=self.ovd_ui_status(),
            )
        ack = {"pause": "先暂停当前动作。", "resume": "继续执行。",
               "modify": "按新的要求调整。"}[intent.control.value]
        return DialogueTurn(reply=f"收到，{ack}", state=self.state,
                            control=intent.control.value, patch_target_id=patch_id)

    def reset(self):
        """任务级复位：清空待办队列与澄清状态；对话历史保留（指代消解需要）。"""
        self.state = DialogueState.IDLE
        self._queue = []
        self._last_question = ""
        self.clear_ovd()
        self._deferred_goals = []

    def clear_history(self):
        """场景重置时调用：历史里的场景事实已失效，一并清除。"""
        self.history.clear()
        self.interaction_state.held_object = None
        self.interaction_state.recent_entities = []
