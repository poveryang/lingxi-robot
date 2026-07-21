"""对话管理器：任务队列版交互状态机。

支持：
- 复合指令（一句话多个子任务，按顺序解析成 TaskGoal 列表）；
- "所有/全部"展开（all_matching）与澄清时"都要"（select_all）；
- 歧义逐个澄清：队列中前面的任务先问，已解析的任务先交付执行。

状态：
  IDLE / WAITING_CLARIFICATION / READY_TO_EXECUTE
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from lingxi.agent.parser import IntentParser
from lingxi.agent.schemas import (
    ActionType,
    IntentType,
    ObjectQuery,
    TargetQuery,
    UserIntent,
)
from lingxi.dialogue.resolver import (
    ResolutionStatus,
    describe,
    resolve_object,
    resolve_reference,
    resolve_target,
)

# 澄清时用户说"都要/都移…"的关键词（不依赖 LLM 是否正确置 select_all）
_SELECT_ALL_MARKERS = ("都移", "都要", "两个都", "全都", "全部都", "所有都", "都放过去", "都过去")
def _looks_like_select_all(text: str) -> bool:
    t = text.strip().replace(" ", "").replace("　", "")
    return any(m in t for m in _SELECT_ALL_MARKERS)


def _looks_like_standing_replace(text: str) -> bool:
    t = text.strip().replace(" ", "").replace("　", "")
    if "再加" in t or "另外" in t or "还有" in t:
        return False
    has_stopish = any(m in t for m in ("别再", "不要再", "停止抓", "别抓", "停掉", "不再"))
    has_new = any(m in t for m in ("改把", "改成", "换成", "改为"))
    return has_stopish and has_new


class DialogueState(str, Enum):
    IDLE = "idle"
    WAITING_CLARIFICATION = "waiting_clarification"
    READY_TO_EXECUTE = "ready_to_execute"


@dataclass
class TaskGoal:
    """完全解析后的结构化任务目标（计划器输入）。"""
    action: ActionType
    object_id: str
    target_id: Optional[str] = None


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


class DialogueManager:
    HISTORY_TURNS = 10  # 滚动对话窗口（指代消解用），user+assistant 共 10 条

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

    def handle(self, user_text: str, snapshot: list[dict]) -> DialogueTurn:
        import time as _time

        t0 = _time.time()
        state_before = self.state.value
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
                latency_ms=int((_time.time() - t0) * 1000),
            )
        return turn

    def amend_last_reply(self, final_text: str):
        """UI 层改写了最终回复（如规划拒绝替换了"好的我将…"）时，同步进对话历史——
        否则 LLM 看不到拒绝理由和替代建议，后续"那就放旁边吧"无从消解。"""
        if self.history and self.history[-1]["role"] == "assistant":
            self.history[-1]["content"] = final_text

    def _handle(self, user_text: str, snapshot: list[dict]) -> DialogueTurn:
        from lingxi.agent.llm_client import LLMCacheMiss
        from lingxi.agent.parser import ParseError

        awaiting = (self._last_question
                    if self.state == DialogueState.WAITING_CLARIFICATION else None)
        try:
            intent = self.parser.parse(user_text, snapshot, awaiting_clarification=awaiting,
                                       history=list(self.history),
                                       scene_desc=self.scene.description if self.scene else None,
                                       standing_rules=self.standing_desc or None,
                                       robot_busy=self.robot_busy)
        except ParseError as e:
            if self.logger:
                self.logger.log("dialogue", "parse_error", user_text=user_text, error=str(e))
            return DialogueTurn(reply="抱歉，这句话我没有理解，能换一种说法吗？",
                                state=self.state)
        except LLMCacheMiss:
            return DialogueTurn(reply="（离线模式下没有这句话的缓存，请换用已彩排的话术）",
                                state=self.state)
        intent = self._coerce_clarification(user_text, intent)

        if intent.intent == IntentType.CONTROL and intent.control:
            return self._handle_control(intent, snapshot)
        if intent.intent == IntentType.TEACH and intent.taught:
            return self._handle_teach(intent, snapshot)
        if intent.intent == IntentType.CORRECT:
            return self._handle_correct(intent, snapshot)
        if intent.intent in (IntentType.CHITCHAT, IntentType.UNSUPPORTED):
            return DialogueTurn(reply=intent.reply_text or "好的。", state=self.state)
        if intent.intent == IntentType.CLARIFY_ANSWER and self._queue:
            self._apply_clarification(intent)
            return self._resolve_queue(snapshot)
        if intent.intent == IntentType.TASK:
            if not intent.tasks:
                return DialogueTurn(reply="你想让我抓取哪个物体？", state=self.state)
            standing = [t for t in intent.tasks if t.standing]
            if standing:
                return self._start_standing(standing, snapshot, user_text=user_text,
                                            standing_mode=intent.standing_mode)
            tasks = self._coerce_action_words(user_text, intent.tasks)
            tasks = self._merge_pick_place(tasks)
            self._queue = [
                _PendingTask(action=t.action, object_query=t.object_query,
                             target_query=t.target_query,
                             reference_query=t.reference_query,
                             all_matching=t.all_matching)
                for t in tasks
            ]
            return self._resolve_queue(snapshot)
        return DialogueTurn(reply="我没太理解，你可以说：把苹果放进左边盒子。",
                            state=self.state)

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
                    and tasks[i + 1].action != ActionType.PICK
                    and tasks[i + 1].object_query == t.object_query):
                i += 1  # 跳过 pick，place 自带抓取
                continue
            merged.append(t)
            i += 1
        return merged

    def _coerce_clarification(self, user_text: str, intent: UserIntent) -> UserIntent:
        """等待澄清时：纠正 LLM 常见误判，避免覆盖队列或漏掉 select_all。"""
        if self.state != DialogueState.WAITING_CLARIFICATION or not self._queue:
            return intent
        if _looks_like_select_all(user_text) and not intent.select_all:
            # 关键词兜底：置 select_all，但保留 LLM 解析出的追加任务
            extra = [t for t in intent.tasks
                     if not self._duplicates_pending(t)] if intent.tasks else []
            return UserIntent(intent=IntentType.CLARIFY_ANSWER, select_all=True,
                              tasks=extra)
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
            return DialogueTurn(reply="你说的是哪个物体？可以说颜色和形状。",
                                state=self.state)
        merged = teach_attributes(res.matched_id, intent.taught.model_dump())
        notes = []
        if merged.get("material"):
            notes.append(f"{self._MATERIAL_CN.get(merged['material'], '')}材质")
        if merged.get("fragile"):
            notes.append("易碎")
        if merged.get("weight") == "heavy":
            notes.append("比较重")
        consequences = []
        if merged.get("fragile"):
            consequences.append("我会轻拿轻放，也不会往它上面叠东西")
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
            res = resolve_target(task.target_query, snapshot)
            if res.status != ResolutionStatus.RESOLVED:
                return DialogueTurn(reply="你希望持续放进哪个容器？", state=self.state)
            q = task.object_query
            what = ((self._COLOR_CN.get(q.color, "") if q.color else "")
                    + ("零件" if self.scene and self.scene.key == "conveyor" else "物体"))
            rules.append(StandingRule(
                action=task.action, object_query=q, target_id=res.matched_id,
                description=f"{what} → {describe(res.matched_id)}",
                zone=self.scene.pickup_zone if self.scene else None,
            ))
        replace = (standing_mode == "replace") or _looks_like_standing_replace(user_text)
        # 有现行规则且一句话给出完整去向交换 → 也视为 replace
        if (not replace and standing_mode != "append" and self.standing_desc
                and len(rules) >= 1 and any(m in (user_text or "") for m in ("现在把", "改成", "换成"))):
            replace = True
        summary = "；".join(r.description for r in rules)
        if replace:
            reply = (f"收到，已停止旧规则并换成：{summary}。"
                     f"新来的零件会按新规则处理，可以随时再说'再加一条'或'全部停止'。")
        else:
            reply = (f"收到，持续规则已更新：{summary}。新来的零件会自动处理，"
                     f"可以随时调整、追加，或说'全部停止'。")
        return DialogueTurn(reply=reply, state=self.state, standing_rules=rules,
                            standing_replace=replace)

    def _duplicates_pending(self, task) -> bool:
        """追加任务是否只是当前待澄清任务的复述（避免展开后重复执行）。"""
        p = self._queue[0] if self._queue else None
        return bool(p and task.object_query == p.object_query
                    and task.target_query == p.target_query)

    # ---------------- 澄清回答 ----------------
    def _apply_clarification(self, intent: UserIntent):
        p = self._queue[0]
        if p.clarify_kind == "object":
            if intent.select_all and p.candidates:
                # "都移过去"：把当前任务按候选展开为多个任务
                expanded = [
                    _PendingTask(action=p.action,
                                 object_query=ObjectQuery(object_id=c["id"]),
                                 target_query=p.target_query)
                    for c in p.candidates
                ]
                self._queue = expanded + self._queue[1:]
            elif intent.object_query:
                merged = p.object_query.model_copy(
                    update={k: v for k, v in intent.object_query.model_dump().items() if v})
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

    # ---------------- 队列解析 ----------------
    def _resolve_queue(self, snapshot: list[dict]) -> DialogueTurn:
        goals: list[TaskGoal] = []
        notes: list[str] = []
        question = ""
        # 本轮已认领对象：后续任务的"剩下的/所有"不再匹配它们
        claimed = {p.object_id for p in self._queue if p.object_id}

        while self._queue:
            p = self._queue[0]
            # -- 物体 --
            if p.object_id is None:
                res = resolve_object(p.object_query, snapshot, exclude_ids=claimed,
                                     prefer_grasped=p.action != ActionType.PICK)
                if p.all_matching and res.status != ResolutionStatus.NOT_FOUND:
                    hits = res.candidates or []
                    if res.matched_id:
                        hits = [{"id": res.matched_id}]
                    expanded = [
                        _PendingTask(action=p.action,
                                     object_query=ObjectQuery(object_id=c["id"]),
                                     target_query=p.target_query)
                        for c in hits
                    ]
                    self._queue = expanded + self._queue[1:]
                    continue
                if res.status == ResolutionStatus.NOT_FOUND:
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
                claimed.add(p.object_id)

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
                if p.target_query is None:
                    p.clarify_kind = "target"
                    question = "你希望我放进哪个盒子？左边的灰色盒子还是右边的黄色盒子？"
                    break
                res = resolve_target(p.target_query, snapshot)
                if res.status == ResolutionStatus.NOT_FOUND:
                    notes.append("我没有找到符合描述的容器，先跳过这一项")
                    self._queue.pop(0)
                    continue
                if res.status == ResolutionStatus.AMBIGUOUS:
                    p.clarify_kind = "target"
                    question = "你希望我放进哪个盒子？左边的灰色盒子还是右边的黄色盒子？"
                    break
                p.target_id = res.matched_id

            goals.append(TaskGoal(p.action, p.object_id, p.target_id))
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
                elif g.target_id:
                    d = f"把{describe(g.object_id)}放入{describe(g.target_id)}"
                else:
                    d = f"抓取{describe(g.object_id)}"
                descs.append(d)
            parts.append("好的。我将依次" + "，然后".join(descs) if len(descs) > 1
                         else f"好的。我将{descs[0]}")
        parts.extend(notes)
        if question:
            parts.append(question)
            self.state = DialogueState.WAITING_CLARIFICATION
            self._last_question = question
        else:
            self.state = (DialogueState.READY_TO_EXECUTE if goals else DialogueState.IDLE)
            self._last_question = ""
        reply = "。".join(x.rstrip("。") for x in parts) + "。" if parts else "好的。"
        return DialogueTurn(reply=reply, state=self.state, goals=goals)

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
                return DialogueTurn(reply="收到，停止全部持续任务。", state=self.state,
                                    control="cancel")
            what = (self._COLOR_CN.get(intent.object_query.color, "")
                    + ("零件" if self.scene and self.scene.key == "conveyor" else "物体"))
            return DialogueTurn(reply=f"收到，不再处理{what}，其余持续任务继续。",
                                state=self.state, control="stop_rule",
                                rule_query=intent.object_query)
        ack = {"pause": "先暂停当前动作。", "resume": "继续执行。",
               "cancel": "取消当前任务。", "modify": "按新的要求调整。"}[intent.control.value]
        return DialogueTurn(reply=f"收到，{ack}", state=self.state,
                            control=intent.control.value, patch_target_id=patch_id)

    def reset(self):
        """任务级复位：清空待办队列与澄清状态；对话历史保留（指代消解需要）。"""
        self.state = DialogueState.IDLE
        self._queue = []
        self._last_question = ""

    def clear_history(self):
        """场景重置时调用：历史里的场景事实已失效，一并清除。"""
        self.history.clear()
