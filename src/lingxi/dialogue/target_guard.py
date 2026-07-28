"""place_in 目标容器守卫：冲突/未证实的位置提示不得自行选盒。

LLM 只做语言→结构化翻译；多容器歧义由本模块确定性澄清。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from lingxi.agent.schemas import TargetQuery
from lingxi.dialogue.resolver import Resolution, ResolutionStatus, describe, resolve_target

# Schema 枚举 ↔ 表层词表（双语 token，非整句模板）
# 废料盒=流水线左盒旧称（播报名已改为物料盒，但旧话术仍须能定边）
_POSITION_TOKENS: dict[str, tuple[str, ...]] = {
    "left": ("left", "左", "废料盒", "废料"),
    "right": ("right", "右"),
}
_COLOR_TOKENS: dict[str, tuple[str, ...]] = {
    "gray": ("gray", "grey", "灰"),
    "yellow": ("yellow", "黄"),
}


@dataclass
class TargetGuardDecision:
    original: dict[str, Any]
    sanitized: TargetQuery
    duplicate_position_hint: bool = False
    conflict_position_hint: bool = False
    stripped_fields: list[str] = field(default_factory=list)
    candidate_count: int = 0
    clarify: bool = False
    matched_id: Optional[str] = None
    candidates: list[dict] = field(default_factory=list)
    reason: str = ""

    def log_fields(self) -> dict[str, Any]:
        """结构化日志字段（脱敏：仅 target 语义，无 prompt/key）。"""
        return {
            "target_original": self.original,
            "target_sanitized": self.sanitized.model_dump(exclude_none=True),
            "duplicate_position_hint": self.duplicate_position_hint,
            "conflict_position_hint": self.conflict_position_hint,
            "stripped_fields": list(self.stripped_fields),
            "candidate_count": self.candidate_count,
            "clarify": self.clarify,
            "matched_id": self.matched_id,
            "candidate_ids": [c.get("id") for c in self.candidates],
            "reason": self.reason,
        }


def evidence_corpus(user_text: str, history: list[dict] | None = None) -> str:
    """当前话轮 + 最近历史，供指代消解保留上文方位/颜色证据。"""
    parts = [user_text or ""]
    if history:
        for msg in list(history)[-6:]:
            parts.append(str(msg.get("content") or ""))
    return "\n".join(parts)


def field_evidenced(corpus: str, field: str, value: str | None) -> bool:
    if not value:
        return False
    if field == "target_id":
        return value in corpus
    tokens = (
        _POSITION_TOKENS.get(value) if field == "position_hint"
        else _COLOR_TOKENS.get(value) if field == "color"
        else None
    )
    if not tokens:
        return False
    lower = corpus.lower()
    for token in tokens:
        if token.isascii():
            if token.lower() in lower:
                return True
        elif token in corpus:
            return True
    return False


def _evidenced_query(query: TargetQuery, corpus: str) -> TargetQuery:
    return TargetQuery(
        position_hint=(
            query.position_hint
            if field_evidenced(corpus, "position_hint", query.position_hint)
            else None
        ),
        color=(
            query.color if field_evidenced(corpus, "color", query.color) else None
        ),
        target_id=(
            query.target_id
            if field_evidenced(corpus, "target_id", query.target_id)
            else None
        ),
    )


def _hit_count(res: Resolution) -> int:
    if res.matched_id:
        return 1
    return len(res.candidates)


def target_clarify_question(candidates: list[dict]) -> str:
    """多容器澄清：候选展示左右/颜色（CN_NAMES 已含）。"""
    if len(candidates) >= 2:
        names = "还是".join(describe(c) for c in candidates)
        return f"你希望我放进哪个盒子？{names}？"
    return "你希望我放进哪个盒子？"


def sanitize_target_query(
    query: Optional[TargetQuery],
    *,
    user_text: str,
    snapshot: list[dict],
    history: list[dict] | None = None,
    duplicate_position_hint: bool = False,
    conflict_position_hint: bool = False,
) -> TargetGuardDecision:
    """去掉冲突/未证实且会误消歧的容器条件，交 resolver 判定。"""
    original = query.model_dump(mode="json", exclude_none=True) if query else {}
    working = query.model_copy() if query is not None else TargetQuery()
    stripped: list[str] = []
    reason = "as_parsed"

    if duplicate_position_hint or conflict_position_hint:
        if working.position_hint is not None:
            stripped.append("position_hint")
            working.position_hint = None
        reason = "duplicate_or_conflict_position_hint"

    corpus = evidence_corpus(user_text, history)
    evidenced = _evidenced_query(working, corpus)

    full_res = resolve_target(working, snapshot)
    base_res = resolve_target(evidenced, snapshot)

    # 仅当「未证实字段」把多候选压成唯一命中时丢弃它们；指代可走历史证据。
    if (
        full_res.status == ResolutionStatus.RESOLVED
        and base_res.status == ResolutionStatus.AMBIGUOUS
    ):
        for name in ("position_hint", "color", "target_id"):
            if getattr(working, name) is not None and getattr(evidenced, name) is None:
                if name not in stripped:
                    stripped.append(name)
        working = evidenced
        final = base_res
        reason = (
            "duplicate_or_conflict_position_hint"
            if reason == "duplicate_or_conflict_position_hint"
            else "unevidenced_disambiguation"
        )
    else:
        if reason == "duplicate_or_conflict_position_hint":
            working = evidenced if stripped else working
            final = resolve_target(working, snapshot)
        else:
            final = full_res

    return TargetGuardDecision(
        original=original,
        sanitized=working,
        duplicate_position_hint=duplicate_position_hint,
        conflict_position_hint=conflict_position_hint,
        stripped_fields=stripped,
        candidate_count=_hit_count(final),
        clarify=final.status == ResolutionStatus.AMBIGUOUS,
        matched_id=final.matched_id,
        candidates=list(final.candidates),
        reason=reason,
    )
