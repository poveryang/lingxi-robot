"""歧义解析器：确定性匹配，LLM 无权挑选对象。

匹配对象数量 = 0 → NOT_FOUND
匹配对象数量 = 1 → RESOLVED
匹配对象数量 > 1 → AMBIGUOUS（必须询问）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from lingxi.agent.schemas import ObjectQuery, TargetQuery
from lingxi.scene.catalog import is_ng


class ResolutionStatus(str, Enum):
    RESOLVED = "resolved"
    NOT_FOUND = "not_found"
    AMBIGUOUS = "ambiguous"


@dataclass
class Resolution:
    status: ResolutionStatus
    matched_id: Optional[str] = None
    candidates: list[dict] = field(default_factory=list)


def _match_entry(entry: dict, **conditions) -> bool:
    attrs = entry["attributes"]
    for key, expected in conditions.items():
        if expected is None:
            continue
        if attrs.get(key) != expected:
            return False
    return True


def resolve_object(query: ObjectQuery, snapshot: list[dict],
                   exclude_ids: Optional[set] = None,
                   prefer_grasped: bool = False) -> Resolution:
    """在场景图中匹配可抓取物体。exclude_ids：本轮已被前序任务认领的对象。

    prefer_grasped（place 类动作）：夹爪中的匹配对象直接命中——"拿起X"后接
    "放进Y"天然指手里这个（2026-07-17 用户实测：曾被 grasped 过滤判为找不到）；
    pick 动作保持排除（"再拿一个红色的"应匹配没拿着的那个）。"""
    if query.object_id:
        hits = [e for e in snapshot if e["id"] == query.object_id
                and "pickable" in e["affordances"]]
    else:
        hits = [e for e in snapshot
                if "pickable" in e["affordances"]
                and _match_entry(e, color=query.color, shape=query.shape)
                and (query.category is None or e["category"] == query.category)]
        grasped = [e for e in hits if e["state"].get("grasped")]
        if prefer_grasped and grasped:
            return _to_resolution(grasped)
        hits = [e for e in hits if not e["state"].get("grasped")]
        if query.on_table is True:      # 桌面上（不在任何容器内）
            hits = [e for e in hits if e["state"].get("inside") is None]
        elif query.on_table is False:   # 在某个容器内
            hits = [e for e in hits if e["state"].get("inside") is not None]
        if query.is_ng is not None:
            hits = [e for e in hits if is_ng(e["id"]) is bool(query.is_ng)]
        if exclude_ids:
            hits = [e for e in hits if e["id"] not in exclude_ids]
    return _to_resolution(hits)


def resolve_reference(query: ObjectQuery, snapshot: list[dict],
                      exclude_id: Optional[str] = None) -> Resolution:
    """解析 place_on/place_next_to 的参照物体：可为可抓物或容器，排除被移动对象自身。"""
    if query.object_id:
        hits = [e for e in snapshot if e["id"] == query.object_id]
    else:
        hits = [e for e in snapshot
                if not e["state"].get("grasped")
                and _match_entry(e, color=query.color)
                and (query.shape is None or e["attributes"].get("shape") == query.shape)
                and (query.category is None or e["category"] == query.category)]
    hits = [e for e in hits if e["id"] != exclude_id]
    return _to_resolution(hits)


def resolve_target(query: TargetQuery, snapshot: list[dict]) -> Resolution:
    """在场景图中匹配容器。"""
    if query.target_id:
        hits = [e for e in snapshot if e["id"] == query.target_id
                and "container" in e["affordances"]]
    else:
        hits = [e for e in snapshot
                if "container" in e["affordances"]
                and _match_entry(e, position_hint=query.position_hint, color=query.color)]
    return _to_resolution(hits)


def _to_resolution(hits: list[dict]) -> Resolution:
    if not hits:
        return Resolution(ResolutionStatus.NOT_FOUND)
    if len(hits) == 1:
        return Resolution(ResolutionStatus.RESOLVED, matched_id=hits[0]["id"])
    return Resolution(ResolutionStatus.AMBIGUOUS, candidates=hits)


from lingxi.scene.catalog import CN_NAMES as CN_NAME  # noqa: E402


def describe(entry_or_id) -> str:
    oid = entry_or_id if isinstance(entry_or_id, str) else entry_or_id["id"]
    return CN_NAME.get(oid, oid)
