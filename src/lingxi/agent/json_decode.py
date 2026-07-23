"""JSON 解码：检测对象内重复键，避免静默 last-wins。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


_DUP_MARKER = "__duplicate_keys__"


@dataclass
class DuplicateKeyInfo:
    """某对象路径上的重复键（values 按出现顺序）。"""

    path: str
    key: str
    values: list[Any]

    @property
    def conflict(self) -> bool:
        encoded = {json.dumps(v, sort_keys=True, default=str) for v in self.values}
        return len(encoded) > 1


@dataclass
class JsonLoadResult:
    data: Any
    duplicates: list[DuplicateKeyInfo] = field(default_factory=list)

    def duplicates_for(self, key: str) -> list[DuplicateKeyInfo]:
        return [d for d in self.duplicates if d.key == key]


def loads_preserving_duplicates(raw: str) -> JsonLoadResult:
    """json.loads，但记录并剥离对象内重复键（值暂取末次，供上层决定是否丢弃）。"""

    def pairs_hook(pairs: list[tuple[str, Any]]) -> dict:
        grouped: dict[str, list[Any]] = {}
        for k, v in pairs:
            grouped.setdefault(k, []).append(v)
        result: dict[str, Any] = {}
        marker: dict[str, list[Any]] = {}
        for k, vals in grouped.items():
            result[k] = vals[-1]
            if len(vals) > 1:
                marker[k] = vals
        if marker:
            result[_DUP_MARKER] = marker
        return result

    data = json.loads(raw, object_pairs_hook=pairs_hook)
    duplicates: list[DuplicateKeyInfo] = []
    _collect_duplicates(data, "", duplicates)
    return JsonLoadResult(data=data, duplicates=duplicates)


def _collect_duplicates(obj: Any, path: str, out: list[DuplicateKeyInfo]) -> None:
    if isinstance(obj, dict):
        marker = obj.pop(_DUP_MARKER, None)
        if isinstance(marker, dict):
            for k, vals in marker.items():
                full = f"{path}.{k}" if path else k
                out.append(DuplicateKeyInfo(path=full, key=k, values=list(vals)))
        for k, v in obj.items():
            child = f"{path}.{k}" if path else str(k)
            _collect_duplicates(v, child, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _collect_duplicates(v, f"{path}[{i}]", out)
