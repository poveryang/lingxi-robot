"""PACKAGE 运行时工具：单件 inspect 原语封装（不含流程编排）。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from lingxi.skills.core import inspect


def inspect_one_package(
    session,
    *,
    object_id: str,
    photo_dir: Path | str | None = None,
    routed_bin: str = "inspect_only",
    trace_append: Optional[Callable[[dict], None]] = None,
) -> dict:
    """执行单件成品包装质检（腕拍+叠标+追溯记录）。"""
    result = inspect(
        session,
        object_id=object_id,
        photo_dir=photo_dir,
        routed_bin=routed_bin,
        trace_append=trace_append,
    )
    row = dict(getattr(result, "trace_row", {}) or {})
    return {
        "success": bool(result.success),
        "phase": result.phase,
        "message": result.message,
        "error_code": str(getattr(result, "error_code", None)),
        "trace_row": row if row else None,
        "photo_path": row.get("photo_path") if row else None,
    }
