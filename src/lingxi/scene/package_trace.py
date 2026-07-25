"""PACKAGE 追溯号分配与运行记录结构。"""

from __future__ import annotations

from lingxi.scene.catalog import PACKAGE_IDS

PACKAGE_TRACE_ID_BY_OBJECT = {
    oid: f"PKG-{idx:03d}" for idx, oid in enumerate(PACKAGE_IDS, start=1)
}


def trace_id_for_object(object_id: str) -> str:
    """返回成品包装的系统分配追溯号（系统分配，非 OCR/读码）。"""
    if object_id not in PACKAGE_TRACE_ID_BY_OBJECT:
        raise KeyError(f"未知 package 对象: {object_id}")
    return PACKAGE_TRACE_ID_BY_OBJECT[object_id]


def build_trace_row(
    *,
    object_id: str,
    is_ng: bool,
    routed_bin: str,
    photo_path: str | None,
) -> dict:
    """构造 PACKAGE-03 面板可消费的单盒结构化记录。"""
    return {
        "id": trace_id_for_object(object_id),
        "object_id": object_id,
        "is_ng": bool(is_ng),
        "result": "NG" if bool(is_ng) else "OK",
        "routed_bin": routed_bin,
        "photo_path": photo_path,
    }


def summarize_trace_rows(rows: list[dict]) -> dict:
    """按 result 汇总 OK/NG 计数。"""
    ok_count = sum(1 for row in rows if row.get("result") == "OK")
    ng_count = sum(1 for row in rows if row.get("result") == "NG")
    return {"ok_count": int(ok_count), "ng_count": int(ng_count)}
