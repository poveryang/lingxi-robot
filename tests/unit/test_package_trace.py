"""PACKAGE-02B：追溯 ID 与运行记录结构单测。"""

from __future__ import annotations

from lingxi.scene.catalog import PACKAGE_IDS, is_ng
from lingxi.scene.package_trace import (
    PACKAGE_TRACE_ID_BY_OBJECT,
    build_trace_row,
    summarize_trace_rows,
    trace_id_for_object,
)
from lingxi.simulation.package_scene import NG_BIN_ID, OK_BIN_ID


def test_trace_id_assignment_is_deterministic():
    assert PACKAGE_TRACE_ID_BY_OBJECT == {
        "package_01": "PKG-001",
        "package_02": "PKG-002",
        "package_03": "PKG-003",
        "package_04": "PKG-004",
        "package_05": "PKG-005",
        "package_06": "PKG-006",
    }
    for oid in PACKAGE_IDS:
        assert trace_id_for_object(oid) == trace_id_for_object(oid)


def test_trace_rows_schema_and_summary_counts():
    rows = []
    for oid in PACKAGE_IDS:
        ng_flag = bool(is_ng(oid))
        rows.append(
            build_trace_row(
                object_id=oid,
                is_ng=ng_flag,
                routed_bin=NG_BIN_ID if ng_flag else OK_BIN_ID,
                photo_path=f"/tmp/{oid}.png",
            )
        )
    for row in rows:
        assert {"id", "object_id", "is_ng", "result", "routed_bin", "photo_path"} <= set(row)
        assert row["result"] in {"OK", "NG"}
        assert row["photo_path"].endswith(".png")

    summary = summarize_trace_rows(rows)
    assert summary["ok_count"] + summary["ng_count"] == 6
    assert summary["ng_count"] == 1
