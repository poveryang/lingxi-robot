"""PILLBOX-02B：追溯 ID 与运行记录结构单测。"""

from __future__ import annotations

from lingxi.scene.catalog import PILLBOX_IDS, is_ng
from lingxi.scene.pillbox_trace import (
    PILLBOX_TRACE_ID_BY_OBJECT,
    build_trace_row,
    summarize_trace_rows,
    trace_id_for_object,
)
from lingxi.simulation.pillbox_scene import NG_BIN_ID, OK_BIN_ID


def test_trace_id_assignment_is_deterministic():
    assert PILLBOX_TRACE_ID_BY_OBJECT == {
        "pillbox_01": "PB-001",
        "pillbox_02": "PB-002",
        "pillbox_03": "PB-003",
        "pillbox_04": "PB-004",
        "pillbox_05": "PB-005",
        "pillbox_06": "PB-006",
    }
    for oid in PILLBOX_IDS:
        assert trace_id_for_object(oid) == trace_id_for_object(oid)


def test_trace_rows_schema_and_summary_counts():
    rows = []
    for oid in PILLBOX_IDS:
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
