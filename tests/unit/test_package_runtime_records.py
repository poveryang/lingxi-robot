"""PACKAGE-05：inspect 逐件实时追溯记录。"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import lingxi.execution.package_runtime as runtime
from lingxi.execution.orchestrator import Orchestrator
from lingxi.skills.base import ControlHandle


def test_inspect_one_package_appends_records_incrementally(monkeypatch):
    calls = {"n": 0}
    records = deque(maxlen=64)
    growth: list[int] = []

    def trace_append(row: dict):
        records.append(dict(row))
        growth.append(len(records))

    def fake_inspect(
        _session,
        *,
        object_id: str,
        photo_dir=None,
        routed_bin: str = "inspect_only",
        trace_append=None,
    ):
        calls["n"] += 1
        row = {
            "id": f"PKG-{calls['n']:03d}",
            "object_id": object_id,
            "is_ng": False,
            "result": "OK",
            "routed_bin": routed_bin,
            "photo_path": f"/tmp/{object_id}.png",
        }
        if callable(trace_append):
            trace_append(dict(row))
        return SimpleNamespace(
            success=True,
            phase="done",
            message="ok",
            error_code=None,
            trace_row=row,
        )

    monkeypatch.setattr(runtime, "inspect", fake_inspect)
    session = object()
    for oid in ("package_01", "package_02", "package_03"):
        out = runtime.inspect_one_package(
            session,
            object_id=oid,
            trace_append=trace_append,
        )
        assert out["success"] is True
        assert out["trace_row"]["object_id"] == oid

    assert growth == [1, 2, 3]
    assert len(records) == 3


def test_orchestrator_package_trace_records_bounded_and_panel_aliases():
    session = MagicMock()
    session.control = ControlHandle()
    session.step_listeners = []
    session.world = MagicMock()
    session.world.snapshot.return_value = []
    session.world.grasped_id.return_value = None
    session.world.learned_guest_ids = set()
    session.get_frame_generation.return_value = 1
    session.capture_frame = MagicMock()
    session.recording = False
    session.frames = []
    session.base_env = MagicMock()

    orch = Orchestrator(session, continuous=False, auto_start=False)
    orch._reset_package_trace_locked()

    growth = []
    for idx in range(3):
        orch._append_package_trace_record(
            {
                "id": f"PKG-{idx + 1:03d}",
                "object_id": f"package_{idx + 1:02d}",
                "is_ng": False,
                "result": "OK",
                "routed_bin": "inspect_only",
                "photo_path": None,
            }
        )
        growth.append(len(orch.package_trace_records))
    assert growth == [1, 2, 3]

    for idx in range(100):
        orch._append_package_trace_record(
            {
                "id": f"PKG-X{idx:03d}",
                "object_id": "package_01",
                "is_ng": False,
                "result": "OK",
                "routed_bin": "inspect_only",
                "photo_path": None,
            }
        )
    assert len(orch.package_trace_records) == 64
    assert len(orch.trace_records) == 64
    assert len(orch.package_trace_rows) == 64
