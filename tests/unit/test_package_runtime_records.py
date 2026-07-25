"""PACKAGE-04：运行时无中转路径与实时追溯记录。"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

import lingxi.execution.package_runtime as runtime
from lingxi.execution.orchestrator import Orchestrator
from lingxi.skills.base import ControlHandle


class _DummyWorld:
    def __init__(self):
        self._held = None

    def grasped_id(self):
        return self._held

    def is_grasped(self, object_id: str):
        return self._held == object_id

    def containment(self, object_id: str):
        return None

    def positions(self):
        return {
            "package_01": np.array([0.0, 0.0, 0.05]),
            "package_02": np.array([0.0, 0.0, 0.05]),
            "package_03": np.array([0.0, 0.0, 0.05]),
        }


class _DummySession:
    def __init__(self):
        self.world = _DummyWorld()
        self.env = SimpleNamespace(
            unwrapped=SimpleNamespace(scene=SimpleNamespace(sensors={"hand_camera": object()}))
        )

    def open_gripper(self):
        self.world._held = None

    def settle(self, _n=0):
        return None

    def capture_frame(self):
        return None


def _ok_result():
    return SimpleNamespace(success=True, phase="done", message="ok", error_code=None)


def test_runtime_each_qc_without_staging_skips_platform_and_appends_incrementally(
    monkeypatch, tmp_path: Path
):
    session = _DummySession()
    trace_records = deque(maxlen=64)
    counts: list[int] = []

    def fake_pick(sess, object_id, **_kwargs):
        sess.world._held = object_id
        return _ok_result()

    def fake_place_in(sess, object_id, target_id, **_kwargs):
        if sess.world._held != object_id:
            return SimpleNamespace(
                success=False, phase="failed", message="not holding", error_code=None
            )
        sess.world._held = None
        return _ok_result()

    def trace_append(row: dict):
        trace_records.append(dict(row))
        counts.append(len(trace_records))

    monkeypatch.setattr(runtime, "pick", fake_pick)
    monkeypatch.setattr(runtime, "place_in", fake_place_in)
    monkeypatch.setattr(runtime, "_hand_to_tcp", lambda _base: object())
    monkeypatch.setattr(runtime, "capture_hand_rgb", lambda _env, _cam: np.zeros((32, 32, 3), dtype=np.uint8))
    monkeypatch.setattr(runtime, "default_roi_rect", lambda _shape: (2, 2, 20, 20))
    monkeypatch.setattr(
        runtime,
        "save_package_photo",
        lambda _img, photo_dir, oid, **_kwargs: Path(photo_dir) / f"{oid}.png",
    )

    def _unexpected_platform_call(*_args, **_kwargs):
        raise AssertionError("staging=None 时不应调用平台中转路径")

    monkeypatch.setattr(runtime, "_place_on_platform_at", _unexpected_platform_call)

    result = runtime.run_package_qc_cycle(
        session,
        photo_dir=tmp_path,
        process={
            "staging": None,
            "each": True,
            "inspect": "photo",
            "route": {"ng": "ng_bin_01", "default": "ok_bin_01"},
        },
        package_ids=("package_01", "package_02", "package_03"),
        trace_append=trace_append,
    )

    assert counts == [1, 2, 3]
    assert len(trace_records) == 3
    assert result["summary"]["n_total"] == 3
    for row in result["boxes"]:
        assert row["steps"]["place_to_inspect"]["success"] is True
        assert row["steps"]["place_to_inspect"]["phase"] == "skipped"
        assert row["steps"]["pick_from_inspect"]["success"] is True
        assert row["steps"]["pick_from_inspect"]["phase"] == "skipped"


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
                "routed_bin": "ok_bin_01",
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
                "routed_bin": "ok_bin_01",
                "photo_path": None,
            }
        )
    assert len(orch.package_trace_records) == 64
    assert len(orch.trace_records) == 64
    assert len(orch.package_trace_rows) == 64
