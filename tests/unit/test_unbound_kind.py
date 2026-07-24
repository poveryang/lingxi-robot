"""ISSUE-04：object_unbound 的子类字段 unbound_kind。"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from lingxi.perception.binding import TrackBinding
from lingxi.perception.rgbd import Detection
from lingxi.perception.tracker import MultiObjectTracker
from lingxi.perception.world import PerceivedWorldModel


class _CaptureLogger:
    def __init__(self):
        self.rows: list[dict] = []

    def log(self, source: str, kind: str, **fields):
        self.rows.append({"source": source, "kind": kind, **fields})


class _FakePerceptor:
    def __init__(self, dets: list[Detection] | None = None, *, error: Exception | None = None):
        self._dets = list(dets or [])
        self._error = error
        self.depth_m = np.zeros((48, 64), dtype=np.float32)
        self.rgb = np.zeros((48, 64, 3), dtype=np.uint8)

    def capture(self):
        if self._error is not None:
            raise self._error
        return SimpleNamespace(
            detections=list(self._dets),
            depth_m=self.depth_m,
            rgb=self.rgb,
            camera_pose=np.eye(4),
            intrinsic=np.eye(3),
        )


class _FakeEnv:
    def __init__(self, objects: dict[str, object], *, spawn=None):
        self.objects = objects
        self._tick = 2000
        self._spawn = list(spawn or [])

    def spawn_events(self):
        return list(self._spawn)

    def recycled_parts(self):
        return set()

    def off_scene_parts(self):
        return set()


def _pose(x, y, z=0.03):
    return SimpleNamespace(sp=SimpleNamespace(p=np.array([x, y, z], dtype=np.float64)))


def _make_pwm(env: _FakeEnv, logger: _CaptureLogger, *, active_backend: str) -> PerceivedWorldModel:
    pwm = PerceivedWorldModel.__new__(PerceivedWorldModel)
    pwm.env = env
    pwm.logger = logger
    pwm.scene_key = "conveyor"
    pwm._requested_backend = active_backend
    pwm._active_backend = active_backend
    pwm._zero_detect_streak = 0
    pwm._capture_failed_once = False
    pwm._viz_lock = threading.Lock()
    pwm._viz = None
    pwm._last_fallback_count = 0
    pwm._last_out_of_fov_count = 0
    pwm._last_fallback_set = frozenset()
    pwm._fallback_log_cooldown = 0
    pwm._tracker = MultiObjectTracker(allow_multi=True)
    pwm._binding = TrackBinding(scene_key="conveyor")
    pwm._hsv = _FakePerceptor([])
    pwm._model = _FakePerceptor([])
    pwm.last_low_conf = []
    pwm.last_pipeline_evidence = {}
    pwm.last_stage_timing_ms = {}
    pwm._placed_at_tick = {}
    pwm._last_truth_positions = {}
    pwm.learned_guest_ids = set()
    pwm.grasped_id = lambda: None
    return pwm


@pytest.fixture
def patch_viz(monkeypatch):
    import lingxi.perception.rgbd as rgbd
    import lingxi.perception.world as world_mod

    monkeypatch.setattr(
        world_mod, "annotate",
        lambda frame, assigned, header="", **kw: np.zeros((48, 64, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        world_mod, "depth_colormap",
        lambda d: np.zeros((48, 64, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        rgbd, "annotate_depth",
        lambda depth_img, frame, assigned, **kw: np.zeros((48, 64, 3), dtype=np.uint8),
    )


def _run_positions(pwm: PerceivedWorldModel, truth: dict[str, np.ndarray], monkeypatch):
    from lingxi.scene import world_model as wm
    import lingxi.perception.world as world_mod

    monkeypatch.setattr(
        wm.WorldModel, "positions",
        lambda self: {k: v.copy() for k, v in truth.items()},
    )
    return world_mod.PerceivedWorldModel.positions(pwm)


def test_t1_identity_underdetermined_when_bound_equals_tracks(monkeypatch, patch_viz):
    logger = _CaptureLogger()
    env = _FakeEnv(
        {
            "part_padlock_01": SimpleNamespace(pose=_pose(0.05, -1.30)),
            "part_padlock_02": SimpleNamespace(pose=_pose(0.05, -1.10)),
        },
        spawn=[(1, "part_padlock_01"), (2, "part_padlock_02")],
    )
    pwm = _make_pwm(env, logger, active_backend="model")
    pwm._model = _FakePerceptor([
        Detection(
            color=None,
            shape="padlock",
            position=np.array([0.05, -1.30, 0.03]),
            confidence=0.9,
        )
    ])
    truth = {
        "part_padlock_01": np.array([0.05, -1.30, 0.03]),
        "part_padlock_02": np.array([0.05, -1.10, 0.03]),
    }

    _run_positions(pwm, truth, monkeypatch)

    row = next(r for r in logger.rows if r["kind"] == "object_unbound")
    assert row["n_bound"] == row["n_tracks"] == 1
    assert row["unbound_kind"] == "identity_underdetermined"


def test_t2_detection_gap_when_bound_less_than_tracks(monkeypatch, patch_viz):
    logger = _CaptureLogger()
    env = _FakeEnv(
        {"part_padlock_01": SimpleNamespace(pose=_pose(0.05, -1.30))},
        spawn=[(1, "part_padlock_01")],
    )
    pwm = _make_pwm(env, logger, active_backend="model")
    pwm._model = _FakePerceptor([
        Detection(
            color=None,
            shape="clamp",
            position=np.array([0.05, -1.30, 0.03]),
            confidence=0.9,
        )
    ])
    truth = {"part_padlock_01": np.array([0.05, -1.30, 0.03])}

    _run_positions(pwm, truth, monkeypatch)

    row = next(r for r in logger.rows if r["kind"] == "object_unbound")
    assert row["n_tracks"] == 1
    assert row["n_bound"] == 0
    assert row["unbound_kind"] == "detection_gap"


def test_t3_detection_gap_when_raw_greater_than_tracks(monkeypatch, patch_viz):
    logger = _CaptureLogger()
    env = _FakeEnv(
        {
            "part_padlock_01": SimpleNamespace(pose=_pose(0.05, -1.30)),
            "part_padlock_02": SimpleNamespace(pose=_pose(0.05, -1.10)),
        },
        spawn=[(1, "part_padlock_01"), (2, "part_padlock_02")],
    )
    pwm = _make_pwm(env, logger, active_backend="model")
    pwm._model = _FakePerceptor([
        Detection(
            color=None,
            shape="padlock",
            position=np.array([0.05, -1.30, 0.03]),
            confidence=0.95,
        ),
        Detection(
            color=None,
            shape="padlock",
            position=np.array([0.05, -1.25, 0.03]),
            confidence=0.80,
        ),
    ])
    truth = {
        "part_padlock_01": np.array([0.05, -1.30, 0.03]),
        "part_padlock_02": np.array([0.05, -1.10, 0.03]),
    }

    _run_positions(pwm, truth, monkeypatch)

    row = next(r for r in logger.rows if r["kind"] == "object_unbound")
    assert row["n_raw"] > row["n_tracks"]
    assert row["n_bound"] == row["n_tracks"]  # 边界重叠：应优先归 detection_gap
    assert row["unbound_kind"] == "detection_gap"


def test_t4_no_object_unbound_log_when_no_miss(monkeypatch, patch_viz):
    logger = _CaptureLogger()
    env = _FakeEnv(
        {"part_padlock_01": SimpleNamespace(pose=_pose(0.05, -1.30))},
        spawn=[(1, "part_padlock_01")],
    )
    pwm = _make_pwm(env, logger, active_backend="model")
    pwm._model = _FakePerceptor([
        Detection(
            color=None,
            shape="padlock",
            position=np.array([0.05, -1.30, 0.03]),
            confidence=0.9,
        )
    ])
    truth = {"part_padlock_01": np.array([0.05, -1.30, 0.03])}

    _run_positions(pwm, truth, monkeypatch)

    assert all(r["kind"] != "object_unbound" for r in logger.rows)


def test_t5_global_fallback_keeps_kind_and_has_no_unbound_kind(monkeypatch, patch_viz):
    logger = _CaptureLogger()
    env = _FakeEnv({"part_padlock_01": SimpleNamespace(pose=_pose(0.05, 0.0))})
    pwm = _make_pwm(env, logger, active_backend="model")
    pwm._model = _FakePerceptor(error=RuntimeError("capture failed"))
    truth = {"part_padlock_01": np.array([0.05, 0.0, 0.03])}

    _run_positions(pwm, truth, monkeypatch)

    row = next(r for r in logger.rows if r["source"] == "perception")
    assert row["kind"] == "fallback"
    assert row["backend"] == "groundtruth"
    assert "unbound_kind" not in row
