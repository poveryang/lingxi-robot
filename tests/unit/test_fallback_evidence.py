"""CONV-01：fallback 口径与 raw→track→binding→fallback 证据链。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from lingxi.agent.schemas import ObjectQuery
from lingxi.perception.rgbd import Detection
from lingxi.perception.world import (
    FALLBACK_LOG_EVERY,
    PerceivedWorldModel,
    point_in_camera_fov,
)


class _FakeLogger:
    def __init__(self):
        self.events: list[tuple[str, str, dict]] = []

    def log(self, source: str, kind: str, **fields):
        self.events.append((source, kind, fields))


class _FakePerceptor:
    def __init__(self, dets: list[Detection] | None = None):
        self.dets = list(dets or [])
        self.depth_m = np.zeros((48, 64), dtype=np.float32)
        self.rgb = np.zeros((48, 64, 3), dtype=np.uint8)

    def capture(self):
        return SimpleNamespace(
            detections=list(self.dets),
            depth_m=self.depth_m,
            rgb=self.rgb,
            camera_pose=np.eye(4),
            intrinsic=np.eye(3),
        )


class _FakeEnv:
    def __init__(self, objects: dict[str, object], *, off_scene: set[str] | None = None,
                 recycled: set[str] | None = None):
        self.objects = objects
        self._tick = 2000
        self._off = set(off_scene or ())
        self._recycled = set(recycled or ())

    def spawn_events(self):
        return []

    def recycled_parts(self):
        return set(self._recycled)

    def off_scene_parts(self):
        return set(self._off) | set(self._recycled)


def _add_camera(env, *, width=64, height=48):
    E = np.eye(4, dtype=np.float64)[None]
    K = np.array([[40.0, 0.0, width / 2],
                  [0.0, 40.0, height / 2],
                  [0.0, 0.0, 1.0]], dtype=np.float64)[None]
    camera = SimpleNamespace(
        get_extrinsic_matrix=lambda: E,
        get_intrinsic_matrix=lambda: K,
    )
    env.scene = SimpleNamespace(
        sensors={"front_camera": SimpleNamespace(camera=camera)})
    return E[0], K[0]


def _pose(x, y, z=0.03):
    return SimpleNamespace(sp=SimpleNamespace(p=np.array([x, y, z], dtype=np.float64)))


def _make_pwm(env, logger=None) -> PerceivedWorldModel:
    from lingxi.perception.binding import TrackBinding
    from lingxi.perception.tracker import MultiObjectTracker

    pwm = PerceivedWorldModel.__new__(PerceivedWorldModel)
    pwm.env = env
    pwm.logger = logger
    pwm.scene_key = "conveyor"
    pwm._requested_backend = "hsv"
    pwm._active_backend = "hsv"
    pwm._zero_detect_streak = 0
    pwm._capture_failed_once = False
    pwm._viz_lock = __import__("threading").Lock()
    pwm._viz = None
    pwm._last_fallback_count = 0
    pwm._last_out_of_fov_count = 0
    pwm._last_fallback_set = frozenset()
    pwm._fallback_log_cooldown = 0
    pwm._tracker = MultiObjectTracker(allow_multi=True)
    pwm._binding = TrackBinding(scene_key="conveyor")
    pwm._hsv = _FakePerceptor()
    pwm._model = None
    pwm.last_low_conf = []
    pwm.last_pipeline_evidence = {}
    pwm.last_stage_timing_ms = {}
    pwm._placed_at_tick = {}
    pwm._last_truth_positions = {}
    return pwm


@pytest.fixture
def patch_viz(monkeypatch):
    """跳过 annotate（假帧无相机语义），只验证证据链。"""
    import lingxi.perception.world as world_mod

    monkeypatch.setattr(
        world_mod, "annotate",
        lambda frame, assigned, header="", **kw: np.zeros(
            (48, 64, 3), dtype=np.uint8))
    monkeypatch.setattr(
        world_mod, "depth_colormap",
        lambda d: np.zeros((48, 64, 3), dtype=np.uint8))

    def _fake_annotate_depth(depth_img, frame, assigned, **kw):
        return np.zeros((48, 64, 3), dtype=np.uint8)

    import lingxi.perception.rgbd as rgbd
    monkeypatch.setattr(rgbd, "annotate_depth", _fake_annotate_depth)


def _run_positions(pwm, truth: dict[str, np.ndarray], monkeypatch):
    from lingxi.scene import world_model as wm
    import lingxi.perception.world as world_mod

    monkeypatch.setattr(
        wm.WorldModel, "positions",
        lambda self: {k: v.copy() for k, v in truth.items()})
    return world_mod.PerceivedWorldModel.positions(pwm)


def test_park_recycled_not_counted_as_miss(monkeypatch, patch_viz):
    logger = _FakeLogger()
    env = _FakeEnv(
        {
            "part_padlock_01": SimpleNamespace(pose=_pose(0.05, 0.0)),
            "part_clamp_01": SimpleNamespace(pose=_pose(3.0, 3.0)),
            "defect_bin_01": SimpleNamespace(pose=_pose(-0.28, -0.48, 0.0)),
            "good_bin_01": SimpleNamespace(pose=_pose(-0.28, 0.48, 0.0)),
        },
        off_scene={"part_clamp_01"},
        recycled={"part_clamp_01"},
    )
    pwm = _make_pwm(env, logger)
    pwm._hsv = _FakePerceptor([])
    pwm.grasped_id = lambda: None
    truth = {
        "part_padlock_01": np.array([0.05, 0.0, 0.03]),
        "part_clamp_01": np.array([3.0, 3.0, 0.05]),
        "defect_bin_01": np.array([-0.28, -0.48, 0.0]),
        "good_bin_01": np.array([-0.28, 0.48, 0.0]),
    }
    out = _run_positions(pwm, truth, monkeypatch)
    ev = pwm.last_pipeline_evidence
    assert "part_clamp_01" in ev["off_scene_skipped"]
    assert "part_clamp_01" not in ev["fallback_misses"]
    assert "part_padlock_01" in ev["fallback_misses"]
    assert ev["perception_ok"] is False
    assert out["part_padlock_01"] is not None
    assert any(k == "object_unbound" for _, k, _ in logger.events)
    fb = next(f for _, k, f in logger.events if k == "object_unbound")
    assert "n_raw" in fb and "n_tracks" in fb and "n_bound" in fb


def test_fallback_rate_limit_same_set(monkeypatch, patch_viz):
    logger = _FakeLogger()
    env = _FakeEnv(
        {
            "part_padlock_01": SimpleNamespace(pose=_pose(0.05, 0.0)),
            "defect_bin_01": SimpleNamespace(pose=_pose(-0.28, -0.48, 0.0)),
            "good_bin_01": SimpleNamespace(pose=_pose(-0.28, 0.48, 0.0)),
        },
    )
    pwm = _make_pwm(env, logger)
    pwm._hsv = _FakePerceptor([])
    pwm.grasped_id = lambda: None
    truth = {
        "part_padlock_01": np.array([0.05, 0.0, 0.03]),
        "defect_bin_01": np.array([-0.28, -0.48, 0.0]),
        "good_bin_01": np.array([-0.28, 0.48, 0.0]),
    }
    for _ in range(FALLBACK_LOG_EVERY + 2):
        _run_positions(pwm, truth, monkeypatch)
    fallbacks = [e for e in logger.events if e[1] == "object_unbound"]
    assert 2 <= len(fallbacks) <= 3, len(fallbacks)


def test_grasp_does_not_count_as_perception_success(monkeypatch, patch_viz):
    logger = _FakeLogger()
    env = _FakeEnv(
        {
            "part_padlock_01": SimpleNamespace(pose=_pose(0.05, 0.0)),
            "part_padlock_02": SimpleNamespace(pose=_pose(0.05, -0.2)),
            "defect_bin_01": SimpleNamespace(pose=_pose(-0.28, -0.48, 0.0)),
            "good_bin_01": SimpleNamespace(pose=_pose(-0.28, 0.48, 0.0)),
        },
    )
    pwm = _make_pwm(env, logger)
    pwm._hsv = _FakePerceptor([])
    pwm.grasped_id = lambda: "part_padlock_01"
    truth = {
        "part_padlock_01": np.array([0.05, 0.0, 0.12]),
        "part_padlock_02": np.array([0.05, -0.2, 0.03]),
        "defect_bin_01": np.array([-0.28, -0.48, 0.0]),
        "good_bin_01": np.array([-0.28, 0.48, 0.0]),
    }
    _run_positions(pwm, truth, monkeypatch)
    ev = pwm.last_pipeline_evidence
    assert ev["grasped"] == "part_padlock_01"
    assert "part_padlock_02" in ev["fallback_misses"]
    assert ev["perception_ok"] is False


def test_raw_track_binding_fallback_chain_when_detected(monkeypatch, patch_viz):
    logger = _FakeLogger()
    env = _FakeEnv(
        {
            "part_padlock_01": SimpleNamespace(pose=_pose(0.05, -1.30)),
            "defect_bin_01": SimpleNamespace(pose=_pose(-0.28, -0.48, 0.0)),
            "good_bin_01": SimpleNamespace(pose=_pose(-0.28, 0.48, 0.0)),
        },
    )
    env.spawn_events = lambda: [(1, "part_padlock_01")]
    pwm = _make_pwm(env, logger)
    det = Detection(
        color=None, shape="padlock",
        position=np.array([0.05, -1.30, 0.03]), confidence=0.9,
    )
    pwm._hsv = _FakePerceptor([det])
    pwm.grasped_id = lambda: None
    truth = {
        "part_padlock_01": np.array([0.05, -1.30, 0.03]),
        "defect_bin_01": np.array([-0.28, -0.48, 0.0]),
        "good_bin_01": np.array([-0.28, 0.48, 0.0]),
    }
    _run_positions(pwm, truth, monkeypatch)
    ev = pwm.last_pipeline_evidence
    assert len(ev["raw_detections"]) == 1
    assert len(ev["tracks"]) >= 1
    assert "part_padlock_01" in ev["bound"]
    assert ev["fallback_misses"] == []
    assert ev["perception_ok"] is True


def test_point_in_camera_fov_boundary_is_pure_geometry():
    env = _FakeEnv({})
    E, K = _add_camera(env)
    assert point_in_camera_fov(np.array([0.0, 0.0, 1.0]), E, K, (48, 64))
    assert not point_in_camera_fov(np.array([2.0, 0.0, 1.0]), E, K, (48, 64))
    assert not point_in_camera_fov(np.array([0.0, 0.0, -1.0]), E, K, (48, 64))


def test_fov_outside_skipped_but_inside_miss_is_not_hidden(monkeypatch, patch_viz):
    env = _FakeEnv({
        "part_padlock_01": SimpleNamespace(pose=_pose(0.0, 0.0, 1.0)),
        "part_clamp_01": SimpleNamespace(pose=_pose(2.0, 0.0, 1.0)),
    })
    _add_camera(env)
    pwm = _make_pwm(env)
    pwm._hsv = _FakePerceptor([])
    pwm.grasped_id = lambda: None
    truth = {
        "part_padlock_01": np.array([0.0, 0.0, 1.0]),
        "part_clamp_01": np.array([2.0, 0.0, 1.0]),
    }
    _run_positions(pwm, truth, monkeypatch)
    ev = pwm.last_pipeline_evidence
    assert ev["fallback_misses"] == ["part_padlock_01"]
    assert ev["out_of_fov_skipped"] == ["part_clamp_01"]
    assert ev["perception_ok"] is False
    assert "FOV-skip: 1" in pwm._viz_header()


def test_fifo_class_mismatch_is_reported_as_in_fov_miss(monkeypatch, patch_viz):
    env = _FakeEnv({
        "part_padlock_01": SimpleNamespace(pose=_pose(0.0, 0.1, 1.0)),
        "part_clamp_01": SimpleNamespace(pose=_pose(0.0, -0.1, 1.0)),
    })
    env.spawn_events = lambda: [
        (100, "part_padlock_01"), (1990, "part_clamp_01")]
    _add_camera(env)
    pwm = _make_pwm(env)
    pwm._hsv = _FakePerceptor([
        Detection(None, np.array([0.0, 0.1, 1.0]), shape="clamp", confidence=0.9),
        Detection(None, np.array([0.0, -0.1, 1.0]), shape="clamp", confidence=0.9),
    ])
    pwm.grasped_id = lambda: None
    truth = {
        "part_padlock_01": np.array([0.0, 0.1, 1.0]),
        "part_clamp_01": np.array([0.0, -0.1, 1.0]),
    }
    _run_positions(pwm, truth, monkeypatch)
    ev = pwm.last_pipeline_evidence
    assert ev["bound"] == []
    assert ev["fallback_misses"] == ["part_clamp_01", "part_padlock_01"]
    assert ev["out_of_fov_skipped"] == []
    reasons = ev["binding"]["candidate_reasons"]
    assert reasons[0][0] == "class_mismatch"
    assert reasons[0][1] == "kinematic_upper_bound"


def test_standing_detection_decision_uses_model_position_and_records_error():
    env = _FakeEnv({})
    env.layout = SimpleNamespace(
        station_y=0.0, belt_x_center=0.05, belt_x_half=0.12)
    pwm = _make_pwm(env)
    pwm._active_backend = "model"
    pwm._last_truth_positions = {
        "part_padlock_01": np.array([0.05, 0.01, 0.04]),
        "part_clamp_01": np.array([0.05, 0.01, 0.04]),
    }
    pwm.last_pipeline_evidence = {
        "ts": 123.5,
        # 身份绑定故意给错；检测直驱解析不得读取这个 PID。
        "bound": ["part_padlock_02"],
        "tracker_input_detections": [{
            "color": None,
            "shape": "padlock",
            "position": [0.06, 0.0, 0.041],
            "confidence": 0.93,
        }],
    }

    decision = pwm.standing_detection_decision(ObjectQuery(category="padlock"))

    assert decision is not None
    assert decision["perception_source"] == "model"
    assert decision["object_id"] == "part_padlock_01"
    assert decision["detected_position"] == [0.06, 0.0, 0.041]
    assert decision["gt_position"] == [0.05, 0.01, 0.04]
    assert decision["position_error_cm"] == pytest.approx(1.4177447)


def test_standing_detection_decision_rejects_nearest_entity_beyond_six_cm():
    env = _FakeEnv({})
    env.layout = SimpleNamespace(
        station_y=0.0, belt_x_center=0.05, belt_x_half=0.12)
    pwm = _make_pwm(env)
    pwm._active_backend = "model"
    pwm._last_truth_positions = {
        "part_padlock_01": np.array([0.05, -0.07, 0.04]),
    }
    pwm.last_pipeline_evidence = {
        "tracker_input_detections": [{
            "color": None, "shape": "padlock", "position": [0.05, 0.0, 0.04],
            "confidence": 0.99,
        }],
    }

    assert pwm.standing_detection_decision(
        ObjectQuery(category="padlock")) is None


@pytest.mark.parametrize(
    ("query", "position"),
    [
        (ObjectQuery(category="clamp"), [0.06, 0.0, 0.041]),
        (ObjectQuery(category="padlock"), [0.06, 0.13, 0.041]),
    ],
)
def test_standing_detection_decision_waits_for_matching_station_detection(
        query, position):
    env = _FakeEnv({})
    env.layout = SimpleNamespace(
        station_y=0.0, belt_x_center=0.05, belt_x_half=0.12)
    pwm = _make_pwm(env)
    pwm._active_backend = "model"
    pwm._last_truth_positions = {
        "part_padlock_01": np.array([0.05, 0.01, 0.04]),
    }
    pwm.last_pipeline_evidence = {
        "tracker_input_detections": [{
            "color": None, "shape": "padlock", "position": position,
            "confidence": 0.99,
        }],
    }

    assert pwm.standing_detection_decision(query) is None
