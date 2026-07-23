"""UI-LEARN-01-B：在线学习状态纯模块。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lingxi.ui.learning_state import (
    DATASET_MIN_HOLDOUT,
    DATASET_MIN_VALID,
    FIXED_FRONT_DOMAIN,
    FRONT_HOLDOUT_MIN,
    FRONT_TRAIN_MIN,
    aggregate_learning_state,
    manifest_dataset_ready,
)


def _good_manifest(**overrides) -> dict:
    data = {
        "slug": "rubiks",
        "display_name": "魔方",
        "valid_frames": DATASET_MIN_VALID,
        "holdout_frames": DATASET_MIN_HOLDOUT,
        "front_train_frames": FRONT_TRAIN_MIN,
        "front_holdout_frames": FRONT_HOLDOUT_MIN,
        "front_camera_fixed": True,
        "front_labels_complete": True,
        "label_schema": "final_6_class_v2",
        "front_class_instances": {
            "gelatin_box": 10, "banana": 10, "apple": 10,
            "potted_meat_can": 10, "plate": 10, "rubiks": 10,
        },
        "camera_domains": ["desk_hand_camera_moving", FIXED_FRONT_DOMAIN],
        "faces_seen": [0, 1, 5],
        "training_label_source": "reconstruction",
        "recon_quality": {"mean": 0.96, "p10": 0.95, "n": 60, "pass": True},
        "rounds": [
            {"round": 0, "views_ok": 5, "n_views": 5},
            {"round": 1, "views_ok": 5, "n_views": 5},
            {"round": 2, "views_ok": 5, "n_views": 5},
        ],
    }
    data.update(overrides)
    return data


def _write_manifest(root: Path, slug: str, payload: dict | str) -> Path:
    d = root / f"enroll_{slug}"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "manifest.json"
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _ovd(*, learning: bool = True, slug: str = "rubiks", name: str = "魔方") -> dict:
    return {
        "object_id": "rubiks_01",
        "learning_requested": learning,
        "enroll_slug": slug,
        "enroll_display_name": name,
    }


def test_empty_even_if_historical_rubiks_data_exists(tmp_path):
    _write_manifest(tmp_path, "rubiks", _good_manifest())
    st = aggregate_learning_state(
        ovd={"label": None, "learning_requested": False},
        enrollment={},
        training={"launched_this_session": False},
        dataset_root=tmp_path,
    )
    assert st.phase == "empty"
    assert st.train_visible is False
    assert st.collect_visible is False


def test_target_ready_when_confirmed_but_no_qualifying_data(tmp_path):
    st = aggregate_learning_state(
        ovd=_ovd(),
        enrollment={"state": "idle"},
        training={"launched_this_session": False},
        dataset_root=tmp_path,
    )
    assert st.phase == "target_ready"
    assert st.collect_visible is True
    assert st.cancel_visible is False
    assert st.train_visible is False
    assert st.slug == "rubiks"


def test_capturing_priority_and_view_coverage(tmp_path):
    _write_manifest(tmp_path, "rubiks", _good_manifest())
    st = aggregate_learning_state(
        ovd=_ovd(),
        enrollment={
            "state": "running",
            "slug": "rubiks",
            "display_name": "魔方",
            "round_idx": 1,
            "n_rounds": 3,
            "view_idx": 2,
            "n_views": 5,
            "valid_frames": 12,
            "holdout_frames": 0,
            "faces_seen": [0, 5],
            "message": "视点 3/5",
        },
        training={
            "launched_this_session": True,
            "running": True,
            "progress": {"state": "training", "message": "should not win"},
            "result": {},
        },
        dataset_root=tmp_path,
    )
    # capturing 优先于 training / dataset_ready
    assert st.phase == "capturing"
    assert st.cancel_visible is True
    assert st.collect_visible is False
    assert st.train_visible is False
    assert st.views_done == 1 * 5 + 2
    assert st.views_total == 15
    assert st.coverage_ratio == pytest.approx(7 / 15)
    assert st.faces_seen == [0, 5]


def test_dataset_ready_requires_manifest_quality(tmp_path):
    _write_manifest(tmp_path, "rubiks", _good_manifest())
    st = aggregate_learning_state(
        ovd=_ovd(),
        enrollment={"state": "done"},
        training={"launched_this_session": False},
        dataset_root=tmp_path,
    )
    assert st.phase == "dataset_ready"
    assert st.train_visible is True
    assert st.collect_visible is False
    assert st.cancel_visible is False
    assert st.valid_frames == DATASET_MIN_VALID
    assert st.holdout_frames == DATASET_MIN_HOLDOUT
    assert st.views_done == 15 and st.views_total == 15
    assert st.coverage_ratio == 1.0


@pytest.mark.parametrize(
    "payload",
    [
        "{not json",
        _good_manifest(valid_frames=10),
        _good_manifest(holdout_frames=5),
        _good_manifest(training_label_source=""),
        _good_manifest(recon_quality={"mean": 0.5, "p10": 0.4, "pass": False}),
        _good_manifest(recon_quality={"mean": 0.99, "p10": 0.99}),  # 缺 pass
        _good_manifest(front_camera_fixed=False),
        _good_manifest(front_labels_complete=False),
        _good_manifest(front_train_frames=FRONT_TRAIN_MIN - 1),
        _good_manifest(front_holdout_frames=FRONT_HOLDOUT_MIN - 1),
    ],
)
def test_corrupt_or_low_quality_manifest_stays_target_ready(tmp_path, payload):
    _write_manifest(tmp_path, "rubiks", payload)
    st = aggregate_learning_state(
        ovd=_ovd(),
        enrollment={"state": "idle"},
        training={"launched_this_session": False},
        dataset_root=tmp_path,
    )
    assert st.phase == "target_ready"
    assert st.train_visible is False
    assert st.collect_visible is True


def test_directory_alone_is_not_dataset_ready(tmp_path):
    (tmp_path / "enroll_rubiks").mkdir()
    assert manifest_dataset_ready(None) is False
    st = aggregate_learning_state(
        ovd=_ovd(),
        enrollment={},
        training={"launched_this_session": False},
        dataset_root=tmp_path,
    )
    assert st.phase == "target_ready"


def test_legacy_wrist_only_manifest_requires_recollection(tmp_path):
    legacy = _good_manifest()
    legacy.pop("front_train_frames")
    legacy.pop("front_holdout_frames")
    legacy.pop("front_camera_fixed")
    legacy.pop("front_labels_complete")
    legacy.pop("label_schema")
    legacy.pop("front_class_instances")
    legacy.pop("camera_domains")
    _write_manifest(tmp_path, "rubiks", legacy)
    st = aggregate_learning_state(
        ovd=_ovd(), enrollment={},
        training={"launched_this_session": False}, dataset_root=tmp_path,
    )
    assert st.phase == "target_ready"
    assert st.collect_visible is True and st.train_visible is False
    assert "固定前置相机" in st.message


def test_training_passed_failed_from_controller_snapshot(tmp_path):
    _write_manifest(tmp_path, "rubiks", _good_manifest())
    passed = aggregate_learning_state(
        ovd=_ovd(),
        enrollment={"state": "done"},
        training={
            "launched_this_session": True,
            "running": False,
            "returncode": 0,
            "progress": {"state": "passed", "message": "ok"},
            "result": {"passed": True},
        },
        dataset_root=tmp_path,
    )
    assert passed.phase == "passed"
    assert passed.train_visible is False

    failed = aggregate_learning_state(
        ovd=_ovd(),
        enrollment={"state": "done"},
        training={
            "launched_this_session": True,
            "running": False,
            "returncode": 1,
            "progress": {"state": "failed", "error": "gate failed\nmore"},
            "result": {"passed": False, "error": "gate failed"},
        },
        dataset_root=tmp_path,
    )
    assert failed.phase == "failed"
    assert "gate failed" in failed.message
    assert failed.phase != "passed"

    # 遗留磁盘成功不自动 passed
    legacy = aggregate_learning_state(
        ovd=_ovd(),
        enrollment={"state": "done"},
        training={
            "launched_this_session": False,
            "running": False,
            "progress": {"state": "passed"},
            "result": {"passed": True},
        },
        dataset_root=tmp_path,
    )
    assert legacy.phase == "dataset_ready"


def test_failed_result_not_disguised_as_passed(tmp_path):
    st = aggregate_learning_state(
        ovd=_ovd(),
        enrollment={"state": "idle"},
        training={
            "launched_this_session": True,
            "running": False,
            "returncode": 0,
            "progress": {"state": "failed", "error": "boom"},
            "result": {"passed": True},  # 矛盾时以 progress.state=failed 为准
        },
        dataset_root=tmp_path,
    )
    assert st.phase == "failed"


def test_activated_training_returns_to_empty_without_pending_target(tmp_path):
    st = aggregate_learning_state(
        ovd={"learning_requested": False},
        enrollment={"state": "idle"},
        training={
            "launched_this_session": True,
            "activated_weights": "/tmp/best.pt",
            "progress": {"state": "passed"},
            "result": {"passed": True},
        },
        dataset_root=tmp_path,
    )
    assert st.phase == "empty"
    assert st.collect_visible is False and st.train_visible is False
