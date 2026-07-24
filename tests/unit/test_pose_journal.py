from __future__ import annotations

import numpy as np

from lingxi.scene.pose_journal import PoseJournal


def _snapshot(**positions):
    return [
        {"id": oid, "state": {"position": list(pos)}}
        for oid, pos in positions.items()
    ]


def _arr(x, y, z):
    return np.array([x, y, z], dtype=np.float64)


def test_t1_initial_and_current_captured_on_first_update():
    p0 = _arr(0.10, 0.20, 0.03)
    journal = PoseJournal(maxlen=8)
    journal.update(_snapshot(apple_01=p0))

    assert np.allclose(journal.original_pose("apple_01"), p0)
    assert np.allclose(journal.current_pose("apple_01"), p0)


def test_t2_original_kept_current_updated():
    p0 = _arr(0.00, 0.10, 0.03)
    p1 = _arr(0.02, 0.11, 0.03)
    journal = PoseJournal(maxlen=8)

    journal.update(_snapshot(apple_01=p0))
    journal.update(_snapshot(apple_01=p1))

    assert np.allclose(journal.original_pose("apple_01"), p0)
    assert np.allclose(journal.current_pose("apple_01"), p1)


def test_t3_trajectory_is_bounded_and_keeps_latest_samples():
    maxlen = 4
    journal = PoseJournal(maxlen=maxlen)
    for i in range(7):  # N > maxlen
        p = _arr(0.01 * i, 0.10, 0.03)
        journal.update(_snapshot(apple_01=p))

    rec = journal._records["apple_01"]  # white-box for bounded deque assertion
    assert len(rec.trajectory) == maxlen
    first_kept_pos = rec.trajectory[0][1]
    last_kept_pos = rec.trajectory[-1][1]
    assert np.allclose(first_kept_pos, _arr(0.03, 0.10, 0.03))
    assert np.allclose(last_kept_pos, _arr(0.06, 0.10, 0.03))


def test_t4_reset_recaptures_initial_pose():
    p0 = _arr(-0.10, 0.00, 0.03)
    p2 = _arr(-0.05, 0.04, 0.03)
    journal = PoseJournal(maxlen=8)

    journal.update(_snapshot(apple_01=p0))
    journal.reset()
    journal.update(_snapshot(apple_01=p2))

    assert np.allclose(journal.original_pose("apple_01"), p2)
    assert np.allclose(journal.current_pose("apple_01"), p2)


def test_t5_new_object_midway_gets_own_initial_without_touching_existing():
    a0 = _arr(0.01, 0.02, 0.03)
    a1 = _arr(0.04, 0.02, 0.03)
    b0 = _arr(-0.03, -0.02, 0.03)
    journal = PoseJournal(maxlen=8)

    journal.update(_snapshot(apple_01=a0))
    journal.update(_snapshot(apple_01=a1, banana_01=b0))

    assert np.allclose(journal.original_pose("apple_01"), a0)
    assert np.allclose(journal.current_pose("apple_01"), a1)
    assert np.allclose(journal.original_pose("banana_01"), b0)
    assert np.allclose(journal.current_pose("banana_01"), b0)


class _CaptureLogger:
    def __init__(self):
        self.rows = []

    def log(self, source: str, kind: str, **fields):
        self.rows.append({"source": source, "kind": kind, **fields})


def test_t6_log_to_only_emits_moved_objects_with_old_and_new_positions():
    p0 = _arr(0.10, 0.00, 0.03)
    p1 = _arr(0.12, 0.00, 0.03)
    b0 = _arr(-0.10, 0.00, 0.03)
    journal = PoseJournal(maxlen=8)
    logger = _CaptureLogger()

    journal.update(_snapshot(apple_01=p0, banana_01=b0))
    journal.update(_snapshot(apple_01=p1, banana_01=b0))
    journal.log_to(logger, moved_eps=1e-3)

    assert len(logger.rows) == 1
    row = logger.rows[0]
    assert row["source"] == "pose"
    assert row["kind"] == "moved"
    assert row["object_id"] == "apple_01"
    assert np.allclose(np.array(row["old_position"]), p0)
    assert np.allclose(np.array(row["new_position"]), p1)
