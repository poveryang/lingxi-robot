"""tracker 与 binding 纯逻辑单元测试（无仿真）。"""

from __future__ import annotations

import numpy as np

from lingxi.perception.binding import ConveyorBindingState, bind_desk_tracks
from lingxi.perception.rgbd import Detection
from lingxi.perception.tracker import (
    MultiObjectTracker,
    dedup_radius_for_queue_gap,
    deduplicate_detections,
)
from lingxi.scene.catalog import DESK_OBJECTS, OBJECT_META


def _det(x, y, z=0.03, color="red", shape="apple") -> Detection:
    return Detection(color=color, position=np.array([x, y, z]), shape=shape)


class TestMultiObjectTracker:
    def test_same_class_y_ghost_dedup_keeps_high_confidence_track(self):
        high = _det(0.05, -0.22, color=None, shape="padlock")
        high.confidence = 0.93
        ghost = _det(0.05, -0.20, color=None, shape="padlock")
        ghost.confidence = 0.52
        radius = dedup_radius_for_queue_gap(0.16)
        kept, removed = deduplicate_detections([high, ghost], radius)
        assert radius == 0.08
        assert len(kept) == 1 and kept[0] is high
        assert len(removed) == 1 and removed[0] is ghost
        tracks = MultiObjectTracker(allow_multi=True).update(kept)
        assert len(tracks) == 1
        bound = ConveyorBindingState().bind_conveyor_tracks(
            tracks, [(100, "part_padlock_01")])
        assert bound["part_padlock_01"].track_id == tracks[0].track_id

    def test_close_different_classes_are_not_deduplicated(self):
        padlock = _det(0.05, -0.22, color=None, shape="padlock")
        clamp = _det(0.05, -0.20, color=None, shape="clamp")
        kept, removed = deduplicate_detections(
            [padlock, clamp], dedup_radius_for_queue_gap(0.16))
        assert kept == [padlock, clamp]
        assert removed == []

    def test_same_class_at_queue_gap_is_not_deduplicated(self):
        first = _det(0.05, -0.22, color=None, shape="padlock")
        second = _det(0.05, -0.38, color=None, shape="padlock")
        kept, removed = deduplicate_detections(
            [first, second], dedup_radius_for_queue_gap(0.16))
        assert kept == [first, second]
        assert removed == []

    def test_chain_ghosts_use_transitive_y_closure(self):
        first = _det(0.30, -0.20, color=None, shape="padlock")
        first.confidence = 0.52
        middle = _det(-0.10, -0.23, color=None, shape="padlock")
        middle.confidence = 0.93
        last = _det(0.50, -0.30, color=None, shape="padlock")
        last.confidence = 0.44
        kept, removed = deduplicate_detections(
            [first, middle, last], dedup_radius_for_queue_gap(0.16))
        assert len(kept) == 1 and kept[0] is middle
        assert set(id(x) for x in removed) == {id(first), id(last)}

    def test_persistent_close_ghost_track_drops_lower_quality(self):
        tracker = MultiObjectTracker(allow_multi=True, ghost_y_radius=0.08,
                                     ghost_persist_frames=5)
        for _ in range(5):
            high = _det(0.0, -0.20, color=None, shape="padlock")
            high.confidence = 0.95
            low = _det(0.3, -0.23, color=None, shape="padlock")
            low.confidence = 0.45
            outputs = tracker.update([high, low])
        assert len(outputs) == 1
        assert outputs[0].detection.confidence == 0.95

    def test_persistent_real_tracks_at_queue_gap_never_delete_each_other(self):
        tracker = MultiObjectTracker(allow_multi=True, ghost_y_radius=0.08,
                                     ghost_persist_frames=5)
        for _ in range(10):
            first = _det(0.0, -0.20, color=None, shape="padlock")
            second = _det(0.0, -0.36, color=None, shape="padlock")
            outputs = tracker.update([first, second])
        assert len(outputs) == 2

    def test_constant_velocity_identity_preserved(self):
        trk = MultiObjectTracker()
        xs = np.linspace(0.0, 0.4, 12)
        tid = None
        for x in xs:
            outs = trk.update([_det(x, 0.1)])
            assert len(outs) == 1
            tid = outs[0].track_id
        assert tid == 1
        assert abs(outs[0].position[0] - xs[-1]) < 0.02
        assert abs(outs[0].velocity[0]) > 0.01

    def test_two_same_class_cross_no_swap(self):
        trk = MultiObjectTracker()
        id_a = id_b = None
        for t in range(15):
            d_a = _det(0.05 + 0.02 * t, 0.05, color="red")
            d_b = _det(0.05 + 0.02 * t, -0.05, color="red")
            outs = trk.update([d_a, d_b])
            assert len(outs) == 2
            by_y = sorted(outs, key=lambda o: o.position[1])
            low, high = by_y[0].track_id, by_y[1].track_id
            if t == 0:
                id_a, id_b = high, low
            else:
                assert high == id_a and low == id_b

    def test_coast_and_reacquire(self):
        trk = MultiObjectTracker()
        trk.update([_det(0.0, 0.0)])
        tid = trk.update([_det(0.02, 0.0)])[0].track_id
        for _ in range(5):
            outs = trk.update([])
            assert len(outs) == 1
            assert outs[0].coasting
        outs = trk.update([_det(0.14, 0.0)])
        assert len(outs) == 1
        assert outs[0].track_id == tid
        assert not outs[0].coasting

    def test_coast_expires_after_max(self):
        trk = MultiObjectTracker()
        trk.update([_det(0.0, 0.0)])
        for _ in range(11):
            outs = trk.update([])
        assert outs == []


class TestBinding:
    def test_desk_unique_class_binding(self):
        from lingxi.perception.tracker import TrackOutput

        tracks = [
            TrackOutput(1, "red", "apple", np.array([0.1, 0.2, 0.03]), np.zeros(2),
                        detection=_det(0.1, 0.2)),
            TrackOutput(2, "yellow", "banana", np.array([-0.1, 0.2, 0.03]), np.zeros(2),
                        detection=_det(-0.1, 0.2, color="yellow", shape="banana")),
        ]
        bound = bind_desk_tracks(tracks, DESK_OBJECTS)
        assert set(bound) == {"apple_01", "banana_01"}

    def test_desk_non_pickable_plate_still_binds_for_perception(self):
        from lingxi.perception.tracker import TrackOutput

        detection = _det(0.05, 0.0, z=0.015, color=None, shape="plate")
        track = TrackOutput(
            3, None, "plate", np.array([0.05, 0.0, 0.015]), np.zeros(2),
            detection=detection)
        bound = bind_desk_tracks([track], DESK_OBJECTS)
        assert set(bound) == {"plate_01"}

    def test_conveyor_spawn_order_binding(self):
        from lingxi.perception.tracker import TrackOutput

        state = ConveyorBindingState()
        spawn = [(100, "part_padlock_01"), (240, "part_padlock_02")]
        tr_new = TrackOutput(
            7, None, "padlock", np.array([0.05, -1.30, 0.03]), np.array([0, 0.0009]),
            detection=_det(0.05, -1.30, color=None, shape="padlock"),
        )
        bound = state.bind_conveyor_tracks([tr_new], spawn, OBJECT_META)
        assert "part_padlock_01" in bound
        assert bound["part_padlock_01"].track_id == 7

        tr2 = TrackOutput(
            8, None, "padlock", np.array([0.06, -1.40, 0.03]), np.array([0, 0.0009]),
            detection=_det(0.06, -1.40, color=None, shape="padlock"),
        )
        bound2 = state.bind_conveyor_tracks([tr_new, tr2], spawn, OBJECT_META)
        assert bound2["part_padlock_02"].track_id == 8

    def test_track_interruption_recovers_without_stale_binding_state(self):
        from lingxi.perception.tracker import TrackOutput

        state = ConveyorBindingState()
        spawn = [(100, "part_padlock_01"), (200, "part_padlock_02")]
        before = [
            TrackOutput(11, None, "padlock", np.array([0.0, -0.1, 0.03]), np.zeros(2)),
            TrackOutput(12, None, "padlock", np.array([0.0, -0.3, 0.03]), np.zeros(2)),
        ]
        assert state.bind_conveyor_tracks(before, spawn)["part_padlock_01"].track_id == 11
        assert state.bind_conveyor_tracks([], spawn) == {}
        recovered = [
            TrackOutput(91, None, "padlock", np.array([0.0, -0.12, 0.03]), np.zeros(2)),
            TrackOutput(92, None, "padlock", np.array([0.0, -0.32, 0.03]), np.zeros(2)),
        ]
        rebound = state.bind_conveyor_tracks(recovered, spawn)
        assert rebound["part_padlock_01"].track_id == 91
        assert rebound["part_padlock_02"].track_id == 92

    def test_never_bound_then_placed_does_not_shift_following_queue(self):
        from lingxi.perception.tracker import TrackOutput

        state = ConveyorBindingState()
        spawn = [(100, "part_padlock_01"), (200, "part_padlock_02")]
        remaining = TrackOutput(
            22, None, "padlock", np.array([0.0, -0.2, 0.03]), np.zeros(2))
        bound = state.bind_conveyor_tracks(
            [remaining], spawn, placed_at={"part_padlock_01": 150})
        assert set(bound) == {"part_padlock_02"}

    def test_recycled_pid_uses_latest_reentry_queue_position(self):
        from lingxi.perception.tracker import TrackOutput

        state = ConveyorBindingState()
        spawn = [
            (100, "part_padlock_01"), (200, "part_padlock_02"),
            (900, "part_padlock_01"),
        ]
        downstream = TrackOutput(
            31, None, "padlock", np.array([0.0, -0.1, 0.03]), np.zeros(2))
        upstream = TrackOutput(
            32, None, "padlock", np.array([0.0, -0.4, 0.03]), np.zeros(2))
        rebound = state.bind_conveyor_tracks([upstream, downstream], spawn)
        assert rebound["part_padlock_02"].track_id == 31
        assert rebound["part_padlock_01"].track_id == 32

    def test_pass_stage_part_still_occupies_fifo_position(self):
        from lingxi.perception.tracker import TrackOutput

        state = ConveyorBindingState()
        spawn = [(100, "part_clamp_01"), (200, "part_padlock_01")]
        passing = TrackOutput(
            41, None, "clamp", np.array([0.0, 0.4, 0.03]), np.zeros(2))
        following = TrackOutput(
            42, None, "padlock", np.array([0.0, -0.1, 0.03]), np.zeros(2))
        bound = state.bind_conveyor_tracks([following, passing], spawn)
        assert bound["part_clamp_01"].track_id == 41
        assert bound["part_padlock_01"].track_id == 42

    def test_invisible_pass_hole_at_queue_head_still_binds_station_track(self):
        from lingxi.perception.tracker import TrackOutput

        state = ConveyorBindingState()
        spawn = [(100, "part_clamp_01"), (200, "part_padlock_01")]
        station = TrackOutput(
            45, None, "padlock", np.array([0.0, 0.0, 0.03]), np.zeros(2))
        bound = state.bind_conveyor_tracks([station], spawn)
        assert bound["part_padlock_01"].track_id == 45
        assert state.last_evidence["matches"][0]["queue_index"] == 1

    def test_invisible_middle_hole_preserves_both_sides(self):
        from lingxi.perception.tracker import TrackOutput

        state = ConveyorBindingState()
        spawn = [
            (100, "part_padlock_01"), (200, "part_clamp_01"),
            (300, "part_padlock_02"),
        ]
        downstream = TrackOutput(
            46, None, "padlock", np.array([0.0, 0.1, 0.03]), np.zeros(2))
        upstream = TrackOutput(
            47, None, "padlock", np.array([0.0, -0.2, 0.03]), np.zeros(2))
        bound = state.bind_conveyor_tracks([upstream, downstream], spawn)
        assert bound["part_padlock_01"].track_id == 46
        assert bound["part_padlock_02"].track_id == 47

    def test_kinematic_upper_bound_blocks_fresh_same_class_from_downstream_track(self):
        from lingxi.perception.tracker import TrackOutput

        state = ConveyorBindingState()
        spawn = [(100, "part_padlock_01"), (2490, "part_padlock_02")]
        downstream = TrackOutput(
            48, None, "padlock", np.array([0.0, 0.0, 0.03]), np.zeros(2))
        bound = state.bind_conveyor_tracks(
            [downstream], spawn, current_tick=2500, spawn_y=-1.75,
            belt_step=0.0009, queue_gap=0.16)
        assert bound["part_padlock_01"].track_id == 48
        assert "part_padlock_02" not in bound
        assert state.last_evidence["candidate_reasons"][0] == [
            "ok", "kinematic_upper_bound"]

    def test_class_mismatch_does_not_skip_queue_position(self):
        from lingxi.perception.tracker import TrackOutput

        state = ConveyorBindingState()
        spawn = [(100, "part_padlock_01"), (990, "part_clamp_01")]
        wrong_first = TrackOutput(
            51, None, "clamp", np.array([0.0, 0.1, 0.03]), np.zeros(2))
        correct_second = TrackOutput(
            52, None, "clamp", np.array([0.0, -0.1, 0.03]), np.zeros(2))
        bound = state.bind_conveyor_tracks(
            [correct_second, wrong_first], spawn, current_tick=1000,
            spawn_y=-1.75, belt_step=0.0009, queue_gap=0.16)
        assert "part_padlock_01" not in bound
        assert "part_clamp_01" not in bound
        assert state.last_evidence["unmatched_track_indices"] == [0, 1]

    def test_tie_prefers_downstream_track_before_earliest_queue_combo(self):
        """TRAIN-F 重影形态：最大匹配并列时工位 clamp 不得被上游 clamp 挤掉。"""
        from lingxi.perception.tracker import TrackOutput

        state = ConveyorBindingState()
        spawn = [
            (100, "part_padlock_01"), (200, "part_clamp_01"),
            (300, "part_padlock_02"), (400, "part_clamp_02"),
        ]
        tracks = [
            TrackOutput(61, None, "clamp", np.array([0.0, -0.06, 0.03]), np.zeros(2)),
            TrackOutput(62, None, "padlock", np.array([0.0, -0.20, 0.03]), np.zeros(2)),
            TrackOutput(63, None, "padlock", np.array([0.0, -0.21, 0.03]), np.zeros(2)),
            TrackOutput(64, None, "clamp", np.array([0.0, -0.38, 0.03]), np.zeros(2)),
        ]
        bound = state.bind_conveyor_tracks(tracks, spawn)
        assert bound["part_clamp_01"].track_id == 61
        assert state.last_evidence["unmatched_track_indices"] == [2]
