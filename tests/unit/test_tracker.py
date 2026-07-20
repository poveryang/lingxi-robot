"""tracker 与 binding 纯逻辑单元测试（无仿真）。"""

from __future__ import annotations

import numpy as np

from lingxi.perception.binding import ConveyorBindingState, bind_desk_tracks
from lingxi.perception.rgbd import Detection
from lingxi.perception.tracker import MultiObjectTracker
from lingxi.scene.catalog import DESK_OBJECTS, OBJECT_META


def _det(x, y, z=0.03, color="red", shape="apple") -> Detection:
    return Detection(color=color, position=np.array([x, y, z]), shape=shape)


class TestMultiObjectTracker:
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
            8, None, "padlock", np.array([0.06, -1.28, 0.03]), np.array([0, 0.0009]),
            detection=_det(0.06, -1.28, color=None, shape="padlock"),
        )
        bound2 = state.bind_conveyor_tracks([tr_new, tr2], spawn, OBJECT_META)
        assert bound2["part_padlock_02"].track_id == 8

    def test_conveyor_unbind_recycled(self):
        from lingxi.perception.tracker import TrackOutput

        state = ConveyorBindingState()
        spawn = [(100, "part_padlock_01")]
        tr = TrackOutput(1, None, "padlock", np.array([0.05, -1.30, 0.03]), np.zeros(2))
        state.bind_conveyor_tracks([tr], spawn, OBJECT_META)
        state.unbind_recycled({"part_padlock_01"})
        assert "part_padlock_01" not in state._obj_to_track
