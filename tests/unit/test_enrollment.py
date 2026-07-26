"""ENROLL-CAP-01：slug 白名单、影子质量门、取消路径、线程只读边界。"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from lingxi.perception.enrollment import (
    ENROLL_NAME_ALIASES,
    EnrollmentStateStore,
    background_mask_excluding,
    binary_mask_to_yolo_line,
    archive_enroll_dataset,
    colored_world_points_from_masks,
    depth_crop_mask,
    enroll_dataset_dir,
    estimate_occupancy_volume,
    exclude_robot_from_mask,
    face_up_index,
    fuse_point_clouds,
    mask_iou,
    merge_and_publish_live_cloud,
    project_points_hidden_surface,
    quality_gate_recon,
    render_cloud_from_camera,
    render_live_cloud_preview,
    render_wrist_rgb_target_glow,
    sanitize_enroll_slug,
    _complete_front_labels,
)


def test_sanitize_slug_whitelist_and_traversal():
    assert sanitize_enroll_slug("魔方") == "rubiks"
    assert sanitize_enroll_slug("星际魔方") == "star_rubiks"
    assert sanitize_enroll_slug("rubiks") == "rubiks"
    with pytest.raises(ValueError):
        sanitize_enroll_slug("../etc/passwd")
    with pytest.raises(ValueError):
        sanitize_enroll_slug("foo/bar")
    with pytest.raises(ValueError):
        sanitize_enroll_slug("未知物品名XYZ")
    # 所有 alias 值均合法
    for slug in set(ENROLL_NAME_ALIASES.values()):
        assert sanitize_enroll_slug(slug) == slug


def test_enroll_dataset_dir_no_escape(tmp_path):
    d = enroll_dataset_dir(tmp_path, "rubiks")
    assert d.name == "enroll_rubiks"
    assert d.parent == tmp_path
    with pytest.raises(ValueError):
        enroll_dataset_dir(tmp_path, "../x")


def test_archive_enroll_dataset_is_recoverable(tmp_path):
    current = enroll_dataset_dir(tmp_path, "rubiks")
    current.mkdir(parents=True)
    (current / "manifest.json").write_text("{}", encoding="utf-8")
    backup = archive_enroll_dataset(tmp_path, "rubiks")
    assert backup is not None and backup.is_dir()
    assert (backup / "manifest.json").is_file()
    assert not current.exists()


def test_complete_front_labels_contains_old_classes_and_rubiks():
    names = [
        "gelatin_box_01", "banana_01", "apple_01",
        "safe_can_01", "plate_01", "rubiks_01",
    ]
    base = SimpleNamespace(segmentation_id_map={
        i + 1: SimpleNamespace(name=name) for i, name in enumerate(names)
    })
    seg = np.zeros((80, 120), dtype=np.int32)
    for i in range(6):
        x = 2 + i * 19
        seg[10:20, x:x + 10] = i + 1
    lines, counts, rubiks_mask = _complete_front_labels(base, seg, set())
    assert {int(line.split()[0]) for line in lines} == set(range(6))
    assert all(counts[name] == 1 for name in counts)
    assert rubiks_mask is not None and int((rubiks_mask > 0).sum()) == 100


def test_occupancy_and_depth_crop_roundtrip():
    h, w = 48, 64
    depth = np.full((h, w), 0.5, dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[20:30, 25:40] = 255
    K = np.array([[100.0, 0, 32], [0, 100.0, 24], [0, 0, 1]], dtype=np.float64)
    E = np.eye(4, dtype=np.float64)
    # 相机在 z=0 看 +z；构造使世界点 z>desk
    E[:3, 3] = [0, 0, 0]
    vol = estimate_occupancy_volume(depth, mask, K, E, desk_z=-1.0, desk_eps=0.0)
    assert vol is not None
    crop = depth_crop_mask(depth, K, E, vol, desk_z=-1.0, desk_eps=0.0)
    assert crop.shape == (h, w)
    assert int((crop > 0).sum()) > 0


def test_fuse_and_project_hidden_surface():
    pts = np.array([[0.0, 0.0, 0.05], [0.01, 0.0, 0.05], [0.0, 0.01, 0.06]],
                   dtype=np.float64)
    fused = fuse_point_clouds([pts, pts + 0.001])
    assert len(fused) >= 3
    K = np.array([[200.0, 0, 32], [0, 200.0, 24], [0, 0, 1]], dtype=np.float64)
    E = np.eye(4, dtype=np.float64)
    mask = project_points_hidden_surface(fused, K, E, (48, 64))
    assert mask.shape == (48, 64)


def test_fuse_preserves_xyzrgb_columns():
    a = np.array([[0.0, 0.0, 0.05, 40, 220, 255]], dtype=np.float64)
    b = np.array([[0.01, 0.0, 0.05, 95, 95, 105]], dtype=np.float64)
    fused = fuse_point_clouds([a, b], max_points=10)
    assert fused.shape == (2, 6)
    assert fused[0, 3] == 40


def test_render_cloud_from_camera_highlights_target_color():
    # 相机看 +Z；点在光轴附近，目标青 / 背景灰
    K = np.array([[200.0, 0, 64], [0, 200.0, 48], [0, 0, 1]], dtype=np.float64)
    E = np.eye(4, dtype=np.float64)
    tgt = np.array([[0.0, 0.0, 0.25, 40, 220, 255]] * 40, dtype=np.float64)
    bg = np.array([[0.08, 0.0, 0.35, 95, 95, 105]] * 40, dtype=np.float64)
    img = render_cloud_from_camera(
        np.concatenate([tgt, bg], axis=0), K, E, (96, 128), size=(96, 128),
    )
    assert img.shape == (96, 128, 3) and img.dtype == np.uint8
    cyan = ((img[..., 2] > 180) & (img[..., 1] > 160)
            & (img[..., 0] < img[..., 2]))
    assert cyan.any(), "target cyan should appear in wrist-camera preview"


def test_colored_world_points_target_and_background():
    h, w = 32, 40
    depth = np.full((h, w), 0.4, dtype=np.float32)
    K = np.array([[100.0, 0, w / 2], [0, 100.0, h / 2], [0, 0, 1]], dtype=np.float64)
    E = np.eye(4, dtype=np.float64)
    target = np.zeros((h, w), dtype=np.uint8)
    target[10:18, 12:22] = 255
    bg = background_mask_excluding(depth, target)
    pts = colored_world_points_from_masks(
        depth, K, E, target, background_mask=bg,
        max_target_points=200, max_background_points=200,
    )
    assert pts.ndim == 2 and pts.shape[1] == 6
    assert len(pts) > 0
    # 至少有青色目标点；背景为木色/邻物棕（非灰、非青）
    assert (pts[:, 3] < 80).any() and (pts[:, 5] > 200).any()
    warm_bg = (pts[:, 3] > 90) & (pts[:, 5] < 160)
    assert warm_bg.any()


def test_live_cloud_preview_is_fixed_rgb_and_marks_done_view():
    views = [(0.0, 30.0, 0.3), (180.0, 30.0, 0.3)]
    empty = render_live_cloud_preview(None, views, size=(160, 160))
    assert empty.shape == (160, 160, 3) and empty.dtype == np.uint8
    marked = render_live_cloud_preview(
        np.random.default_rng(1).normal(size=(100, 3)) * 0.01,
        views,
        completed_view_indices=[0],
        size=(160, 160),
    )
    # 完成视点使用绿色；渲染抗锯齿后允许小范围色差。
    green = ((marked[..., 1] > 150)
             & (marked[..., 1] > marked[..., 0] * 1.4)
             & (marked[..., 1] > marked[..., 2] * 1.15))
    assert green.any()


def test_style_d_fades_outside_and_glows_target():
    rgb = np.full((80, 100, 3), 180, dtype=np.uint8)
    rgb[:, :, 1] = 160
    rgb[:, :, 2] = 80  # warm desk
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[25:55, 35:65] = 255
    rgb[mask > 0] = (200, 40, 40)  # bright target
    out = render_wrist_rgb_target_glow(rgb, mask, size=(80, 100))
    assert out.shape == (80, 100, 3)
    # 目标区应明显亮于淡化后的外围
    assert float(out[mask > 0].mean()) > float(out[mask == 0].mean()) + 25
    # 外围仍可见（不是全黑）
    assert float(out[mask == 0].mean()) > 15


def test_live_cloud_grows_per_valid_view_and_is_capped():
    store = EnrollmentStateStore()
    views = [(0.0, 30.0, 0.3), (180.0, 30.0, 0.3)]
    p1 = np.column_stack((np.linspace(0, 0.02, 30),
                          np.zeros(30), np.full(30, 0.05),
                          np.full(30, 40), np.full(30, 220), np.full(30, 255)))
    p2 = p1.copy()
    p2[:, :3] += np.array([0.03, 0.01, 0.0])
    wrist = np.full((120, 160, 3), 100, dtype=np.uint8)
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[40:80, 50:110] = 255
    accum = merge_and_publish_live_cloud(
        store, None, p1, planned_views=views, completed_view_indices=[0],
        target=np.array([0.0, 0.0, 0.05]), views_done=1, views_total=2,
        max_points=40, preview_rgb=wrist, preview_mask=mask)
    first_n = len(accum)
    assert store.get()["views_done"] == 1
    assert accum.shape[1] == 6
    accum = merge_and_publish_live_cloud(
        store, accum, p2, planned_views=views, completed_view_indices=[0, 1],
        target=np.array([0.0, 0.0, 0.05]), views_done=2, views_total=2,
        max_points=40, preview_rgb=wrist, preview_mask=mask)
    assert first_n <= len(accum) <= 40
    assert store.get()["views_done"] == 2
    _, image_a = store.get_images()
    assert image_a is not None
    assert image_a.shape[2] == 3
    image_a[:] = 0
    _, image_b = store.get_images()
    assert image_b is not None and image_b.any()  # 锁内返回副本


def test_quality_gate_and_iou():
    a = np.zeros((20, 20), dtype=np.uint8)
    b = np.zeros((20, 20), dtype=np.uint8)
    a[5:15, 5:15] = 255
    b[5:15, 5:15] = 255
    assert mask_iou(a, b) == 1.0
    ok, st = quality_gate_recon([0.9, 0.88, 0.86, 0.92])
    assert ok and st["pass"]
    ok2, st2 = quality_gate_recon([0.9, 0.5, 0.5, 0.5])
    assert not ok2


def test_exclude_robot_pixels_from_gt_mask():
    seg = np.zeros((10, 10), dtype=np.int32)
    seg[2:8, 2:8] = 7  # target
    seg[0:3, 0:3] = 99  # robot overlap corner
    m = exclude_robot_from_mask(seg, 7, {99})
    assert m[1, 1] == 0
    assert m[5, 5] == 255
    lines = binary_mask_to_yolo_line(m, 0, min_pixels=4)
    assert lines and lines[0].startswith("0 ")


def test_face_up_index_stable():
    # identity → +z up → index 0
    assert face_up_index([1, 0, 0, 0]) == 0


def test_progress_store_thread_safe_read():
    store = EnrollmentStateStore()
    store.update(state="running", valid_frames=3, wrist_rgb=np.zeros((4, 4, 3), np.uint8))
    errs = []

    def reader():
        for _ in range(50):
            d = store.get()
            wr, cp = store.get_images()
            if d["valid_frames"] < 0:
                errs.append("bad")
            if wr is not None and wr.shape != (4, 4, 3):
                errs.append("shape")

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for i in range(20):
        store.update(valid_frames=i, message=f"m{i}")
    for t in threads:
        t.join()
    assert not errs


def test_orchestrator_start_enrollment_rejects_bad_slug_and_busy():
    from lingxi.execution.orchestrator import Orchestrator, RobotState

    session = MagicMock()
    session.control = MagicMock()
    session.control.reset = MagicMock()
    session.control.request_cancel = MagicMock()
    session.step_listeners = []
    session.recording = False
    session.external_recording = False
    session.world = MagicMock()
    session.world.snapshot = MagicMock(return_value=[])
    session.capture_frame = MagicMock()
    session.get_frame_generation = MagicMock(return_value=0)
    session.frames = MagicMock()
    session.frames.clear = MagicMock()

    orch = Orchestrator(session, auto_start=False, continuous=False)
    orch._started = True
    orch.state = RobotState.IDLE
    ok, msg = orch.start_enrollment("../bad", "x")
    assert not ok
    assert "路径" in msg or "非法" in msg or "未注册" in msg

    orch.state = RobotState.EXECUTING
    ok2, msg2 = orch.start_enrollment("rubiks", "魔方")
    assert not ok2
    assert "忙" in msg2


def test_cancel_enrollment_sets_flags():
    from lingxi.execution.orchestrator import Orchestrator, RobotState

    session = MagicMock()
    session.control = MagicMock()
    session.control.request_cancel = MagicMock()
    session.step_listeners = []
    session.recording = False
    session.world = MagicMock()
    session.world.snapshot = MagicMock(return_value=[])
    session.capture_frame = MagicMock()
    session.get_frame_generation = MagicMock(return_value=0)
    session.frames = MagicMock()
    session.frames.clear = MagicMock()

    orch = Orchestrator(session, auto_start=False)
    orch._started = True
    orch.state = RobotState.EXECUTING
    # 伪造活着的采集线程
    fake = threading.Thread(target=lambda: None)
    orch._enroll_thread = fake
    # thread not started → is_alive False；直接置位测试 cancel 路径的 Event
    orch._enroll_cancel.clear()
    # 手动模拟 alive
    class _T:
        def is_alive(self):
            return True
    orch._enroll_thread = _T()
    assert orch.cancel_enrollment() is True
    assert orch._enroll_cancel.is_set()
    session.control.request_cancel.assert_called()
    assert orch.enrollment_progress()["state"] == "cancelling"


def test_ui_enroll_start_requires_learning_requested():
    from lingxi.ui.app import LingxiApp

    app = LingxiApp.__new__(LingxiApp)
    app._append = lambda role, content: setattr(app, "_last", content)
    app.history = lambda: [{"role": "assistant", "content": getattr(app, "_last", "")}]
    app._try_begin_control = lambda: (
        True, 1, MagicMock(), SimpleNamespace(learning_requested=False), [])
    LingxiApp.btn_enroll_start(app)
    assert "待采集" in app._last
