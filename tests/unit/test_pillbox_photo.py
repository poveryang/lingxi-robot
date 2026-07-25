"""PILLBOX-02：腕拍叠标与存图工具单测。"""

from __future__ import annotations

import imageio.v2 as iio
import numpy as np

from lingxi.perception.enrollment import capture_hand_rgb
from lingxi.perception.pillbox_photo import overlay_ng_text, overlay_roi_box, save_pillbox_photo
from lingxi.scene.registry import build_scene


def test_overlay_ng_text_marks_red_pixels_when_ng_true():
    img = np.full((120, 180, 3), 255, dtype=np.uint8)
    out = overlay_ng_text(img, is_ng=True)
    assert out.shape == img.shape
    assert not np.array_equal(out, img)
    # 红字像素（RGB）应出现。
    red_mask = (out[:, :, 0] > 200) & (out[:, :, 1] < 80) & (out[:, :, 2] < 80)
    assert int(red_mask.sum()) > 0


def test_overlay_ng_text_keeps_image_when_ng_false():
    img = np.full((120, 180, 3), 127, dtype=np.uint8)
    out = overlay_ng_text(img, is_ng=False)
    assert np.array_equal(out, img)


def test_save_pillbox_photo_writes_expected_path(tmp_path):
    img = np.full((64, 64, 3), 200, dtype=np.uint8)
    path = save_pillbox_photo(img, tmp_path, "pillbox_03", is_ng=True)
    assert path.exists()
    assert "pillbox_03" in path.name
    assert path.name.endswith("_ng.png")


def test_overlay_roi_box_changes_image():
    img = np.full((120, 180, 3), 160, dtype=np.uint8)
    out = overlay_roi_box(img, roi_xyxy=(50, 30, 130, 90))
    assert out.shape == img.shape
    assert not np.array_equal(out, img)


def test_save_pillbox_photo_keeps_ng_red_text_with_roi(tmp_path):
    img = np.full((120, 180, 3), 240, dtype=np.uint8)
    path = save_pillbox_photo(
        img,
        tmp_path,
        "pillbox_06",
        is_ng=True,
        roi_xyxy=(40, 30, 140, 90),
    )
    saved = iio.imread(path)
    red_mask = (saved[:, :, 0] > 200) & (saved[:, :, 1] < 80) & (saved[:, :, 2] < 80)
    assert int(red_mask.sum()) > 0


def test_capture_hand_rgb_returns_frame_in_pillbox_scene():
    _, env, session = build_scene("pillbox", seed=42)
    try:
        session.settle(4)
        frame = capture_hand_rgb(env, "hand_camera")
        assert frame is not None
        assert frame.ndim == 3
        assert frame.shape[2] == 3
    finally:
        env.close()
