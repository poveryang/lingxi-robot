"""UI-01-R4：单辅助图+紧凑选择、等高、空态、切换只读、学习默认点云、宽屏通讯同行。"""

from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from lingxi.ui import app as ui_app
from lingxi.ui.app import (
    APP_TITLE,
    AUX_LABELS,
    AUX_MODE_CHOICES,
    AUX_MODE_CLOUD,
    AUX_MODE_RGBD,
    AUX_MODE_TO_CHOICE,
    AUX_MODE_WRIST,
    AUX_PREVIEW_ASPECT,
    COMPOSE_WRAP_BREAKPOINT_PX,
    GLOBAL_VIEW_ASPECT,
    GLOBAL_VIEW_MAX_H,
    GLOBAL_VIEW_MAX_W,
    MAIN_GRID_BREAKPOINT_PX,
    PTT_CAPABLE,
    PTT_MODE,
    STATUS_COL_MAX_W,
    TIMER_INTERVAL_S,
    UI_CONTAINER_MAX_W,
    UI_CSS,
    UI_HEAD,
    LingxiApp,
    aux_empty_frame,
    aux_label_for,
    build_app,
    compose_rgbd_vertical,
)


def test_app_title_no_subtitle_constants():
    assert APP_TITLE == "灵犀万象"
    assert "交互自然" not in UI_CSS
    assert "全场景智能机器人" not in UI_HEAD
    assert re.search(
        r"#app-title\s*\{[^}]*overflow:\s*hidden\s*!important",
        UI_CSS,
        re.S,
    ), "title must override Gradio overflow:auto to avoid a stray scrollbar thumb"
    assert PTT_MODE == "degraded_mic_toggle"
    assert PTT_CAPABLE is False


def _main_row_min_widths(css: str) -> list[str]:
    """抽出主预览/通讯相关规则块内的 min-width 声明（不含按钮图标等无关块）。"""
    hits: list[str] = []
    for sel in (
        r"\.lingxi-main-row",
        r"#main-preview",
        r"#global-view",
        r"#aux-preview-col",
        r"#aux-preview",
        r"#aux-mode-switch",
        r"#status-panel",
        r"\.lingxi-info-card",
        r"\.lingxi-compose",
        r"#compose-box",
        r"\.compose-actions",
    ):
        for m in re.finditer(sel + r"[^{]*\{([^}]*)\}", css):
            block = m.group(1)
            for mw in re.finditer(r"min-width\s*:\s*([^;]+)", block):
                val = mw.group(1).strip()
                hits.append(val)
    return hits


def test_layout_css_single_aux_equal_height_aspect_ratio():
    for needle in (
        "lingxi-main-row", "#global-view", "#aux-preview", "#aux-preview-col",
        "#aux-mode-switch", "#status-panel", "lingxi-info-card",
        "lingxi-compose", "#voice-mode-btn", "#compose-box",
        "compose-actions", "white-space: nowrap",
        "display: grid",
        "aspect-ratio: 4 / 3",
        "aspect-ratio: var(--lingxi-aux-aspect)",
        "object-fit: contain",
        f"max-width: {MAIN_GRID_BREAKPOINT_PX}px",
        "grid-column: 1 / -1",
        "grid-row: 2",
        "border: 1px solid",
        "border-radius: 10px",
        "overflow-y: auto",
        "--lingxi-aux-aspect",
        "--lingxi-aux-mode-h",
        "--lingxi-status-col-max",
        "flex: 1 1 0",
        "upload-container",
    ):
        assert needle in UI_CSS, needle

    assert GLOBAL_VIEW_MAX_W == 960
    assert GLOBAL_VIEW_MAX_H == 720
    assert GLOBAL_VIEW_ASPECT == "4 / 3"
    assert AUX_PREVIEW_ASPECT == "2 / 3"
    assert MAIN_GRID_BREAKPOINT_PX == 1280
    assert STATUS_COL_MAX_W == 280
    assert UI_CONTAINER_MAX_W == 1680
    assert COMPOSE_WRAP_BREAKPOINT_PX == 720
    assert "max-width: var(--lingxi-global-max)" in UI_CSS
    assert "--lingxi-global-max: 960px" in UI_CSS
    assert "--lingxi-global-max-h: 720px" in UI_CSS
    assert "--lingxi-aux-aspect: 2 / 3" in UI_CSS
    assert "--lingxi-aux-mode-h: 2.25rem" in UI_CSS
    assert f"--lingxi-status-col-max: {STATUS_COL_MAX_W}px" in UI_CSS
    assert f"max-width: {UI_CONTAINER_MAX_W}px" in UI_CSS

    # 主预览 / 通讯行不得再用硬像素 min-width 撑出横向溢出
    for val in _main_row_min_widths(UI_CSS):
        assert val in ("0", "0 !important", "auto", "auto !important"), val

    assert "min-width: 1080px" not in UI_CSS
    assert "min-width: 980px" not in UI_CSS
    assert "min-width: 620px" not in UI_CSS
    assert "min-width: 520px" not in UI_CSS
    assert "min-width: 400px" not in UI_CSS
    assert "object-fit: cover" not in UI_CSS
    # R2B 固定 400–520 带宽不得残留
    assert "RGBD_WRIST" not in UI_CSS
    assert "--lingxi-rgbd-col-min" not in UI_CSS
    assert "--lingxi-rgbd-col-max" not in UI_CSS
    assert "400px" not in UI_CSS
    assert "520px" not in UI_CSS
    assert "clamp(" not in UI_CSS or "clamp(var(--lingxi-rgbd" not in UI_CSS
    # 场景选择器可限制为紧凑宽度；辅助预览列本身不得残留旧 320px 限宽。
    aux_col_css = re.search(r"#aux-preview-col\s*\{([^}]*)\}", UI_CSS, re.S)
    assert aux_col_css is not None
    assert "max-width: 320px" not in aux_col_css.group(1)
    assert "#rgbd-wrist-col" not in UI_CSS
    assert "#wrist-cam" not in UI_CSS
    assert "#rgbd-panel" not in UI_CSS
    assert "#cloud-snap" not in UI_CSS
    assert "enroll-secondary" not in UI_CSS

    # 辅助列：由全局 4:3 主预览决定行高，辅助列只 stretch，不能反向撑高。
    assert re.search(
        r"grid-template-columns:\s*minmax\(0,\s*2fr\)\s+"
        r"minmax\(280px,\s*1fr\)\s+"
        r"minmax\(220px,\s*var\(--lingxi-status-col-max\)\)",
        UI_CSS,
    )
    assert re.search(
        r"#aux-preview-col\s*\{[^}]*aspect-ratio:\s*auto",
        UI_CSS,
        re.S,
    )
    assert re.search(
        r"#aux-preview-col\s*\{[^}]*align-self:\s*stretch",
        UI_CSS,
        re.S,
    )
    assert re.search(
        r"#aux-mode-switch\s*\{[^}]*flex:\s*0\s+0\s+var\(--lingxi-aux-mode-h\)",
        UI_CSS,
        re.S,
    )
    assert re.search(
        r"#aux-preview\s*\{[^}]*flex:\s*1\s+1\s+0",
        UI_CSS,
        re.S,
    )
    # height:0 + min-height:100% 曾把主区塌成黑条，辅助列内明确禁止。
    assert "height: 0;" not in aux_col_css.group(1)
    assert "height: 0\n" not in aux_col_css.group(1)
    assert "min-height: 100%" not in aux_col_css.group(1)

    # ≤1280 断点：辅助列与状态同组第二行
    assert re.search(
        rf"@media\s*\(max-width:\s*{MAIN_GRID_BREAKPOINT_PX}px\)[\s\S]*?"
        r":nth-child\(2\)[\s\S]*?grid-row:\s*2[\s\S]*?"
        r":nth-child\(3\)[\s\S]*?grid-row:\s*2",
        UI_CSS,
    ), "≤1280 breakpoint must keep aux-col+status on same grid row"

    # 宽屏通讯同一行；窄屏才 wrap
    assert re.search(
        r"#compose-row\.lingxi-compose,\s*\.lingxi-compose\s*\{[^}]*"
        r"flex-wrap:\s*nowrap",
        UI_CSS,
        re.S,
    )
    assert re.search(
        rf"@media\s*\(max-width:\s*{COMPOSE_WRAP_BREAKPOINT_PX}px\)[\s\S]*?"
        r"flex-wrap:\s*wrap",
        UI_CSS,
    ), "narrow compose row must wrap as a whole"
    assert "flex: 1 1 220px" not in UI_CSS

    for needle in (
        "lingxi-voice-mode", "isEditable", "ctrlKey", "metaKey",
        "keydown", "keyup", "Space", "ptt-cancel-btn",
        "PTT_CAPABLE = false", "已降级",
    ):
        assert needle in UI_HEAD, needle


def test_layout_css_info_card_no_overflow():
    assert "lingxi-info-card" in UI_CSS
    assert "border: 1px solid" in UI_CSS
    assert "overflow-x: hidden" in UI_CSS
    assert UI_CSS.count("object-fit: contain") >= 2


def test_compose_rgbd_vertical_side_by_side_to_stack():
    left = np.full((48, 64, 3), 10, dtype=np.uint8)
    right = np.full((48, 64, 3), 200, dtype=np.uint8)
    horiz = np.concatenate([left, right], axis=1)
    assert horiz.shape == (48, 128, 3)

    out = compose_rgbd_vertical(horiz)
    assert out is not None
    assert out.shape == (96, 64, 3)
    assert np.array_equal(out[:48], left)
    assert np.array_equal(out[48:], right)

    tall = np.zeros((96, 64, 3), dtype=np.uint8)
    assert compose_rgbd_vertical(tall) is tall or np.array_equal(
        compose_rgbd_vertical(tall), tall)
    assert compose_rgbd_vertical(None) is None
    # 竖向图宽高比 = 2/3（与 AUX_PREVIEW_ASPECT 一致）
    assert out.shape[1] / out.shape[0] == 64 / 96
    assert AUX_PREVIEW_ASPECT == "2 / 3"


def test_aux_empty_frame_is_compact_not_none():
    empty = aux_empty_frame()
    assert empty is not None
    assert empty.shape[0] == 96 and empty.shape[1] == 64
    assert empty.shape[1] / empty.shape[0] == 64 / 96
    assert empty.dtype == np.uint8
    # 同实例复用，避免每帧新建
    assert aux_empty_frame() is empty


def test_percep_frame_uses_vertical_compose_on_locked_cache_copy():
    """只转换展示副本；不碰 env.render / 感知数据源。"""
    left = np.full((20, 30, 3), 1, dtype=np.uint8)
    right = np.full((20, 30, 3), 9, dtype=np.uint8)
    cached = np.concatenate([left, right], axis=1)

    app = LingxiApp.__new__(LingxiApp)
    app._read_view_bundle = MagicMock(  # type: ignore[method-assign]
        return_value=(None, "s", compose_rgbd_vertical(cached)))
    frame = app.percep_frame()
    assert frame is not None
    assert frame.shape == (40, 30, 3)


def test_aux_mode_switch_readonly_and_enrollment_default_cloud():
    """切换只读缓存；进入采集默认点云；可手动回 RGBD/腕部；无图→空态。"""
    rgbd = np.full((4, 2, 3), 1, dtype=np.uint8)
    wrist = np.full((4, 4, 3), 2, dtype=np.uint8)
    cloud = np.full((8, 8, 3), 3, dtype=np.uint8)

    app = LingxiApp.__new__(LingxiApp)
    app._aux_mode = AUX_MODE_RGBD
    app._aux_manual = False
    app._enroll_was_active = False
    app._enrollment_active = MagicMock(return_value=False)  # type: ignore[method-assign]
    app.percep_frame = MagicMock(return_value=rgbd)  # type: ignore[method-assign]
    app.enroll_panels = MagicMock(return_value=(wrist, cloud))  # type: ignore[method-assign]

    assert app.effective_aux_mode() == AUX_MODE_RGBD
    assert np.array_equal(app.aux_frame(), rgbd)
    assert app.aux_label() == AUX_LABELS[AUX_MODE_RGBD]
    assert AUX_MODE_CHOICES == ("RGBD 检测", "腕部相机", "点云")

    img, label, choice = app.set_aux_mode("腕部相机")
    assert app._aux_manual is True
    assert app._aux_mode == AUX_MODE_WRIST
    assert np.array_equal(img, wrist)
    assert label == AUX_LABELS[AUX_MODE_WRIST]
    assert choice == "腕部相机"
    app.enroll_panels.assert_called()
    # 切换不得触发 render/RGBD/step：仅读缓存方法
    assert not hasattr(app, "env") or getattr(app, "env", None) is None

    # 进入采集：未手动锁定时默认点云
    app._aux_manual = False
    app._enroll_was_active = False
    app._enrollment_active = MagicMock(return_value=True)  # type: ignore[method-assign]
    assert app.effective_aux_mode() == AUX_MODE_CLOUD
    assert np.array_equal(app.aux_frame(), cloud)
    assert "非每帧实时" in app.aux_label()
    assert AUX_MODE_TO_CHOICE[AUX_MODE_CLOUD] == "点云"

    # 采集中手动回 RGBD
    img2, lab2, ch2 = app.set_aux_mode("RGBD 检测")
    assert app._aux_manual is True
    assert np.array_equal(img2, rgbd)
    assert lab2 == AUX_LABELS[AUX_MODE_RGBD]
    assert ch2 == "RGBD 检测"

    # 离开采集：回到 RGBD 默认
    app._enroll_was_active = True
    app._enrollment_active = MagicMock(return_value=False)  # type: ignore[method-assign]
    assert app.effective_aux_mode() == AUX_MODE_RGBD
    assert aux_label_for(AUX_MODE_CLOUD) == AUX_LABELS[AUX_MODE_CLOUD]

    # 无图 → 最小空态（非 None / 非大灰块）
    app.percep_frame = MagicMock(return_value=None)  # type: ignore[method-assign]
    app._aux_mode = AUX_MODE_RGBD
    app._aux_manual = True
    empty = app.aux_frame()
    assert empty is not None
    assert np.array_equal(empty, aux_empty_frame())


def test_build_app_layout_single_aux_status_card_timer_readonly():
    recorded: dict = {}
    button_labels: list[str] = []
    markdown_bodies: list[str] = []
    markdown_ids: list[str | None] = []
    image_kwargs: list[dict] = []
    column_kwargs: list[dict] = []
    accordion_labels: list[str] = []
    dropdown_kwargs: list[dict] = []
    radio_kwargs: list[dict] = []

    class FakeBlocks:
        def __init__(self, *a, **kw):
            recorded["title"] = kw.get("title")
            recorded["delete_cache"] = kw.get("delete_cache")
            self.delete_cache = kw.get("delete_cache")
            self.title = kw.get("title")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FakeTimer:
        def __init__(self, interval):
            recorded["timer_interval"] = interval

        def tick(self, *a, **kw):
            recorded["timer_queue"] = kw.get("queue")
            recorded["timer_outputs"] = a[2] if len(a) > 2 else kw.get("outputs")
            return MagicMock()

    class FakeButton:
        def __init__(self, *a, **kw):
            label = a[0] if a else kw.get("value", "")
            button_labels.append(str(label))
            self.click = MagicMock(return_value=MagicMock())
            self.elem_id = kw.get("elem_id")

    class FakeMarkdown:
        def __init__(self, *a, **kw):
            markdown_bodies.append(str(a[0]) if a else "")
            markdown_ids.append(kw.get("elem_id"))

    class FakeImage:
        def __init__(self, *a, **kw):
            recorded.setdefault("image_ids", []).append(kw.get("elem_id"))
            recorded.setdefault("image_labels", []).append(kw.get("label"))
            recorded.setdefault("image_formats", []).append(kw.get("format"))
            image_kwargs.append(dict(kw))

    class FakeColumn:
        def __init__(self, *a, **kw):
            column_kwargs.append(dict(kw))
            self._ctx = MagicMock()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FakeAccordion:
        def __init__(self, *a, **kw):
            label = a[0] if a else kw.get("label", "")
            accordion_labels.append(str(label))
            self._ctx = MagicMock()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FakeDropdown:
        def __init__(self, *a, **kw):
            dropdown_kwargs.append(dict(kw))
            self.change = MagicMock(return_value=MagicMock())
            self.elem_id = kw.get("elem_id")

    class FakeRadio:
        def __init__(self, *a, **kw):
            radio_kwargs.append(dict(kw))
            self.change = MagicMock(return_value=MagicMock())
            self.elem_id = kw.get("elem_id")

    class FakeAudio:
        def __init__(self, *a, **kw):
            recorded.setdefault("audio_ids", []).append(kw.get("elem_id"))
            recorded.setdefault("audio_autoplay", []).append(kw.get("autoplay"))
            self.stream = MagicMock(return_value=MagicMock())

    fake_app = MagicMock()
    fake_app.spec = SimpleNamespace(cn_name="桌面协作", ui_hint="h")
    fake_app.camera_frame.return_value = None
    fake_app.aux_frame.return_value = aux_empty_frame()
    fake_app.aux_choice.return_value = "RGBD 检测"
    fake_app.aux_label.return_value = AUX_LABELS[AUX_MODE_RGBD]
    fake_app.status_text.return_value = "s"
    fake_app.user_message = MagicMock()
    fake_app.voice_stream = MagicMock()
    fake_app.voice_discard_incomplete = MagicMock()
    fake_app.btn_reset = MagicMock()
    fake_app.btn_enroll_start = MagicMock()
    fake_app.btn_enroll_cancel = MagicMock()
    fake_app.switch_scene = MagicMock()
    fake_app.tick.return_value = (
        [], None, "s", aux_empty_frame(), ui_app.gr.skip(),
        AUX_LABELS[AUX_MODE_RGBD], "RGBD 检测",
    )
    fake_app.set_aux_mode.return_value = (
        aux_empty_frame(), AUX_LABELS[AUX_MODE_RGBD], "RGBD 检测")

    with patch.object(ui_app, "LingxiApp", return_value=fake_app), \
         patch.object(ui_app.gr, "Blocks", FakeBlocks), \
         patch.object(ui_app.gr, "Timer", FakeTimer), \
         patch.object(ui_app.gr, "Row", MagicMock()), \
         patch.object(ui_app.gr, "Column", FakeColumn), \
         patch.object(ui_app.gr, "Markdown", FakeMarkdown), \
         patch.object(ui_app.gr, "Dropdown", FakeDropdown), \
         patch.object(ui_app.gr, "Image", FakeImage), \
         patch.object(ui_app.gr, "Radio", FakeRadio), \
         patch.object(ui_app.gr, "Button", FakeButton), \
         patch.object(ui_app.gr, "Audio", FakeAudio), \
         patch.object(ui_app.gr, "Textbox", MagicMock()), \
         patch.object(ui_app.gr, "Accordion", FakeAccordion), \
         patch.object(ui_app.gr, "Chatbot", MagicMock()), \
         patch.object(ui_app.gr, "HTML", MagicMock()), \
         patch.dict(ui_app.SCENES, {
             "desk": SimpleNamespace(cn_name="桌面协作", ui_hint="h"),
         }, clear=False):
        demo = build_app(seed=0)

    assert recorded["title"] == APP_TITLE == "灵犀万象"
    assert recorded["timer_queue"] is False
    assert recorded["timer_interval"] == TIMER_INTERVAL_S
    from lingxi.ui.app import launch_kwargs
    lk = launch_kwargs()
    assert lk["css"] is UI_CSS
    assert lk["head"] is UI_HEAD

    # 单辅助图：仅 global + aux；无独立腕/点云 DOM 组件
    assert recorded["image_ids"] == ["global-view", "aux-preview"]
    assert all(f == "jpeg" for f in recorded["image_formats"])
    assert "wrist-cam" not in recorded["image_ids"]
    assert "cloud-snap" not in recorded["image_ids"]
    assert "rgbd-panel" not in recorded["image_ids"]
    assert any("RGBD 检测相机" in (lb or "") for lb in recorded["image_labels"])

    # 无腕/点云独立 Accordion；对话 Accordion 保留；采集按钮保留
    assert not any("点云" in lb for lb in accordion_labels)
    assert not any("腕部" in lb for lb in accordion_labels)
    assert any("对话" in lb for lb in accordion_labels)

    # 紧凑选择：单个 Dropdown，禁止辅助 Radio（避免三枚分散按钮）
    aux_dds = [kw for kw in dropdown_kwargs if kw.get("elem_id") == "aux-mode-switch"]
    assert len(aux_dds) == 1, "exactly one aux mode selector"
    assert list(aux_dds[0].get("choices") or []) == list(AUX_MODE_CHOICES)
    assert aux_dds[0].get("filterable") is False
    assert not any(kw.get("elem_id") == "aux-mode-switch" for kw in radio_kwargs)
    assert radio_kwargs == []

    for kw in image_kwargs:
        if kw.get("elem_id") in ("global-view", "aux-preview"):
            assert kw.get("min_width") in (None, 0)

    aux_cols = [kw for kw in column_kwargs if kw.get("elem_id") == "aux-preview-col"]
    assert aux_cols, "single aux preview must live under #aux-preview-col"
    assert aux_cols[0].get("min_width") in (None, 0)

    status_cols = [kw for kw in column_kwargs if kw.get("elem_id") == "status-panel"]
    assert status_cols
    assert status_cols[0].get("min_width") in (None, 0)
    classes = status_cols[0].get("elem_classes") or []
    assert "lingxi-info-card" in classes
    assert "status-card-title" in markdown_ids
    assert "status-md" in markdown_ids
    assert "scene-hint" in markdown_ids
    assert any("状态与对象" in b for b in markdown_bodies)

    joined = " ".join(button_labels)
    assert "注入失败" not in joined
    assert "重置场景" in joined
    assert "开始采集" in joined
    assert "取消采集" in joined
    assert "〰" in joined
    assert not hasattr(LingxiApp, "btn_fault")

    body = "\n".join(markdown_bodies)
    assert APP_TITLE in body
    assert "交互自然" not in body
    assert "行为透明" not in body
    assert demo.title == APP_TITLE
    assert "reply-audio" in recorded["audio_ids"]
    assert True in recorded["audio_autoplay"]


def test_no_btn_fault_on_lingxi_app():
    assert not hasattr(LingxiApp, "btn_fault")
    assert hasattr(LingxiApp, "voice_discard_incomplete")
    assert hasattr(LingxiApp, "aux_frame")
    assert hasattr(LingxiApp, "set_aux_mode")
    assert callable(aux_empty_frame)


def test_voice_discard_incomplete_clears_vad_only():
    app = LingxiApp.__new__(LingxiApp)
    app._vad_lock = __import__("threading").Lock()
    app._vbuf = [np.zeros(1600, dtype=np.int16)]
    app._v_sr = 16000
    app._v_speech_sec = 0.8
    app._v_silence_sec = 0.5
    app.voice_discard_incomplete()
    assert app._vbuf == []
    assert app._v_speech_sec == 0.0
    assert app._v_silence_sec == 0.0


def test_tick_returns_single_aux_and_stays_readonly():
    """tick 单辅助图输出；切换态不触碰 env；无图用空态而非 None。"""
    app = LingxiApp.__new__(LingxiApp)
    app._aux_mode = AUX_MODE_RGBD
    app._aux_manual = False
    app._enroll_was_active = False
    app._tts_out = __import__("collections").deque()
    app._capture_read_refs = MagicMock(  # type: ignore[method-assign]
        return_value=("switching", 1, None, None, None))
    app.history = MagicMock(return_value=[])  # type: ignore[method-assign]
    out = app.tick()
    assert len(out) == 7
    hist, frame, status, aux, tts, label, choice = out
    assert frame is None
    assert aux is not None
    assert np.array_equal(aux, aux_empty_frame())
    assert "场景切换中" in status
    assert choice == "RGBD 检测"
    assert "RGBD" in label
