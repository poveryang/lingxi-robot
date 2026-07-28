"""UI-LEARN-01：前置/腕部点选、右栏对象+在线学习、采集点云主展示。"""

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
    AUX_MODE_RGBD,
    AUX_MODE_WRIST,
    AUX_PREVIEW_ASPECT,
    COMPOSE_WRAP_BREAKPOINT_PX,
    GLOBAL_VIEW_ASPECT,
    GLOBAL_VIEW_MAX_H,
    GLOBAL_VIEW_MAX_W,
    MAIN_GRID_BREAKPOINT_PX,
    PACKAGE_IMAGE_DIR,
    PTT_CAPABLE,
    PTT_MODE,
    STATUS_COL_MAX_W,
    TIMER_INTERVAL_S,
    UI_CONTAINER_MAX_W,
    UI_CSS,
    UI_HEAD,
    LingxiApp,
    aux_empty_frame,
    build_app,
    compose_rgbd_vertical,
    newest_turns_first,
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
    assert PTT_MODE == "space_toggle"
    assert PTT_CAPABLE is False


def test_chat_history_newest_message_on_top_including_assistant_reply():
    """时间倒序：最新消息置顶；机器人答复压在对应用户问题上方。"""
    messages = [
        {"role": "assistant", "content": "启动"},
        {"role": "user", "content": "第一条"},
        {"role": "assistant", "content": "第一答"},
        {"role": "user", "content": "第二条"},
        {"role": "assistant", "content": "第二答"},
    ]
    assert [m["content"] for m in newest_turns_first(messages)] == [
        "第二答", "第二条", "第一答", "第一条", "启动",
    ]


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
        r"#compose-input-half",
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
        "lingxi-compose", "#mic-audio", "#compose-box",
        "#compose-input-half", "#voice-waveform", "#reply-audio-half",
        "#reply-audio",
        "lingxi-capturing", "#chat-log",
        "white-space: nowrap",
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
    assert STATUS_COL_MAX_W == 340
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
        r"minmax\(280px,\s*var\(--lingxi-status-col-max\)\)",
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
        "lingxi-voice-mode", "updateVoiceState", ".stop-button",
        "ensureChatObserver", "__lingxiChatSig",
        "__lingxiVoiceOn", "lingxi-mic-breathe", "applyVoiceClass",
        "lingxi-mic-face", "ensureMicFace", "bindMicClickSync", "micHasStop",
        "bindSpaceToggle", "toggleMicFromUser",
        "browserAsrEnabled", "liveMicRms", "installMicAnalyserHook",
        "armBrowserAsrSilenceCommit", "BROWSER_ASR_SILENCE_MS",
        "submitSpokenText", "btn-browser-asr",
    ):
        assert needle in UI_HEAD or needle in UI_CSS, needle
    # 采集布局 class 由后端相位驱动，禁止前端猜取消按钮（会闪烁）
    assert "updateLearningLayout" not in UI_HEAD
    assert "isGradioVisible" not in UI_HEAD
    src = ui_app.Path(ui_app.__file__).read_text(encoding="utf-8")
    assert "spoken_text_message" in src
    assert "submitSpokenText" in UI_HEAD
    assert 'elem_id="btn-browser-asr"' in src
    assert 'visible="hidden"' in src
    assert "browser-asr-box" not in src
    assert "_learning_panel_classes" in src
    # 列表/训练视图禁止无差异定时刷；仅签名变化才 gr.update
    assert "_learn_tick_sig" in src
    assert "_panel_tick_sig" in src
    assert "_learn_skip" in src
    # 采集结束后不得被 button display:!important 顶掉 Gradio .hidden
    assert "button:not(.hidden):not(.hide)" in UI_CSS
    assert "#btn-enroll-cancel.hidden" in UI_CSS
    assert "display: none !important" in UI_CSS
    assert "__lingxiVoiceOn" in UI_HEAD
    assert "__lingxiVoiceSticky" not in UI_HEAD
    assert "lingxi-mic-breathe" in UI_CSS
    assert "lingxi-mic-face" in UI_CSS
    assert "ensureMicFace" in UI_HEAD
    assert "bindMicClickSync" in UI_HEAD
    assert "bindSpaceToggle" in UI_HEAD
    assert "micHasStop" in UI_HEAD
    assert "再按空格结束并发送" in UI_HEAD
    assert "clickVoiceCommit" in UI_HEAD
    assert "btn-voice-commit" in UI_CSS
    assert 'data-ptt-mode="space_toggle"' in ui_app.Path(ui_app.__file__).read_text(
        encoding="utf-8")
    assert "autoscroll=False" in ui_app.Path(ui_app.__file__).read_text(
        encoding="utf-8")
    assert "scrollbar-gutter: stable" in UI_CSS
    assert re.search(
        r"#chat-log\s+\.bubble-wrap,\s*#chat-log\s+\[role=\"log\"\]\s*\{[^}]*"
        r"overflow-x:\s*hidden",
        UI_CSS,
        re.S,
    ), "chat must use a single scroll layer without horizontal jitter"
    assert re.search(
        r"#mic-audio\s*>\s*\*:not\(#lingxi-mic-face\)\s*\{[^}]*opacity:\s*0",
        UI_CSS,
        re.S,
    ), "Gradio native orange mic must be visually suppressed under face overlay"
    assert "ensureTextInputEnabled" not in UI_HEAD
    assert "语音模式已开" not in UI_HEAD
    assert "已降级" not in UI_HEAD
    assert "reply-idle-wave" not in UI_CSS
    assert "reply-idle-wave" not in UI_HEAD
    assert re.search(
        r"#compose-input-half\s*\{[^}]*flex-wrap:\s*nowrap",
        UI_CSS,
        re.S,
    ), "mic+textbox must stay on one row inside overflow:hidden half"
    assert re.search(
        r"#compose-box\s*\{[^}]*flex:\s*1\s+1\s+0",
        UI_CSS,
        re.S,
    ), "compose-box must shrink beside mic"
    assert re.search(
        r"#compose-box\s*\[data-testid=\"status-tracker\"\]\s*\{[^}]*"
        r"pointer-events:\s*none",
        UI_CSS,
        re.S,
    ), "pending tracker must not steal clicks from textbox"
    assert re.search(
        r"#compose-input-half\.lingxi-voice-mode\s+#compose-box\s*\{[^}]*"
        r"display:\s*none",
        UI_CSS,
        re.S,
    ), "recording replaces textbox with voice waveform"
    assert re.search(
        r"#compose-input-half\.lingxi-voice-mode\s+#voice-waveform\s*\{[^}]*"
        r"display:\s*flex",
        UI_CSS,
        re.S,
    ), "voice waveform must show while recording"
    assert "syncVoiceBarsFromRms" in UI_HEAD
    assert "voice-wave-canvas" in UI_HEAD or "voice-wave-canvas" in (
        ui_app.Path(ui_app.__file__).read_text(encoding="utf-8"))
    assert "voice-wave-bars" not in UI_CSS
    assert "rgba(128, 128, 128, 0.5)" in UI_HEAD
    assert "lingxi-voice-rms" in UI_HEAD or "lingxi-voice-rms" in (
        ui_app.Path(ui_app.__file__).read_text(encoding="utf-8"))
    assert re.search(
        r"#reply-audio-half\s*\{[^}]*overflow:\s*hidden[^}]*border-radius:\s*9px",
        UI_CSS,
        re.S,
    ), "reply audio outer shell must clip rounded corners"
    assert re.search(
        r"#reply-audio\s+\.empty\s*,\s*#reply-audio\s+\.empty\s+\*\s*\{[^}]*"
        r"display:\s*none",
        UI_CSS,
        re.S,
    ), "empty reply-audio placeholder text must be hidden"
    assert "--lingxi-preview-fixed-h: 628px" in UI_CSS
    assert "grid-template-rows: var(--lingxi-preview-fixed-h)" in UI_CSS
    assert "syncPreviewHeight" not in UI_HEAD
    assert "--lingxi-preview-row-h" not in UI_HEAD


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


def test_aux_mode_switch_readonly_and_learning_defaults_to_wrist():
    """切换只读缓存；进入学习默认腕部相机；点云不再是相机选项。"""
    rgbd = np.full((4, 2, 3), 1, dtype=np.uint8)
    wrist = np.full((4, 4, 3), 2, dtype=np.uint8)
    app = LingxiApp.__new__(LingxiApp)
    app._aux_mode = AUX_MODE_RGBD
    app._aux_manual = False
    app._learning_was_active = False
    app._learning_active = MagicMock(return_value=False)  # type: ignore[method-assign]
    app.percep_frame = MagicMock(return_value=rgbd)  # type: ignore[method-assign]
    app.wrist_frame = MagicMock(return_value=wrist)  # type: ignore[method-assign]

    assert app.effective_aux_mode() == AUX_MODE_RGBD
    assert np.array_equal(app.aux_frame(), rgbd)
    assert app.aux_label() == AUX_LABELS[AUX_MODE_RGBD]
    assert AUX_MODE_CHOICES == ("前置相机", "腕部相机")

    img, label, choice = app.set_aux_mode("腕部相机")
    assert app._aux_manual is True
    assert app._aux_mode == AUX_MODE_WRIST
    assert np.array_equal(img, wrist)
    assert label == AUX_LABELS[AUX_MODE_WRIST]
    assert choice == "腕部相机"
    app.wrist_frame.assert_called()
    # 切换不得触发 render/RGBD/step：仅读缓存方法
    assert not hasattr(app, "env") or getattr(app, "env", None) is None

    # 进入学习：自动切腕部相机
    app._aux_manual = False
    app._learning_was_active = False
    app._learning_active = MagicMock(return_value=True)  # type: ignore[method-assign]
    assert app.effective_aux_mode() == AUX_MODE_WRIST
    assert np.array_equal(app.aux_frame(), wrist)

    # 采集中手动回 RGBD
    img2, lab2, ch2 = app.set_aux_mode("前置相机")
    assert app._aux_manual is True
    assert np.array_equal(img2, rgbd)
    assert lab2 == AUX_LABELS[AUX_MODE_RGBD]
    assert ch2 == "前置相机"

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
            recorded.setdefault("timer_intervals", []).append(interval)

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
            self.input = MagicMock(return_value=MagicMock())
            self.elem_id = kw.get("elem_id")

    class FakeAudio:
        def __init__(self, *a, **kw):
            recorded.setdefault("audio_ids", []).append(kw.get("elem_id"))
            recorded.setdefault("audio_autoplay", []).append(kw.get("autoplay"))
            self.stream = MagicMock(return_value=MagicMock())
            self.stop_recording = MagicMock(return_value=MagicMock())
            recorded.setdefault("audio_instances", []).append(self)

    fake_app = MagicMock()
    fake_app.spec = SimpleNamespace(cn_name="桌面协作", ui_hint="h")
    fake_app.camera_frame.return_value = None
    fake_app.aux_frame.return_value = aux_empty_frame()
    fake_app.aux_choice.return_value = "前置相机"
    fake_app.aux_label.return_value = AUX_LABELS[AUX_MODE_RGBD]
    fake_app.status_text.return_value = "s"
    fake_app.user_message = MagicMock()
    fake_app.voice_stream = MagicMock()
    fake_app.voice_commit = MagicMock()
    fake_app.voice_discard_incomplete = MagicMock()
    fake_app.btn_reset = MagicMock()
    fake_app.btn_enroll_start = MagicMock()
    fake_app.btn_enroll_cancel = MagicMock()
    fake_app.btn_train_start = MagicMock()
    fake_app.training_ui.return_value = (0.0, "训练尚未开始")
    fake_app.learning_panel_ui.return_value = {
        "phase": "empty", "message": "无可学习对象", "collect": False,
        "cancel": False, "train": False, "cloud": None,
        "coverage": "", "train_percent": 0.0,
        "objects": [], "selected": None,
        "recollect": False,
    }
    fake_app.switch_scene = MagicMock()
    fake_app._status_panel_visibility.return_value = (True, True)
    fake_app._status_panel_title.return_value = "### 场景对象"
    fake_app.tick.return_value = (
        [], None, "s", aux_empty_frame(), ui_app.gr.skip(),
        AUX_LABELS[AUX_MODE_RGBD], "前置相机",
    )
    fake_app.set_aux_mode.return_value = (
        aux_empty_frame(), AUX_LABELS[AUX_MODE_RGBD], "前置相机")

    with patch.object(ui_app, "LingxiApp", return_value=fake_app), \
         patch.object(ui_app.gr, "Blocks", FakeBlocks), \
         patch.object(ui_app.gr, "Timer", FakeTimer), \
         patch.object(ui_app.gr, "Row", MagicMock()), \
         patch.object(ui_app.gr, "Column", FakeColumn), \
         patch.object(ui_app.gr, "Markdown", FakeMarkdown), \
         patch.object(ui_app.gr, "Dropdown", FakeDropdown), \
         patch.object(ui_app.gr, "Image", FakeImage), \
         patch.object(ui_app.gr, "Slider", MagicMock()), \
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
    assert TIMER_INTERVAL_S in recorded["timer_intervals"]
    assert 0.25 in recorded["timer_intervals"]
    from lingxi.ui.app import launch_kwargs
    lk = launch_kwargs()
    assert lk["css"] is UI_CSS
    assert lk["head"] is UI_HEAD
    assert lk["allowed_paths"] == [str(PACKAGE_IMAGE_DIR)]

    # 相机仍只有一个实际预览组件；点云只在在线学习卡出现
    assert recorded["image_ids"] == ["global-view", "aux-preview", "learning-cloud"]
    assert all(f == "jpeg" for f in recorded["image_formats"])
    assert "wrist-cam" not in recorded["image_ids"]
    assert "cloud-snap" not in recorded["image_ids"]
    assert "rgbd-panel" not in recorded["image_ids"]
    assert any("前置相机" in (lb or "") for lb in recorded["image_labels"])

    # 无腕/点云独立 Accordion；对话 Accordion 保留；采集按钮保留
    assert not any("点云" in lb for lb in accordion_labels)
    assert not any("腕部" in lb for lb in accordion_labels)
    assert any("对话" in lb for lb in accordion_labels)

    # 两个相机用点选 Radio，不得再用会遮挡预览的下拉框
    assert not any(kw.get("elem_id") == "aux-mode-switch" for kw in dropdown_kwargs)
    aux_radios = [kw for kw in radio_kwargs if kw.get("elem_id") == "aux-mode-switch"]
    assert len(aux_radios) == 1
    assert list(aux_radios[0].get("choices") or []) == ["前置相机", "腕部相机"]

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
    assert "learning-status" in markdown_ids
    assert any(kw.get("elem_id") == "learning-targets" for kw in radio_kwargs)
    assert "scene-hint" not in markdown_ids
    assert any("场景对象" in b for b in markdown_bodies)
    assert any("在线学习" in b for b in markdown_bodies)

    joined = " ".join(button_labels)
    assert "注入失败" not in joined
    assert "重置场景" in joined
    assert "采集数据" in joined
    assert "取消采集" in joined
    assert "开始训练" in joined
    assert "mic-audio" in recorded["audio_ids"]
    mic_streams = [
        inst.stream for inst in recorded.get("audio_instances", [])
        if inst.stream.called
    ]
    assert mic_streams, "microphone stream must be wired"
    stream_kwargs = mic_streams[0].call_args.kwargs
    assert stream_kwargs.get("show_progress") == "hidden"
    assert stream_kwargs.get("queue") is False
    mic_stops = [
        inst.stop_recording for inst in recorded.get("audio_instances", [])
        if inst.stop_recording.called
    ]
    assert mic_stops, "stop_recording must flush voice_commit"
    assert mic_stops[0].call_args.args[0] is fake_app.voice_commit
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
    assert hasattr(LingxiApp, "voice_commit")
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


def test_voice_stream_buffers_without_auto_queue():
    """语音模式只累积；静音不再自动截句入队。"""
    import queue as queue_mod
    app = LingxiApp.__new__(LingxiApp)
    app._vad_lock = __import__("threading").Lock()
    app._vad_reset()
    app._switching = False
    app._scene_failed = False
    app._utt_queue = queue_mod.Queue()
    app.request_interrupt = MagicMock()
    app.logger = MagicMock()
    sr = 16000
    loud = (np.ones(int(sr * 0.4), dtype=np.int16) * 8000)
    quiet = np.zeros(int(sr * 1.5), dtype=np.int16)
    assert app._voice_stream((sr, loud)) > 0
    app._voice_stream((sr, quiet))
    assert app._utt_queue.empty()
    assert app._v_speech_sec >= LingxiApp.VAD_MIN_SPEECH_SEC
    assert sum(len(b) for b in app._vbuf) > 0
    html = app.voice_stream((sr, loud))
    assert "lingxi-voice-rms" in html
    assert 'data-rms="' in html


def test_voice_commit_queues_buffered_speech():
    import queue as queue_mod
    app = LingxiApp.__new__(LingxiApp)
    app._vad_lock = __import__("threading").Lock()
    app._vad_reset()
    app._utt_queue = queue_mod.Queue()
    app.logger = MagicMock()
    app._append = MagicMock()
    app._v_sr = 16000
    app._v_speech_sec = 0.8
    # 0.5s @ 16kHz → 超过 VAD_MIN_COMMIT_SEC
    app._vbuf = [np.ones(8000, dtype=np.int16)]
    app.voice_commit()
    assert not app._utt_queue.empty()
    audio, sr = app._utt_queue.get_nowait()
    assert sr == 16000
    assert len(audio) == 8000
    assert app._vbuf == []
    assert app._v_speech_sec == 0.0


def test_voice_commit_by_total_duration_not_rms():
    """停麦按缓冲总时长提交，不因能量门限误丢。"""
    import queue as queue_mod
    app = LingxiApp.__new__(LingxiApp)
    app._vad_lock = __import__("threading").Lock()
    app._vad_reset()
    app._utt_queue = queue_mod.Queue()
    app.logger = MagicMock()
    app._append = MagicMock()
    app._v_sr = 16000
    app._v_speech_sec = 0.0  # 从未越过 RMS 门限
    app._vbuf = [np.zeros(8000, dtype=np.int16)]  # 0.5s
    app.voice_commit()
    assert not app._utt_queue.empty()


def test_voice_commit_empty_when_buffer_too_short():
    import queue as queue_mod
    app = LingxiApp.__new__(LingxiApp)
    app._vad_lock = __import__("threading").Lock()
    app._vad_reset()
    app._utt_queue = queue_mod.Queue()
    app.logger = MagicMock()
    app._append = MagicMock()
    app._vbuf = [np.zeros(800, dtype=np.int16)]  # 0.05s
    app._v_speech_sec = 0.1
    app.voice_commit()
    assert app._utt_queue.empty()
    assert app._vbuf == []
    assert app._append.called


def test_tick_returns_single_aux_and_stays_readonly():
    """tick 单辅助图输出；切换态不触碰 env；无图用空态而非 None。"""
    app = LingxiApp.__new__(LingxiApp)
    app._aux_mode = AUX_MODE_RGBD
    app._aux_manual = False
    app._learning_was_active = False
    app._tts_out = __import__("collections").deque()
    app._interrupt_lock = __import__("threading").Lock()
    app._tts_gen = 0
    app._tts_stop_token = 0
    app._tts_stop_token_sent = 0
    app._last_cancel_metrics = {}
    app._chat_lock = __import__("threading").Lock()
    app.chat_log = []
    app._capture_read_refs = MagicMock(  # type: ignore[method-assign]
        return_value=("switching", 1, None, None, None))
    app.history = MagicMock(return_value=[])  # type: ignore[method-assign]
    out = app.tick()
    assert len(out) == 8
    hist, frame, status, aux, tts, label, choice, stop_sig = out
    assert frame is None
    assert aux is not None
    assert np.array_equal(aux, aux_empty_frame())
    assert "场景切换中" in status
    assert choice == "前置相机"
    assert "前置相机" in label
