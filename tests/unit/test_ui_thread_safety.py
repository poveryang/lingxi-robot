"""UI-SAFE-01：Timer/UI 纯只读与 snapshot 缓存、Gradio 缓存配置。"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from lingxi.execution.orchestrator import Orchestrator, RobotState
from lingxi.ui import app as ui_app
from lingxi.ui.app import DELETE_CACHE, TIMER_INTERVAL_S, LingxiApp, build_app


class SpyWorld:
    def __init__(self):
        self.snapshot_calls = []
        self._snap = [{"id": "obj_a", "state": {}, "attributes": {}}]
        self.last_low_conf = []
        self._viz = None
        self._viz_lock = threading.Lock()
        self.learned_guest_ids = set()

    def snapshot(self):
        self.snapshot_calls.append(threading.get_ident())
        return list(self._snap)

    def viz_frame(self):
        with self._viz_lock:
            return None


def test_learned_guest_is_visible_and_marked_in_snapshot():
    session = SpySession()
    orch = Orchestrator(session, auto_start=False)
    orch._learned_guest_ids = {"rubiks_01"}
    snap = [{
        "id": "rubiks_01", "state": {},
        "attributes": {"guest": True},
    }]
    out = orch._filter_snapshot(snap)
    assert [item["id"] for item in out] == ["rubiks_01"]
    assert out[0]["attributes"]["learned"] is True
    assert out[0]["attributes"]["ui_label"] == "已学习"


class SpyEnv:
    def __init__(self):
        self.step_calls = []
        self.render_calls = []

    def step(self, action):
        self.step_calls.append(threading.get_ident())
        return None

    def render(self):
        self.render_calls.append(threading.get_ident())
        return np.zeros((48, 64, 3), dtype=np.uint8)

    def close(self):
        pass

    def reset(self, seed=None):
        return None


class SpySession:
    def __init__(self):
        self.env = SpyEnv()
        self.world = SpyWorld()
        self.control = SimpleNamespace(
            reset=lambda: None,
            checkpoint=lambda: None,
            request_cancel=lambda: None,
            request_pause=lambda: None,
            resume=lambda: None,
        )
        self.recording = False
        self.frames = []
        self.total_steps = 0
        self.step_listeners = []
        self.motion_listeners = []
        self.fault_queue = []
        self._frame_lock = threading.Lock()
        self.last_frame = None
        self.scene_generation = 0
        self.capture_every = 10**9
        self.gripper_state = 1

    def bump_scene_generation(self):
        with self._frame_lock:
            self.scene_generation += 1
            self.last_frame = None
            return self.scene_generation

    def capture_frame(self):
        frame = self.env.render()
        with self._frame_lock:
            self.last_frame = frame

    def get_frame_view(self):
        with self._frame_lock:
            return self.last_frame, self.scene_generation

    def get_last_frame(self):
        frame, _ = self.get_frame_view()
        return frame

    def get_frame_generation(self):
        _, gen = self.get_frame_view()
        return gen

    def settle(self, t=12):
        for _ in range(t):
            self.env.step(None)
            self.total_steps += 1
            for fn in self.step_listeners:
                fn()


def _make_ui_app_from_session(session, continuous=False):
    """绕过真实仿真/ASR：构造最小 LingxiApp 外壳供 tick 测试。"""
    app = LingxiApp.__new__(LingxiApp)
    app.seed = 42
    app.logger = MagicMock()
    app._switching = False
    app._scene_failed = False
    app._switch_lock = threading.Lock()
    app._owner_thread = None
    app._last_reply = ""
    app._vad_lock = threading.Lock()
    app._utt_queue = __import__("queue").Queue()
    app._tts_out = __import__("collections").deque()
    app._interrupt_lock = threading.Lock()
    app._tts_gen = 0
    app._tts_stop_token = 0
    app._tts_stop_token_sent = 0
    app._last_cancel_metrics = {}
    app._vad_speech_armed = True
    app._chat_lock = threading.Lock()
    app.chat_log = []
    app._dm_lock = threading.Lock()
    app._events = __import__("collections").deque()
    app.session = session
    app.env = session.env
    app._scene_gen = 1
    app._aux_mode = ui_app.AUX_MODE_RGBD
    app._aux_manual = False
    app._enroll_was_active = False
    session.scene_generation = 1
    app.spec = SimpleNamespace(cn_name="测试桌面", ui_hint="hint", continuous=continuous,
                               narration="detailed")
    app.orch = Orchestrator(session, continuous=continuous, auto_start=False,
                            logger=MagicMock())
    app.orch.start()
    app.dm = SimpleNamespace(
        state=SimpleNamespace(value="idle"),
        standing_desc=[],
        robot_busy=False,
        handle=MagicMock(return_value=SimpleNamespace(
            reply="ok", control=None, patch_target_id=None, rule_query=None,
            standing_rules=[], goals=[], state=SimpleNamespace(value="idle"),
        )),
        amend_last_reply=MagicMock(),
        reset=MagicMock(),
        ask_low_conf=MagicMock(),
    )
    app.asr = MagicMock()
    app.tts = MagicMock()
    app.memguard = MagicMock()
    return app


# ---------- T5：snapshot 只读缓存 ----------
def test_t5_snapshot_idle_never_calls_world_snapshot():
    session = SpySession()
    orch = Orchestrator(session, continuous=False, auto_start=False, logger=MagicMock())
    orch.start()
    n_after_start = len(session.world.snapshot_calls)
    assert n_after_start >= 1
    for _ in range(20):
        snap = orch.snapshot()
        assert isinstance(snap, list)
    assert len(session.world.snapshot_calls) == n_after_start
    assert orch.state == RobotState.IDLE
    assert not orch._monitor_alive


# ---------- T1：tick×20 零 env 触碰 ----------
def test_t1_tick_twenty_times_zero_env_calls():
    session = SpySession()
    app = _make_ui_app_from_session(session, continuous=False)
    # start() 已在所有者（本测试线程）发布；清空计数，模拟 Timer 线程
    session.env.step_calls.clear()
    session.env.render_calls.clear()
    session.world.snapshot_calls.clear()

    ui_tid = threading.get_ident()
    for _ in range(20):
        out = app.tick()
        assert out[1] is not None or session.get_last_frame() is not None
        assert "obj_a" in out[2]

    assert session.env.step_calls == []
    assert session.env.render_calls == []
    assert session.world.snapshot_calls == []
    # 确认是在"UI 线程"上下文统计（本测即当前线程）
    assert ui_tid == threading.get_ident()


def test_tick_chat_output_only_changes_when_messages_change():
    session = SpySession()
    app = _make_ui_app_from_session(session, continuous=False)
    first = app._history_for_tick()
    second = app._history_for_tick()
    assert first == []
    assert second == ui_app.gr.skip()
    app._append("user", "新消息")
    changed = app._history_for_tick()
    assert changed == [{"role": "user", "content": "新消息"}]


# ---------- T4：_switching / 失败态不暴露旧帧 ----------
def test_t4_switching_tick_returns_status_without_env():
    session = SpySession()
    app = _make_ui_app_from_session(session)
    session.env.render_calls.clear()
    session.world.snapshot_calls.clear()
    app._switching = True
    hist, frame, status, aux, tts, *_rest = app.tick()
    assert frame is None
    assert "场景切换中" in status
    assert aux is not None
    assert np.array_equal(aux, ui_app.aux_empty_frame())
    assert session.env.render_calls == []
    assert session.world.snapshot_calls == []
    assert app.camera_frame() is None
    assert "场景切换中" in app.status_text()


def test_t4_switch_failure_invalidates_old_frame():
    session = SpySession()
    app = _make_ui_app_from_session(session)
    old_frame = session.get_last_frame()
    assert old_frame is not None
    old_frame_id = id(old_frame)

    def boom(*_a, **_k):
        raise RuntimeError("boom")

    app._run_on_owner = boom
    hist, frame, status = app.switch_scene("桌面协作")
    assert app._switching is False
    assert app._scene_failed is True
    assert app.session is None
    assert app.orch is None
    assert frame is None
    assert "不可用" in status
    # close/teardown 之后的增量必须为 0
    session.env.step_calls.clear()
    session.env.render_calls.clear()
    session.world.snapshot_calls.clear()
    _h, tick_frame, tick_status, *_ = app.tick()
    assert tick_frame is None
    assert id(tick_frame) != old_frame_id
    assert "不可用" in tick_status
    assert app.camera_frame() is None
    assert session.env.step_calls == []
    assert session.env.render_calls == []
    assert session.world.snapshot_calls == []


def test_t4_ctl_rejects_while_switching():
    session = SpySession()
    app = _make_ui_app_from_session(session)
    app._switching = True
    app._ctl(lambda o: o.pause(), "暂停")
    assert any("切换" in m["content"] or "不可用" in m["content"] for m in app.chat_log)


def test_t4_tick_bundle_same_generation():
    session = SpySession()
    app = _make_ui_app_from_session(session)
    frame, status, percep = app._read_view_bundle()
    assert frame is not None
    assert "obj_a" in status
    f2, g2 = session.get_frame_view()
    assert g2 == app._scene_gen
    assert id(frame) == id(f2)


# ---------- T8：tick 读路径与 invalidate 真实并发 ----------
def test_t8_concurrent_tick_vs_invalidate_no_stale_frame():
    import time

    session = SpySession()
    app = _make_ui_app_from_session(session)
    old_env = session.env
    errors = []
    seen_frames = []
    stop = threading.Event()

    def reader():
        try:
            for _ in range(400):
                if stop.is_set():
                    break
                out = app.tick()
                frame = out[1]
                status = out[2]
                # 同一次 tick 的 frame/status 不得一边有帧一边是失败占位
                if frame is not None:
                    assert "不可用" not in status
                    assert "切换中" not in status
                    seen_frames.append(id(frame))
                app.camera_frame()
                app.status_text()
                app.percep_frame()
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    def switcher():
        time.sleep(0.01)
        for _ in range(20):
            with app._switch_lock:
                app._switching = True
                try:
                    app._stop_owner(2)
                    # 记录 close 后增量
                    n0 = (len(old_env.step_calls), len(old_env.render_calls),
                          len(session.world.snapshot_calls))
                    app._invalidate_scene()
                    n1 = (len(old_env.step_calls), len(old_env.render_calls),
                          len(session.world.snapshot_calls))
                    assert n1 == n0
                    # 模拟短暂 rebuild 成功
                    app.session = session
                    app.env = old_env
                    app.orch = Orchestrator(session, continuous=False, auto_start=False,
                                            logger=MagicMock())
                    app.orch.start()
                    app.dm = app.dm or SimpleNamespace(state=SimpleNamespace(value="idle"))
                    app._scene_gen += 1
                    with session._frame_lock:
                        session.scene_generation = app._scene_gen
                    app._scene_failed = False
                finally:
                    app._switching = False
            time.sleep(0.005)
        stop.set()

    # 重建时 dm 可能被 invalidate 清掉
    app.dm = SimpleNamespace(
        state=SimpleNamespace(value="idle"),
        standing_desc=[], robot_busy=False,
        handle=MagicMock(), amend_last_reply=MagicMock(), reset=MagicMock(),
        ask_low_conf=MagicMock(),
    )

    rt = threading.Thread(target=reader, daemon=True)
    st = threading.Thread(target=switcher, daemon=True)
    rt.start()
    st.start()
    rt.join(timeout=15)
    st.join(timeout=15)
    assert errors == [], errors
    # 至少经历过重建；最终可用时帧 gen 一致
    assert app._scene_gen >= 1
    if not app._scene_failed and app.session is not None:
        f, g = app.session.get_frame_view()
        assert g == app._scene_gen
        assert f is not None


def test_t9_partial_build_cleanup_closes_env():
    closed = {"env": 0, "orch": 0}
    fake_env = SpyEnv()
    fake_env.close = lambda: closed.__setitem__("env", closed["env"] + 1)
    fake_session = SpySession()
    fake_session.env = fake_env

    app = LingxiApp.__new__(LingxiApp)
    app.seed = 42
    app.logger = MagicMock()
    app._scene_gen = 0
    app._scene_failed = True
    app.env = fake_env
    app.session = fake_session
    app.orch = MagicMock()
    app.orch.cancel = MagicMock()
    app.orch.wait = MagicMock()
    app.orch.close = MagicMock(side_effect=lambda: closed.__setitem__("orch", closed["orch"] + 1))
    app.dm = None
    app._cleanup_partial_build()
    assert closed["orch"] == 1
    assert closed["env"] == 1
    assert app.env is None and app.session is None and app.orch is None

    # _build_owner：env 已创建后 Orchestrator 失败 → cleanup 关 env
    closed["env"] = 0

    def build_then_fail(key, seed=42):
        return (SimpleNamespace(cn_name="桌面协作", ui_hint="h", continuous=False,
                                narration="detailed"),
                fake_env, fake_session)

    app2 = LingxiApp.__new__(LingxiApp)
    app2.seed = 42
    app2.logger = MagicMock()
    app2._scene_gen = 0
    app2._scene_failed = True
    app2.env = None
    app2.session = None
    app2.orch = None
    app2.dm = None
    app2._events = __import__("collections").deque()
    with patch.object(ui_app, "build_scene", side_effect=build_then_fail), \
         patch.object(ui_app, "Orchestrator", side_effect=RuntimeError("fail after env")):
        with pytest.raises(RuntimeError, match="fail after env"):
            app2._build_owner("desk")
    assert app2.env is None
    assert app2.orch is None
    assert closed["env"] == 1


# ---------- T7：控制提交与 switch 并发，旧 env 关闭后零触碰 ----------
def test_t7_concurrent_submit_and_switch_drops_stale_plans():
    import time

    session = SpySession()
    app = _make_ui_app_from_session(session)
    old_env = session.env
    old_orch = app.orch
    submits = []
    old_orch.submit = lambda plan: submits.append(("old", plan)) or True

    barrier = threading.Barrier(2)
    results = {}

    def slow_handle(text, snap):
        barrier.wait(timeout=5)
        time.sleep(0.05)
        return SimpleNamespace(
            reply="将执行",
            control=None,
            patch_target_id=None,
            rule_query=None,
            standing_rules=[],
            goals=[object()],  # 若误 commit 会进 make_plan
            state=SimpleNamespace(value="idle"),
        )

    app.dm.handle = slow_handle

    def switcher():
        barrier.wait(timeout=5)
        with app._switch_lock:
            app._switching = True
            try:
                app._stop_owner(5)
                app._invalidate_scene()
            finally:
                app._switching = False
        results["switched"] = True

    t = threading.Thread(target=switcher, daemon=True)
    t.start()
    with patch("lingxi.ui.app.make_plan", side_effect=AssertionError("stale plan")):
        app._user_message("把苹果放进左边盒子")
    t.join(timeout=5)
    assert results.get("switched")
    assert app._scene_failed
    assert submits == []
    old_env.step_calls.clear()
    old_env.render_calls.clear()
    session.world.snapshot_calls.clear()
    app.tick()
    app.camera_frame()
    app.status_text()
    assert old_env.step_calls == []
    assert old_env.render_calls == []
    assert session.world.snapshot_calls == []


def test_t7_generation_recheck_drops_commit():
    session = SpySession()
    app = _make_ui_app_from_session(session)
    ok, gen, orch, dm, snap = app._try_begin_control()
    assert ok
    app._scene_gen += 1  # 模拟切换
    committed, msg = app._try_commit_control(gen, lambda o: o.submit("x"))
    assert committed is False
    assert "切换" in msg


# ---------- T6：delete_cache + queue=False ----------
def test_t6_blocks_delete_cache_and_timer_queue_false():
    assert DELETE_CACHE == (60, 120)
    assert TIMER_INTERVAL_S == 0.04

    recorded = {}

    class FakeBlocks:
        def __init__(self, *a, **kw):
            recorded["delete_cache"] = kw.get("delete_cache")
            recorded["title"] = kw.get("title")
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
            return MagicMock()

    fake_app = MagicMock()
    fake_app.spec = SimpleNamespace(cn_name="桌面协作", ui_hint="h")
    fake_app.camera_frame.return_value = None
    fake_app.percep_frame.return_value = None
    fake_app.aux_frame.return_value = None
    fake_app.aux_choice.return_value = "前置相机"
    fake_app.aux_label.return_value = "前置相机（上：检测｜下：深度）"
    fake_app.status_text.return_value = "s"
    fake_app.training_ui.return_value = (0.0, "训练尚未开始")
    fake_app.learning_panel_ui.return_value = {
        "phase": "empty", "message": "无可学习对象", "collect": False,
        "cancel": False, "train": False, "cloud": None,
        "coverage": "", "train_percent": 0.0,
        "objects": [], "selected": None,
        "recollect": False,
    }
    fake_app.tick.return_value = (
        [], None, "s", None, ui_app.gr.skip(),
        fake_app.aux_label.return_value, "前置相机",
    )
    fake_app.set_aux_mode.return_value = (
        None, fake_app.aux_label.return_value, "前置相机")

    with patch.object(ui_app, "LingxiApp", return_value=fake_app), \
         patch.object(ui_app.gr, "Blocks", FakeBlocks), \
         patch.object(ui_app.gr, "Timer", FakeTimer), \
         patch.object(ui_app.gr, "Row", MagicMock()), \
         patch.object(ui_app.gr, "Column", MagicMock()), \
         patch.object(ui_app.gr, "Markdown", MagicMock()), \
         patch.object(ui_app.gr, "Dropdown", MagicMock()), \
         patch.object(ui_app.gr, "Radio", MagicMock()), \
         patch.object(ui_app.gr, "Image", MagicMock()) as image_mock, \
         patch.object(ui_app.gr, "Slider", MagicMock()), \
         patch.object(ui_app.gr, "Button", MagicMock()), \
         patch.object(ui_app.gr, "Audio", MagicMock()), \
         patch.object(ui_app.gr, "Textbox", MagicMock()), \
         patch.object(ui_app.gr, "Accordion", MagicMock()), \
         patch.object(ui_app.gr, "Chatbot", MagicMock()), \
         patch.object(ui_app.gr, "HTML", MagicMock()), \
         patch.dict(ui_app.SCENES, {
             "desk": SimpleNamespace(cn_name="桌面协作", ui_hint="h"),
         }, clear=False):
        # Dropdown choices 需要 SCENES.values()
        demo = build_app(seed=0)

    assert recorded["delete_cache"] == (60, 120)
    assert demo.delete_cache == (60, 120)
    assert recorded["title"] == "灵犀万象"
    assert recorded["timer_queue"] is False
    assert 0.04 in recorded["timer_intervals"]
    assert 0.25 in recorded["timer_intervals"]
    assert image_mock.call_count == 3  # 全局 + 单辅助预览 + 学习点云
    assert all(call.kwargs["format"] == "jpeg" for call in image_mock.call_args_list)


def test_t6_delete_cache_scope_does_not_target_videos():
    """delete_cache 只清 Gradio temp_file_sets，不指向 artifacts/videos。"""
    from gradio.route_utils import delete_files_created_by_app
    from pathlib import Path
    import tempfile

    video_dir = Path(tempfile.mkdtemp()) / "videos"
    video_dir.mkdir()
    keep = video_dir / "task_01.mp4"
    keep.write_bytes(b"fake-mp4")

    blocks = SimpleNamespace(
        blocks={},
        temp_file_sets=[set()],
    )
    # 不应删除视频路径（未登记进 temp_file_sets）
    delete_files_created_by_app(blocks, age=0)
    assert keep.exists()


# ---------- 辅助：camera_frame 不 render ----------
def test_camera_frame_idle_does_not_render():
    session = SpySession()
    app = _make_ui_app_from_session(session)
    session.env.render_calls.clear()
    assert app.orch.state == RobotState.IDLE
    frame = app.camera_frame()
    assert frame is not None
    assert session.env.render_calls == []
