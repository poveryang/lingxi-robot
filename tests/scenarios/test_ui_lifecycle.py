"""UI-SAFE-01 生命周期：流水线单所有者 + 连续切场景（slow）。"""

from __future__ import annotations

import threading
import time
from collections import defaultdict

import pytest

from lingxi.execution.orchestrator import Orchestrator
from lingxi.scene.registry import SCENES, build_scene
from lingxi.ui.app import LingxiApp

pytestmark = pytest.mark.slow


def wait_until(pred, timeout=60.0, interval=0.1):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return False


def _patch_voice(monkeypatch):
    monkeypatch.setattr("lingxi.voice.asr.WhisperASR", lambda **k: type("A", (), {
        "transcribe": staticmethod(lambda *a, **kw: ""),
    })())
    fake_tts = lambda **k: type("T", (), {  # noqa: E731
        "synthesize": staticmethod(lambda *a, **kw: None),
    })()
    monkeypatch.setattr("lingxi.voice.tts.EdgeTTS", fake_tts)
    monkeypatch.setattr("lingxi.voice.tts.PiperTTS", fake_tts)
    monkeypatch.setattr("lingxi.voice.tts.create_tts", fake_tts)
    monkeypatch.setattr("lingxi.memguard.MemoryGuard", lambda **k: type("M", (), {
        "start": lambda self: self,
    })())


# ---------- T2：分阶段 owner 身份 ----------
def test_t2_conveyor_idle_single_owner_thread():
    spec, env, session = build_scene("conveyor", seed=42)
    session.capture_every = 2
    ids = defaultdict(set)  # kind -> set of tids

    real_step, real_render = env.step, env.render
    real_snap = session.world.snapshot

    def step_wrap(*a, **k):
        ids["step"].add(threading.get_ident())
        return real_step(*a, **k)

    def render_wrap(*a, **k):
        ids["render"].add(threading.get_ident())
        return real_render(*a, **k)

    def snap_wrap(*a, **k):
        ids["snapshot"].add(threading.get_ident())
        return real_snap(*a, **k)

    env.step = step_wrap
    env.render = render_wrap
    session.world.snapshot = snap_wrap

    orch = Orchestrator(session, continuous=True, auto_start=False, logger=None)

    # Phase 0: bootstrap owner（构造线程 publish）
    ids.clear()
    boot_tid = threading.get_ident()
    orch.start()
    assert orch._monitor_alive
    monitor_tid = orch._monitor_thread.ident
    assert boot_tid in ids["render"] or boot_tid in ids["snapshot"]
    assert monitor_tid != boot_tid

    # Phase 1: 暴露后仅 monitor —— 清空再采（三类都必须非空且唯一）
    assert wait_until(lambda: session.total_steps >= 16, timeout=30)
    ids.clear()
    assert wait_until(
        lambda: (session.total_steps >= 40
                 and len(ids["step"]) > 0
                 and len(ids["render"]) > 0
                 and len(ids["snapshot"]) > 0),
        timeout=30,
    )
    assert ids["step"] == {monitor_tid}, ids["step"]
    assert ids["render"] == {monitor_tid}, ids["render"]
    assert ids["snapshot"] == {monitor_tid}, ids["snapshot"]
    assert len(ids["step"]) == 1 and len(ids["render"]) == 1 and len(ids["snapshot"]) == 1

    # Phase 2: UI 25fps 读缓存，不新增非 owner；三类仍非空
    ids.clear()
    t_end = time.time() + 2.0
    while time.time() < t_end:
        session.get_frame_view()
        orch.snapshot()
        time.sleep(1 / 25)
    assert wait_until(
        lambda: len(ids["step"]) > 0 and len(ids["render"]) > 0 and len(ids["snapshot"]) > 0,
        timeout=10,
    )
    assert ids["step"] == {monitor_tid}, ids["step"]
    assert ids["render"] == {monitor_tid}, ids["render"]
    assert ids["snapshot"] == {monitor_tid}, ids["snapshot"]
    frame, gen = session.get_frame_view()
    assert frame is not None
    assert gen == session.scene_generation

    orch.cancel()
    orch.wait(60)
    orch.close()
    env.close()


# ---------- T3：连续切场景 + 旧 owner 全退 + generation 单调 ----------
def test_t3_switch_scene_ten_times_no_stale_or_deadlock(monkeypatch):
    _patch_voice(monkeypatch)
    app = LingxiApp(seed=42, scene_key="desk")
    frame0, gen0 = app.session.get_frame_view()
    assert frame0 is not None
    gens = [gen0]
    cur = app.spec.cn_name
    alt = next(n for n in (sp.cn_name for sp in SCENES.values()) if n != cur)

    for i in range(10):
        target = alt if i % 2 == 0 else cur
        old_orch = app.orch
        old_monitor = getattr(old_orch, "_monitor_thread", None)
        old_task = getattr(old_orch, "_thread", None)
        old_life = app._owner_thread
        hist, frame, status = app.switch_scene(target)
        assert app._switching is False
        assert not app._scene_failed
        assert hist and "切换失败" not in hist[-1]["content"]
        assert frame is not None
        assert "场景切换中" not in status and "不可用" not in status
        view, gen = app.session.get_frame_view()
        assert view is not None
        assert gen == app._scene_gen
        assert gen > gens[-1], (gen, gens)
        gens.append(gen)
        for th in (old_monitor, old_task, old_life):
            if th is not None:
                assert not th.is_alive(), th
        for _ in range(5):
            app.tick()

    app._stop_owner(90)


# ---------- T4 slow：失败后不暴露旧帧，旧 env 零调用 ----------
def test_t4_build_failure_hides_old_frame(monkeypatch):
    _patch_voice(monkeypatch)
    app = LingxiApp(seed=42, scene_key="desk")
    old_frame = app.session.get_last_frame()
    old_env = app.env
    calls = {"step": 0, "render": 0, "snapshot": 0}
    real_step, real_render = old_env.step, old_env.render
    real_snap = app.session.world.snapshot

    def step_w(*a, **k):
        calls["step"] += 1
        return real_step(*a, **k)

    def render_w(*a, **k):
        calls["render"] += 1
        return real_render(*a, **k)

    def snap_w(*a, **k):
        calls["snapshot"] += 1
        return real_snap(*a, **k)

    old_env.step = step_w
    old_env.render = render_w
    app.session.world.snapshot = snap_w

    def boom(*a, **k):
        raise RuntimeError("forced build fail")

    app._run_on_owner = boom
    hist, frame, status = app.switch_scene(
        next(sp.cn_name for sp in SCENES.values() if sp.cn_name != app.spec.cn_name))
    assert app._scene_failed
    assert frame is None
    assert "不可用" in status
    assert app.camera_frame() is None
    assert app.camera_frame() is not old_frame
    calls["step"] = calls["render"] = calls["snapshot"] = 0
    for _ in range(10):
        app.tick()
    assert calls["step"] == 0
    assert calls["render"] == 0
    assert calls["snapshot"] == 0


# ---------- 并发读压力：tick 与 switch 交错 ----------
def test_t8_concurrent_tick_during_switch(monkeypatch):
    _patch_voice(monkeypatch)
    app = LingxiApp(seed=42, scene_key="desk")
    cur = app.spec.cn_name
    alt = next(n for n in (sp.cn_name for sp in SCENES.values()) if n != cur)
    errors = []
    stale = []
    stop = threading.Event()

    def reader():
        try:
            n = 0
            while n < 300 and not stop.is_set():
                out = app.tick()
                frame = out[1]
                if frame is not None:
                    # 非空帧时 app 必须未 failed，且 frame gen == 当前
                    if app._scene_failed:
                        stale.append("failed_with_frame")
                    elif app.session is not None:
                        f, g = app.session.get_frame_view()
                        if g != app._scene_gen:
                            stale.append(("gen_mismatch", g, app._scene_gen))
                app.camera_frame()
                app.status_text()
                app.percep_frame()
                n += 1
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    def switcher():
        try:
            for i in range(4):
                app.switch_scene(alt if i % 2 == 0 else cur)
                time.sleep(0.05)
        finally:
            stop.set()

    rt = threading.Thread(target=reader, daemon=True)
    st = threading.Thread(target=switcher, daemon=True)
    rt.start()
    st.start()
    rt.join(timeout=180)
    st.join(timeout=180)
    assert errors == [], errors
    assert stale == [], stale
    assert not app._scene_failed
    app._stop_owner(90)
