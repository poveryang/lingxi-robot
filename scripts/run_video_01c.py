#!/usr/bin/env python
"""VIDEO-01C：生产 UI 常开、服务端连续录像与双场景 5 分钟 soak。"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT / "artifacts" / "videos" / "video-01"


def rss_mib() -> float:
    with open("/proc/self/status") as stream:
        for line in stream:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("VmRSS unavailable")


def tree_stats(root: Path) -> tuple[int, int]:
    files = total = 0
    for base, _dirs, names in os.walk(root):
        for name in names:
            try:
                stat = (Path(base) / name).stat()
            except OSError:
                continue
            files += 1
            total += stat.st_size
    return files, total


def linear_slope_mib_per_minute(samples: list[dict], after_s: float) -> float:
    points = [(row["elapsed_s"], row["rss_mib"])
              for row in samples if row["elapsed_s"] >= after_s]
    if len(points) < 2:
        return float("nan")
    xs, ys = zip(*points)
    xbar, ybar = statistics.mean(xs), statistics.mean(ys)
    denom = sum((x - xbar) ** 2 for x in xs)
    return 60 * sum((x - xbar) * (y - ybar) for x, y in points) / denom


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=("desk", "conveyor"), required=True)
    parser.add_argument("--duration", type=float, default=300.0)
    parser.add_argument("--task-at", type=float, default=None)
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--platform-observe", type=float, default=0.0,
                        help="缓冲到顶后继续观察的秒数；0=固定 duration")
    parser.add_argument("--no-save", action="store_true",
                        help="只做平台 soak，不覆盖已有样片")
    args = parser.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = VIDEO_DIR / "soak" / f"{args.scene}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix=f"video01c-{args.scene}-", dir="/tmp"))
    os.environ["GRADIO_TEMP_DIR"] = str(temp_root)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

    # 必须在 GRADIO_TEMP_DIR 之后导入。
    from lingxi.agent.planner import make_plan
    from lingxi.agent.schemas import ActionType, ObjectQuery, StandingRule
    from lingxi.dialogue.manager import TaskGoal
    from lingxi.scene.registry import SCENES
    from lingxi.ui import app as ui_app

    task_at = args.task_at if args.task_at is not None else max(5.0, args.duration - 90.0)
    sample_path = VIDEO_DIR / f"{args.scene}_960x720_25fps.mp4"
    samples: list[dict] = []
    events: list[dict] = []
    event_lock = threading.Lock()
    failures: list[str] = []
    firefox: subprocess.Popen | None = None
    demo = app = None
    idle_stop: threading.Event | None = None
    idle_thread: threading.Thread | None = None
    replacement_wall: float | None = None
    platform_reached_s: float | None = None
    task_submitted = replacement_ok = False

    try:
        app = ui_app.LingxiApp(seed=args.seed, scene_key=args.scene)
        orch, session = app.orch, app.session
        original_event = orch.on_event

        def on_event(event):
            with event_lock:
                events.append({
                    "ts": time.time(), "kind": event.kind,
                    "message": event.message, "data": event.data,
                })
            original_event(event)

        orch.on_event = on_event

        # build_app 使用同一个生产 app，避免另建第二套 env。
        original_cls = ui_app.LingxiApp
        ui_app.LingxiApp = lambda seed=42: app
        try:
            demo = ui_app.build_app(seed=args.seed)
        finally:
            ui_app.LingxiApp = original_cls

        launch_errors: list[str] = []

        def launch():
            try:
                demo.launch(server_name="127.0.0.1", server_port=args.port,
                            share=False, prevent_thread_lock=True)
            except Exception as exc:  # noqa: BLE001
                launch_errors.append(repr(exc))

        threading.Thread(target=launch, name="video01c-gradio", daemon=True).start()
        for _ in range(120):
            if launch_errors:
                raise RuntimeError(f"UI launch failed: {launch_errors}")
            try:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{args.port}/", timeout=1) as response:
                    if response.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
        else:
            raise TimeoutError("UI did not become healthy")

        profile = tempfile.mkdtemp(prefix=f"video01c-firefox-{args.scene}-", dir="/tmp")
        firefox = subprocess.Popen([
            "/usr/lib/firefox/firefox", "--headless", "--new-instance",
            "--profile", profile, f"http://127.0.0.1:{args.port}",
        ], stdout=subprocess.DEVNULL, stderr=(out / "firefox.stderr.log").open("w"))
        time.sleep(5)
        if firefox.poll() is not None:
            raise RuntimeError(f"Firefox exited early: {firefox.returncode}")

        session.start_recording(external=True)

        def start_idle_capture():
            nonlocal idle_stop, idle_thread
            idle_stop = threading.Event()

            def loop():
                target = time.monotonic()
                while not idle_stop.is_set():
                    session.capture_frame()
                    target += 0.02  # 50Hz producer；session 按墙钟采样为 25fps
                    idle_stop.wait(max(0.0, target - time.monotonic()))

            idle_thread = threading.Thread(
                target=loop, name="video01c-desk-owner", daemon=True)
            idle_thread.start()

        def stop_idle_capture():
            if idle_stop is not None:
                idle_stop.set()
            if idle_thread is not None:
                idle_thread.join(10)
                if idle_thread.is_alive():
                    raise RuntimeError("desk idle owner did not stop")

        if args.scene == "desk":
            start_idle_capture()
        else:
            initial_rule = StandingRule(
                action=ActionType.PLACE_IN,
                object_query=ObjectQuery(category="padlock"),
                target_id="defect_bin_01",
                description="挂锁 → 废料盒",
                zone=SCENES["conveyor"].pickup_zone,
            )
            if not orch.start_standing(initial_rule):
                raise RuntimeError("initial conveyor standing rule rejected")

        started_wall = time.time()
        started_mono = time.monotonic()
        next_sample = 0.0
        desk_task_finished = False

        while True:
            elapsed = time.monotonic() - started_mono
            if (args.platform_observe > 0 and platform_reached_s is not None
                    and elapsed - platform_reached_s >= args.platform_observe):
                break
            if elapsed >= args.duration:
                if args.platform_observe > 0:
                    raise RuntimeError(
                        f"recording platform not observed for {args.platform_observe}s "
                        f"within safety timeout {args.duration}s")
                break
            if firefox.poll() is not None:
                raise RuntimeError(f"Firefox exited during soak: {firefox.returncode}")

            if elapsed >= task_at and not task_submitted:
                if args.scene == "desk":
                    stop_idle_capture()
                    plan = make_plan(
                        TaskGoal(ActionType.PLACE_IN, "banana_01", "left_bin_01"),
                        orch.snapshot(),
                    )
                    if not orch.submit(plan):
                        raise RuntimeError("desk task submission rejected")
                    task_submitted = True
                else:
                    replacement = StandingRule(
                        action=ActionType.PLACE_IN,
                        object_query=ObjectQuery(category="clamp"),
                        target_id="good_bin_01",
                        description="夹钳 → 成品盒",
                        zone=SCENES["conveyor"].pickup_zone,
                    )
                    replacement_wall = time.time()
                    replacement_ok = orch.replace_standing([replacement])
                    task_submitted = True
                    if not replacement_ok:
                        raise RuntimeError("conveyor atomic replacement rejected")

            if args.scene == "desk" and task_submitted and not desk_task_finished:
                task = getattr(orch, "_thread", None)
                if task is not None and not task.is_alive():
                    with event_lock:
                        done = any(e["kind"] == "plan_done" for e in events)
                        failed = any(e["kind"] == "plan_failed" for e in events)
                    if failed or not done:
                        raise RuntimeError("desk grab/place task did not complete successfully")
                    desk_task_finished = True
                    start_idle_capture()

            if elapsed >= next_sample:
                cache_files, cache_bytes = tree_stats(temp_root)
                samples.append({
                    "elapsed_s": round(elapsed, 3),
                    "rss_mib": round(rss_mib(), 3),
                    "frames": len(session.frames),
                    "buffer_bytes": session.frames.total_bytes,
                    "encode_dropped": session.frames.dropped_frames,
                    "ring_evicted": session.frames.evicted_frames,
                    "pending": session.frames._pending.qsize(),
                    "cache_files": cache_files,
                    "cache_bytes": cache_bytes,
                    "robot_state": orch.state.value,
                    "firefox_alive": firefox.poll() is None,
                })
                next_sample += 5.0
            if (platform_reached_s is None
                    and (len(session.frames) >= session.frames.max_frames
                         or session.frames.total_bytes >= session.frames.max_bytes)):
                platform_reached_s = elapsed
            time.sleep(0.05)

        if args.scene == "desk":
            stop_idle_capture()
            if not desk_task_finished:
                raise RuntimeError("desk task unfinished at soak end")
        else:
            with event_lock:
                before = [e for e in events if e["kind"] == "plan_done"
                          and replacement_wall is not None and e["ts"] < replacement_wall]
                after = [e for e in events if e["kind"] == "plan_done"
                         and replacement_wall is not None and e["ts"] >= replacement_wall]
            if not replacement_ok or not before or not after:
                raise RuntimeError(
                    f"conveyor task evidence incomplete: before={len(before)} after={len(after)}")

        session.stop_recording()
        if args.no_save:
            saved = None
        else:
            saved = session.flush_video(sample_path)
            if saved is None:
                raise RuntimeError("recording buffer was empty")

        stable_start = (platform_reached_s if args.platform_observe > 0
                        else max(0.0, args.duration - 60.0))
        stable = [row for row in samples if row["elapsed_s"] >= stable_start]
        rss_delta = stable[-1]["rss_mib"] - stable[0]["rss_mib"]
        buffer_delta = stable[-1]["buffer_bytes"] - stable[0]["buffer_bytes"]
        cache_delta = stable[-1]["cache_bytes"] - stable[0]["cache_bytes"]
        rss_slope_platform = linear_slope_mib_per_minute(samples, stable_start)
        slope = rss_slope_platform
        rss_range = max(row["rss_mib"] for row in stable) - min(
            row["rss_mib"] for row in stable)
        rss_monotonic = all(
            b["rss_mib"] >= a["rss_mib"] - 0.25
            for a, b in zip(stable, stable[1:]))
        cache_window = [row for row in samples if row["elapsed_s"] >= 120.0]
        cache_declines = sum(
            b["cache_files"] < a["cache_files"]
            or b["cache_bytes"] < a["cache_bytes"]
            for a, b in zip(cache_window, cache_window[1:]))
        if args.platform_observe > 0:
            memory_stable = (
                platform_reached_s is not None
                and stable[-1]["elapsed_s"] - stable[0]["elapsed_s"] >= 115.0
                and rss_range <= 40.0
                and not (rss_monotonic and rss_slope_platform > 5.0)
                and cache_declines >= 1
            )
        else:
            memory_stable = (
                rss_delta <= 8.0
                and abs(buffer_delta) <= 8 * 1024 * 1024
                and abs(cache_delta) <= 8 * 1024 * 1024
            )
        report = {
            "pass": memory_stable,
            "scene": args.scene,
            "duration_requested_s": args.duration,
            "duration_actual_s": time.time() - started_wall,
            "task_at_s": task_at,
            "sample_path": None if args.no_save else str(sample_path),
            "event_log": str(app.logger.path),
            "replacement_success": replacement_ok if args.scene == "conveyor" else None,
            "events": events,
            "samples": samples,
            "rss_slope_last_120s_mib_per_min": slope,
            "platform": {
                "reached_at_s": platform_reached_s,
                "observed_s": (None if platform_reached_s is None
                               else time.monotonic() - started_mono
                               - platform_reached_s),
                "rss_slope_mib_per_min": rss_slope_platform,
                "rss_range_mib": rss_range,
                "rss_monotonic_with_0_25mib_tolerance": rss_monotonic,
                "cache_declines_after_120s": cache_declines,
            },
            "steady_last_60s": {
                "pass": memory_stable,
                "rss_delta_mib": rss_delta,
                "buffer_delta_bytes": buffer_delta,
                "cache_delta_bytes": cache_delta,
            },
            "limits": {
                "max_frames": session.frames.max_frames,
                "max_bytes": session.frames.max_bytes,
                "pending_max": session.frames._pending.maxsize,
            },
        }
        (out / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps({k: v for k, v in report.items()
                          if k not in ("events", "samples")}, ensure_ascii=False, indent=2))
        print(f"EVIDENCE={out}")
        if not memory_stable:
            print("STOP: last 60s memory/cache window was not stable")
            return 1
        return 0
    except Exception as exc:  # noqa: BLE001
        failures.append(repr(exc))
        (out / "FAILURE.json").write_text(json.dumps({
            "pass": False, "scene": args.scene, "error": repr(exc),
            "samples": samples, "events": events,
        }, ensure_ascii=False, indent=2))
        print(f"STOP: {exc!r}")
        print(f"EVIDENCE={out}")
        return 1
    finally:
        if idle_stop is not None:
            idle_stop.set()
        if idle_thread is not None:
            idle_thread.join(10)
        if app is not None:
            try:
                app.session.stop_recording()
            except Exception:
                pass
            try:
                app._stop_owner()
            except Exception:
                pass
            try:
                app.logger.close()
            except Exception:
                pass
        if firefox is not None and firefox.poll() is None:
            firefox.terminate()
            try:
                firefox.wait(10)
            except subprocess.TimeoutExpired:
                firefox.kill()
                firefox.wait(5)
        if demo is not None:
            try:
                demo.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
