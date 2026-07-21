#!/usr/bin/env python3
"""CONV-01-TRAIN：无 UI、真实模型的连续分拣运行证据。"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import threading
import time
from pathlib import Path

from lingxi.agent.schemas import ActionType, ObjectQuery, StandingRule
from lingxi.execution.orchestrator import Orchestrator
from lingxi.obs import JsonlLogger
from lingxi.scene.registry import SCENES, build_scene


PLACE_RE = re.compile(r"已将 (part_(?:padlock|clamp)_\d+) 放入 (\w+)")
PICK_RE = re.compile(r"已抓取 (part_(?:padlock|clamp)_\d+)")


class EvidenceLogger:
    def __init__(self, path: Path):
        self.sink = JsonlLogger(path)
        self.lock = threading.Lock()
        self.placements: list[dict] = []
        self.picks: list[dict] = []
        self.pick_failures: list[dict] = []

    def log(self, source: str, kind: str, **fields):
        now = time.time()
        self.sink.log(source, kind, **fields)
        if source != "exec" or kind != "skill_result":
            return
        if fields.get("skill") == "pick" and not fields.get("success"):
            with self.lock:
                self.pick_failures.append({
                    "ts": now,
                    "error_code": fields.get("error_code"),
                    "phase": fields.get("phase"),
                    "message": fields.get("message"),
                    "perception_source": fields.get("perception_source"),
                    "detected_position": fields.get("detected_position"),
                    "gt_position": fields.get("gt_position"),
                    "position_error_cm": fields.get("position_error_cm"),
                })
            return
        if not fields.get("success"):
            return
        match = PLACE_RE.fullmatch(str(fields.get("message", "")))
        pick_match = PICK_RE.fullmatch(str(fields.get("message", "")))
        with self.lock:
            if match:
                self.placements.append({
                    "ts": now,
                    "object_id": match.group(1),
                    "target_id": match.group(2),
                })
            if pick_match:
                self.picks.append({
                    "ts": now,
                    "object_id": pick_match.group(1),
                    "perception_source": fields.get(
                        "perception_source", "gt_fallback"),
                    "decision_frame_ts": fields.get("decision_frame_ts"),
                    "detected_shape": fields.get("detected_shape"),
                    "detection_confidence": fields.get("detection_confidence"),
                    "detected_position": fields.get("detected_position"),
                    "gt_position": fields.get("gt_position"),
                    "position_error_cm": fields.get("position_error_cm"),
                })

    def snapshot(self) -> list[dict]:
        with self.lock:
            return list(self.placements)

    def pick_snapshot(self) -> list[dict]:
        with self.lock:
            return list(self.picks)

    def pick_failure_snapshot(self) -> list[dict]:
        with self.lock:
            return list(self.pick_failures)

    def close(self):
        self.sink.close()


def rule(category: str, target: str, description: str) -> StandingRule:
    return StandingRule(
        action=ActionType.PLACE_IN,
        object_query=ObjectQuery(category=category),
        target_id=target,
        description=description,
        zone=SCENES["conveyor"].pickup_zone,
    )


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * q)))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out", type=Path,
        default=Path("artifacts/logs/conv-01-train/runtime_5min_j.json"),
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out.with_suffix(".jsonl")
    logger = EvidenceLogger(jsonl_path)
    spec = env = session = orch = None
    timing_lock = threading.Lock()
    perception_ms: list[float] = []
    capture_ms: list[float] = []
    stage_ms: dict[str, list[float]] = {
        name: [] for name in (
            "camera_capture", "yolo_inference", "depth_backprojection",
            "deduplication", "tracking", "binding", "fov_geometry", "world_model_update",
            "evidence_record", "visualization", "residual",
        )
    }
    current_stage: dict[str, float] | None = None
    active_samples = 0
    active_fallback_samples = 0
    pipeline_samples = 0
    fallback_frames = 0
    fallback_occurrences = 0
    out_of_fov_frames = 0
    out_of_fov_occurrences = 0
    off_scene_occurrences = 0
    evidence_samples: list[dict] = []
    switch_return_ts: float | None = None
    switch_ok = False
    started = time.time()
    ended = started

    try:
        spec, env, session = build_scene("conveyor", seed=args.seed)
        session.capture_every = 10**9
        world = session.world
        import lingxi.perception.model_detector as detector_mod

        original_capture_rgbd = detector_mod.capture_rgbd
        original_detection_from_mask = detector_mod.detection_from_mask
        original_predict = world._model._model.predict
        original_tracker_update = world._tracker.update
        original_binding_apply = world._binding.apply
        original_capture = world._model.capture

        def add_stage(name: str, elapsed_ms: float):
            if current_stage is not None:
                current_stage[name] = current_stage.get(name, 0.0) + elapsed_ms

        def measured_capture_rgbd(*call_args, **call_kwargs):
            t0 = time.perf_counter()
            result = original_capture_rgbd(*call_args, **call_kwargs)
            add_stage("camera_capture", (time.perf_counter() - t0) * 1000.0)
            return result

        def measured_predict(*call_args, **call_kwargs):
            t0 = time.perf_counter()
            result = original_predict(*call_args, **call_kwargs)
            add_stage("yolo_inference", (time.perf_counter() - t0) * 1000.0)
            return result

        def measured_detection_from_mask(*call_args, **call_kwargs):
            t0 = time.perf_counter()
            result = original_detection_from_mask(*call_args, **call_kwargs)
            add_stage("depth_backprojection", (time.perf_counter() - t0) * 1000.0)
            return result

        def measured_tracker_update(*call_args, **call_kwargs):
            t0 = time.perf_counter()
            result = original_tracker_update(*call_args, **call_kwargs)
            add_stage("tracking", (time.perf_counter() - t0) * 1000.0)
            return result

        def measured_binding_apply(*call_args, **call_kwargs):
            t0 = time.perf_counter()
            result = original_binding_apply(*call_args, **call_kwargs)
            add_stage("binding", (time.perf_counter() - t0) * 1000.0)
            return result

        detector_mod.capture_rgbd = measured_capture_rgbd
        detector_mod.detection_from_mask = measured_detection_from_mask
        world._model._model.predict = measured_predict
        world._tracker.update = measured_tracker_update
        world._binding.apply = measured_binding_apply

        def measured_capture():
            t0 = time.perf_counter()
            frame = original_capture()
            with timing_lock:
                capture_ms.append((time.perf_counter() - t0) * 1000.0)
            return frame

        world._model.capture = measured_capture
        original_positions = world.positions
        zone = SCENES["conveyor"].pickup_zone

        def measured_positions():
            nonlocal current_stage
            nonlocal active_samples, active_fallback_samples
            nonlocal pipeline_samples, fallback_frames, fallback_occurrences
            nonlocal out_of_fov_frames, out_of_fov_occurrences, off_scene_occurrences
            current_stage = {}
            t0 = time.perf_counter()
            positions = original_positions()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            current_stage["evidence_record"] = float(
                world.last_stage_timing_ms.get("evidence_record", 0.0))
            for name in (
                    "deduplication", "fov_geometry", "world_model_update", "visualization"):
                current_stage[name] = float(world.last_stage_timing_ms.get(name, 0.0))
            accounted = sum(
                current_stage.get(name, 0.0) for name in stage_ms if name != "residual")
            current_stage["residual"] = max(0.0, elapsed_ms - accounted)
            ev = dict(world.last_pipeline_evidence)
            grasped = ev.get("grasped")
            station_ids: list[str] = []
            if grasped is None:
                for oid, pos in positions.items():
                    if not oid.startswith("part_"):
                        continue
                    if (zone["x_min"] <= float(pos[0]) <= zone["x_max"]
                            and zone["y_min"] <= float(pos[1]) <= zone["y_max"]):
                        station_ids.append(oid)
            fallback_ids = sorted(set(station_ids) & set(ev.get("fallback_misses", [])))
            with timing_lock:
                perception_ms.append(elapsed_ms)
                for name in stage_ms:
                    stage_ms[name].append(current_stage.get(name, 0.0))
                pipeline_samples += 1
                misses = ev.get("fallback_misses", [])
                fov_skipped = ev.get("out_of_fov_skipped", [])
                off_scene_skipped = ev.get("off_scene_skipped", [])
                fallback_frames += bool(misses)
                fallback_occurrences += len(misses)
                out_of_fov_frames += bool(fov_skipped)
                out_of_fov_occurrences += len(fov_skipped)
                off_scene_occurrences += len(off_scene_skipped)
                if station_ids:
                    active_samples += 1
                    if fallback_ids:
                        active_fallback_samples += 1
                    evidence_samples.append({
                        "ts": time.time(),
                        "station_ids": sorted(station_ids),
                        "fallback_ids": fallback_ids,
                        "perception_ok": not fallback_ids,
                        "latency_ms": elapsed_ms,
                        "pipeline": ev,
                        "raw_detections": ev.get("raw_detections", []),
                        "tracker_input_detections": ev.get(
                            "tracker_input_detections", []),
                        "dedup_removed": ev.get("dedup_removed", []),
                        "binding_evidence": ev.get("binding", {}),
                    })
            current_stage = None
            return positions

        world.positions = measured_positions
        world.logger = logger
        orch = Orchestrator(
            session,
            logger=logger,
            continuous=True,
            narration="concise",
        )
        assert world._active_backend == "model", world._active_backend
        assert world._model is not None

        padlock_rule = rule("padlock", "defect_bin_01", "挂锁 → 废料盒")
        clamp_rule = rule("clamp", "good_bin_01", "夹钳 → 成品盒")
        assert orch.start_standing(padlock_rule)
        started = time.time()
        deadline = started + args.duration
        next_report = started + 30.0

        while time.time() < deadline:
            placements = logger.snapshot()
            padlock_ok = sum(
                p["object_id"].startswith("part_padlock_")
                and p["target_id"] == "defect_bin_01"
                for p in placements
            )
            if padlock_ok >= 8 and switch_return_ts is None:
                command = "别再抓挂锁，改把夹钳放进成品盒"
                logger.log("dialogue", "runtime_atomic_replace", text=command)
                switch_ok = orch.replace_standing([clamp_rule])
                switch_return_ts = time.time()
                logger.log(
                    "dialogue", "runtime_atomic_replace_result",
                    text=command, success=switch_ok,
                )
                if not switch_ok:
                    break
            now = time.time()
            if now >= next_report:
                clamp_ok = sum(
                    p["object_id"].startswith("part_clamp_")
                    and p["target_id"] == "good_bin_01"
                    for p in placements
                )
                print(
                    f"elapsed={now-started:.1f}s padlock_ok={padlock_ok} "
                    f"clamp_ok={clamp_ok} state={orch.state.value}",
                    flush=True,
                )
                next_report += 30.0
            time.sleep(0.1)
        ended = time.time()
    finally:
        if orch is not None:
            orch.cancel()
            orch.close()
        if env is not None:
            env.close()
        logger.close()

    placements = logger.snapshot()
    padlock_rows = [
        p for p in placements
        if p["object_id"].startswith("part_padlock_")
        and p["target_id"] == "defect_bin_01"
    ]
    clamp_rows = [
        p for p in placements
        if p["object_id"].startswith("part_clamp_")
        and p["target_id"] == "good_bin_01"
    ]
    old_after_switch = [
        p for p in padlock_rows
        if switch_return_ts is not None and p["ts"] > switch_return_ts
    ]
    with timing_lock:
        latencies = list(perception_ms)
        capture_latencies = list(capture_ms)
        active_n = active_samples
        fallback_n = active_fallback_samples
        samples = list(evidence_samples)
    fallback_rate = fallback_n / active_n if active_n else float("nan")
    picks = logger.pick_snapshot()
    pick_failures = logger.pick_failure_snapshot()
    pick_decisions = picks
    gt_fallback_picks = sum(
        row.get("perception_source") == "gt_fallback" for row in pick_decisions)
    model_pick_errors = [
        float(row["position_error_cm"])
        for row in pick_decisions
        if row.get("perception_source") == "model"
        and row.get("position_error_cm") is not None
    ]
    pick_error_p95_cm = percentile(model_pick_errors, 0.95)
    summary = {
        "task": "CONV-01-TRAIN-J",
        "duration_requested_sec": args.duration,
        "duration_actual_sec": ended - started,
        "seed": args.seed,
        "scene": spec.key if spec is not None else None,
        "layout": getattr(env.unwrapped, "layout_name", "v2") if env is not None else "v2",
        "perception_backend": "model",
        "model_path": str(world._model.model_path) if session is not None else None,
        "class_names": list(world._model.class_names) if session is not None else None,
        "initial_rule": "挂锁 → 废料盒",
        "replacement_command": "别再抓挂锁，改把夹钳放进成品盒",
        "replacement_success": switch_ok,
        "replacement_return_ts": switch_return_ts,
        "padlock_to_defect_count": len(padlock_rows),
        "clamp_to_good_count": len(clamp_rows),
        "old_rule_successes_after_replace": len(old_after_switch),
        "placements": placements,
        "pick_decisions": pick_decisions,
        "pick_failure_count": len(pick_failures),
        "pick_failures": pick_failures,
        "model_directed_pick_count": sum(
            row.get("perception_source") == "model" for row in pick_decisions),
        "gt_fallback_pick_count": gt_fallback_picks,
        "pick_position_error_mean_cm": (
            statistics.fmean(model_pick_errors) if model_pick_errors else None),
        "pick_position_error_p95_cm": (
            pick_error_p95_cm if math.isfinite(pick_error_p95_cm) else None),
        "perception_samples": len(latencies),
        "perception_latency_mean_ms": statistics.fmean(latencies) if latencies else None,
        "perception_latency_p95_ms": percentile(latencies, 0.95) if latencies else None,
        "detector_capture_latency_mean_ms": (
            statistics.fmean(capture_latencies) if capture_latencies else None),
        "detector_capture_latency_p95_ms": (
            percentile(capture_latencies, 0.95) if capture_latencies else None),
        "perception_stage_latency_ms": {
            name: {
                "mean": statistics.fmean(values) if values else None,
                "p95": percentile(values, 0.95) if values else None,
                "samples": len(values),
            }
            for name, values in stage_ms.items()
        },
        "active_unobstructed_samples": active_n,
        "active_fallback_samples": fallback_n,
        "active_fallback_rate": fallback_rate,
        "active_pipeline_evidence": samples,
        "pipeline_samples": pipeline_samples,
        "fallback_frames": fallback_frames,
        "fallback_object_occurrences": fallback_occurrences,
        "out_of_fov_frames": out_of_fov_frames,
        "out_of_fov_object_occurrences": out_of_fov_occurrences,
        "off_scene_object_occurrences": off_scene_occurrences,
        "jsonl_log": str(jsonl_path),
    }
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in {"placements", "active_pipeline_evidence"}},
                     ensure_ascii=False, indent=2), flush=True)
    passed = (
        summary["duration_actual_sec"] >= args.duration
        and len(padlock_rows) >= 8
        and switch_ok
        and len(old_after_switch) == 0
        and len(clamp_rows) >= 2
        and gt_fallback_picks == 0
        and len(model_pick_errors) == len(pick_decisions)
        and bool(model_pick_errors)
        and pick_error_p95_cm < 3.0
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
