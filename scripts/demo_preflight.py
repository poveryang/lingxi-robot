#!/usr/bin/env python
"""DEMO-01-A 成片前轻量预检：只检查，不启长期仿真/UI 动作。

用法：
  uv run python scripts/demo_preflight.py
  uv run python scripts/demo_preflight.py --out artifacts/logs/demo-01-a/preflight.json

退出码：overall == passed → 0；failed 或 blocked → 非零。
不访问、不打印任何 API 密钥。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "artifacts" / "logs" / "demo-01-a" / "preflight.json"

CheckFn = Callable[[], dict[str, Any]]


def _item(name: str, status: str, evidence: Any) -> dict[str, Any]:
    if status not in ("passed", "failed", "blocked"):
        raise ValueError(f"invalid status {status!r} for {name}")
    return {"name": name, "status": status, "evidence": evidence}


def check_git_commit() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip()
    except Exception as exc:  # noqa: BLE001
        return _item("git_commit", "failed", {"error": repr(exc)})
    return _item("git_commit", "passed", {"commit": commit})


def check_required_paths() -> dict[str, Any]:
    required = {
        "desk_v4_weights": REPO / "artifacts/models/desk_v4/best.pt",
        "desk_v4_eval": REPO / "artifacts/models/desk_v4/eval.json",
        "conveyor_weights": REPO / "artifacts/models/conveyor_hw_v2/best.pt",
        "incremental_weights": REPO / "artifacts/models/desk_v4_rubiks/best.pt",
        "incremental_result": REPO / "artifacts/models/desk_v4_rubiks/result.json",
        "incremental_prepare_manifest": (
            REPO / "artifacts/models/desk_v4_rubiks/prepare_manifest.json"
        ),
        "incremental_job_manifest": (
            REPO / "artifacts/incremental/desk_v4_rubiks/manifest.json"
        ),
        "enroll_manifest": REPO / "artifacts/dataset/enroll_rubiks/manifest.json",
        "yoloe_weights": REPO / "artifacts/runtime-assets/yoloe-11s-seg.pt",
        "videos_dir": REPO / "artifacts/videos",
        "submission_dir": REPO / "artifacts/videos/submission",
        "runbook": REPO / "docs/demo-runbook.md",
    }
    missing = [k for k, p in required.items() if not p.exists()]
    evidence = {
        "paths": {k: str(p) for k, p in required.items()},
        "missing": missing,
    }
    if missing:
        return _item("required_paths", "failed", evidence)
    return _item("required_paths", "passed", evidence)


def check_pt_not_in_git() -> dict[str, Any]:
    """确认模型权重被 ignore，且未被 git 跟踪。"""
    tracked: list[str] = []
    try:
        out = subprocess.check_output(
            ["git", "ls-files", "*.pt", "**/*.pt"], cwd=REPO, text=True
        ).strip()
        tracked = [line for line in out.splitlines() if line.strip()]
    except Exception as exc:  # noqa: BLE001
        return _item("pt_not_in_git", "failed", {"error": repr(exc)})

    ignore_ok: dict[str, bool] = {}
    samples = [
        "artifacts/models/desk_v4/best.pt",
        "artifacts/models/desk_v4_rubiks/best.pt",
        "artifacts/models/conveyor_hw_v2/best.pt",
        "artifacts/runtime-assets/yoloe-11s-seg.pt",
    ]
    for rel in samples:
        path = REPO / rel
        if not path.exists():
            ignore_ok[rel] = True
            continue
        try:
            proc = subprocess.run(
                ["git", "check-ignore", "-q", str(path)],
                cwd=REPO,
                check=False,
            )
            ignore_ok[rel] = proc.returncode == 0
        except Exception:  # noqa: BLE001
            ignore_ok[rel] = False

    evidence = {"tracked_pt": tracked, "check_ignore": ignore_ok}
    if tracked or not all(ignore_ok.values()):
        return _item("pt_not_in_git", "failed", evidence)
    return _item("pt_not_in_git", "passed", evidence)


def check_default_model_desk_v4() -> dict[str, Any]:
    """服务构建桌面场景时默认权重必须是 desk_v4；增量只允许会话内激活。"""
    from lingxi.scene import registry as reg

    src = Path(reg.__file__).read_text(encoding="utf-8")
    desk_default = "artifacts/models/desk_v4/best.pt"
    rubiks = "artifacts/models/desk_v4_rubiks/best.pt"
    has_desk = desk_default in src
    has_rubiks_default = rubiks in src
    # build_scene 桌面分支不得写死 rubiks 权重
    evidence = {
        "registry_file": str(Path(reg.__file__)),
        "desk_default_path_present": has_desk,
        "rubiks_path_in_registry": has_rubiks_default,
        "note": "incremental activation is UI reset-only (session), not build_scene default",
    }
    if not has_desk:
        return _item("default_model_desk_v4", "failed", evidence)
    if has_rubiks_default:
        return _item("default_model_desk_v4", "failed", evidence)
    return _item("default_model_desk_v4", "passed", evidence)


def check_incremental_activation_policy() -> dict[str, Any]:
    """增量模型仅会话内重置激活：核对 UI 激活入口与 result 可激活标记。"""
    result_path = REPO / "artifacts/models/desk_v4_rubiks/result.json"
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return _item(
            "incremental_session_activation",
            "failed",
            {"error": repr(exc), "path": str(result_path)},
        )

    pending = result.get("pending") or {}
    activatable = bool(pending.get("activatable")) and bool(result.get("passed"))
    ui_app = REPO / "src/lingxi/ui/app.py"
    ui_src = ui_app.read_text(encoding="utf-8")
    has_owner_apply = "_apply_training_model_owner" in ui_src
    has_replace = "replace_model" in ui_src
    evidence = {
        "result_passed": result.get("passed"),
        "pending": pending,
        "ui_has_owner_apply": has_owner_apply,
        "ui_has_replace_model": has_replace,
        "policy": "startup uses desk_v4; activate only after reset in same server session",
    }
    if not (activatable and has_owner_apply and has_replace):
        return _item("incremental_session_activation", "failed", evidence)
    return _item("incremental_session_activation", "passed", evidence)


def check_recording_25fps() -> dict[str, Any]:
    from lingxi.video import DELIVERY_FPS, RENDER_SIZE, UI_TIMER_INTERVAL_S

    evidence = {
        "DELIVERY_FPS": DELIVERY_FPS,
        "UI_TIMER_INTERVAL_S": UI_TIMER_INTERVAL_S,
        "RENDER_SIZE": list(RENDER_SIZE),
    }
    if DELIVERY_FPS != 25 or abs(UI_TIMER_INTERVAL_S - 0.04) > 1e-9:
        return _item("recording_25fps", "failed", evidence)
    return _item("recording_25fps", "passed", evidence)


def check_runbook_7min_gate() -> dict[str, Any]:
    path = REPO / "docs/demo-runbook.md"
    text = path.read_text(encoding="utf-8")
    patterns = [
        r"≤7\s*分钟",
        r"硬上限\s*\*?\*?≤?7",
        r">7:00",
        r"7:00\s*一律判失败",
        r"成片时长门禁",
    ]
    hits = {p: bool(re.search(p, text)) for p in patterns}
    evidence = {"path": str(path), "pattern_hits": hits, "chars": len(text)}
    if not any(hits.values()):
        return _item("runbook_7min_gate", "failed", evidence)
    # 至少要有硬门禁表述
    if not (hits[patterns[0]] or hits[patterns[1]] or hits[patterns[3]]):
        return _item("runbook_7min_gate", "failed", evidence)
    return _item("runbook_7min_gate", "passed", evidence)


def check_detector_static_config() -> dict[str, Any]:
    """两场景检测模型：静态路径 + 类名配置可解析；不加载权重到 GPU。"""
    from lingxi.perception.dataset import CLASS_NAMES, CONVEYOR_V2_CLASS_NAMES
    from lingxi.perception.incremental_training import FINAL_CLASS_ORDER
    from lingxi.scene.registry import SCENES

    desk = REPO / "artifacts/models/desk_v4/best.pt"
    conv = REPO / "artifacts/models/conveyor_hw_v2/best.pt"
    evidence = {
        "desk_scene_perception": SCENES["desk"].perception,
        "conveyor_scene_perception": SCENES["conveyor"].perception,
        "desk_class_names": list(CLASS_NAMES),
        "conveyor_class_names": list(CONVEYOR_V2_CLASS_NAMES),
        "final_class_order_for_incremental": list(FINAL_CLASS_ORDER),
        "desk_weights_bytes": desk.stat().st_size if desk.is_file() else 0,
        "conveyor_weights_bytes": conv.stat().st_size if conv.is_file() else 0,
    }
    ok = (
        SCENES["desk"].perception == "rgbd_model"
        and SCENES["conveyor"].perception == "rgbd_model"
        and len(CLASS_NAMES) == 5
        and len(CONVEYOR_V2_CLASS_NAMES) >= 2
        and desk.is_file()
        and conv.is_file()
        and desk.stat().st_size > 1_000_000
        and conv.stat().st_size > 1_000_000
    )
    if not ok:
        return _item("detector_static_config", "failed", evidence)
    return _item("detector_static_config", "passed", evidence)


def check_yoloe_warmup_entry() -> dict[str, Any]:
    """YOLOE 预热入口存在且权重文件在；不执行 warmup（避免长动作/占 GPU）。"""
    from lingxi.perception.ovd import YOLOE_WEIGHTS, OpenWorldDetector

    evidence = {
        "weights": str(YOLOE_WEIGHTS),
        "weights_exists": YOLOE_WEIGHTS.is_file(),
        "warmup_callable": callable(getattr(OpenWorldDetector, "warmup", None)),
        "ensure_loaded_callable": callable(
            getattr(OpenWorldDetector, "ensure_loaded", None)
        ),
    }
    if not evidence["weights_exists"] or not evidence["warmup_callable"]:
        return _item("yoloe_warmup_entry", "failed", evidence)
    return _item("yoloe_warmup_entry", "passed", evidence)


def check_asr_available() -> dict[str, Any]:
    """ASR：公开类可构造 + faster_whisper 可导入；不转写、不读密钥。"""
    try:
        import faster_whisper  # noqa: F401
        from lingxi.voice.asr import WhisperASR

        asr = WhisperASR(model_size="small")
        evidence = {
            "import_faster_whisper": True,
            "class": type(asr).__name__,
            "model_size": asr.model_size,
            "loaded": asr._model is not None,
        }
        return _item("asr_available", "passed", evidence)
    except Exception as exc:  # noqa: BLE001
        return _item("asr_available", "failed", {"error": repr(exc)})


def check_tts_available() -> dict[str, Any]:
    """TTS：edge_tts 可导入 + EdgeTTS 可构造；不合成、不读密钥。"""
    try:
        import edge_tts  # noqa: F401
        from lingxi.voice.tts import VOICE, EdgeTTS

        tts = EdgeTTS()
        evidence = {
            "import_edge_tts": True,
            "class": type(tts).__name__,
            "voice": VOICE,
        }
        return _item("tts_available", "passed", evidence)
    except Exception as exc:  # noqa: BLE001
        return _item("tts_available", "failed", {"error": repr(exc)})


CHECKS: list[tuple[str, CheckFn]] = [
    ("git_commit", check_git_commit),
    ("required_paths", check_required_paths),
    ("pt_not_in_git", check_pt_not_in_git),
    ("default_model_desk_v4", check_default_model_desk_v4),
    ("incremental_session_activation", check_incremental_activation_policy),
    ("recording_25fps", check_recording_25fps),
    ("runbook_7min_gate", check_runbook_7min_gate),
    ("detector_static_config", check_detector_static_config),
    ("yoloe_warmup_entry", check_yoloe_warmup_entry),
    ("asr_available", check_asr_available),
    ("tts_available", check_tts_available),
]


def aggregate(items: list[dict[str, Any]]) -> str:
    statuses = {i["status"] for i in items}
    if "failed" in statuses:
        return "failed"
    if "blocked" in statuses:
        return "blocked"
    return "passed"


def run_preflight() -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for _name, fn in CHECKS:
        try:
            items.append(fn())
        except Exception as exc:  # noqa: BLE001
            items.append(_item(_name, "failed", {"error": repr(exc)}))
    return {
        "status": aggregate(items),
        "checks": items,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DEMO-01-A preflight")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    report = run_preflight()
    out: Path = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "out": str(out)}, ensure_ascii=False))
    for item in report["checks"]:
        print(f"  [{item['status']}] {item['name']}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
