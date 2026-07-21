#!/usr/bin/env python
"""conveyor_hw_v2 训练流程 dry-run / 门禁检查（正式采数前禁止跑通）。

校验 collect_dataset → train_detector 参数可解析；强制独立 train/holdout 路径，
禁止覆盖已有 artifacts/dataset/conveyor_v2（padlock+foam 旧数据）。

  uv run python scripts/prepare_conveyor_v2_train.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from lingxi.perception.dataset import (
    CONVEYOR_CLASS_NAMES,
    CONVEYOR_V2_ACTOR_TO_CLASS,
    CONVEYOR_V2_CLASS_NAMES,
)
from lingxi.simulation.conveyor_layout import LAYOUT_V2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/logs/conv-01"

# 旧路径：已有 ~2530 帧 padlock+foam，绝不能覆盖/混用
LEGACY_CONVEYOR_V2 = ROOT / "artifacts/dataset/conveyor_v2"
TRAIN_OUT = "artifacts/dataset/conveyor_hw_v2_train"
HOLDOUT_OUT = "artifacts/dataset/conveyor_hw_v2_holdout"
MODEL_OUT = "artifacts/models/conveyor_hw_v2"


def _build_suggested_commands() -> dict[str, str]:
    collect_train = (
        "CUDA_VISIBLE_DEVICES=2 uv run python scripts/collect_dataset.py "
        "--free-camera --scene conveyor --layout v2 --frames 500 "
        f"--seed 42 --out {TRAIN_OUT}"
    )
    collect_holdout = (
        "CUDA_VISIBLE_DEVICES=2 uv run python scripts/collect_dataset.py "
        "--free-camera --scene conveyor --layout v2 --frames 120 "
        f"--seed 2026 --exact-deploy-pose --min-class-instances 0 "
        f"--out {HOLDOUT_OUT}"
    )
    train = (
        "CUDA_VISIBLE_DEVICES=2 uv run python scripts/train_detector.py "
        f"--dataset {TRAIN_OUT} --holdout {HOLDOUT_OUT} --out {MODEL_OUT}"
    )
    return {
        "collect_train": collect_train,
        "collect_holdout": collect_holdout,
        "train_detector": train,
    }


def _parse_argv_from_command(cmd: str) -> list[str]:
    """从完整 shell 命令抽出 python 脚本后的 argv（去掉 CUDA= 与 uv run python）。"""
    tokens = shlex.split(cmd)
    # 找 scripts/*.py 之后的参数
    for i, t in enumerate(tokens):
        if t.endswith(".py") and "scripts/" in t.replace("\\", "/"):
            return tokens[i + 1:]
    raise ValueError(f"cannot locate script argv in: {cmd}")


def _validate_collect_argv(argv: list[str]) -> dict:
    # 延迟导入：避免 dry-run 拉起重依赖失败时整脚本不可用
    sys.path.insert(0, str(ROOT / "scripts"))
    # 用 argparse 镜像关键参数（不执行 main）
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--free-camera", action="store_true", dest="free_camera")
    ap.add_argument("--exact-deploy-pose", action="store_true",
                    dest="exact_deploy_pose")
    ap.add_argument("--conveyor-edge-bias", action="store_true",
                    dest="conveyor_edge_bias")
    ap.add_argument("--scene", type=str, default="desk", choices=("desk", "conveyor"))
    ap.add_argument("--layout", type=str, default=None, choices=("v1", "v2"))
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--out", type=str, default="artifacts/dataset/desk_v3")
    ap.add_argument("--seed", type=int, default=42)
    args, unknown = ap.parse_known_args(argv)
    out_name = Path(args.out).name
    # 允许 *hw_v2*；硬拒绝恰好等于旧目录名 conveyor_v2
    rejects_legacy = out_name != "conveyor_v2"
    ok = (
        bool(args.free_camera)
        and args.scene == "conveyor"
        and args.layout == "v2"
        and rejects_legacy
    )
    return {
        "ok": ok,
        "free_camera": bool(args.free_camera),
        "exact_deploy_pose": bool(args.exact_deploy_pose),
        "conveyor_edge_bias": bool(args.conveyor_edge_bias),
        "scene": args.scene,
        "layout": args.layout,
        "frames": args.frames,
        "seed": args.seed,
        "out": args.out,
        "unknown": unknown,
        "rejects_legacy_out": rejects_legacy,
    }


def _validate_train_argv(argv: list[str]) -> dict:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--holdout", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    # 明确拒绝假参数 --data（train_detector 无此开关）
    args, unknown = ap.parse_known_args(argv)
    has_data = "--data" in argv
    ok = (
        not has_data
        and args.dataset == TRAIN_OUT
        and args.holdout == HOLDOUT_OUT
        and args.out == MODEL_OUT
        and "--dataset" in argv
        and "--holdout" in argv
    )
    return {
        "ok": ok,
        "dataset": args.dataset,
        "holdout": args.holdout,
        "out": args.out,
        "has_forbidden_data_flag": has_data,
        "unknown": unknown,
    }


def _legacy_conflict() -> dict:
    exists = LEGACY_CONVEYOR_V2.exists()
    n_images = 0
    if exists:
        img = LEGACY_CONVEYOR_V2 / "images"
        if img.is_dir():
            n_images = sum(1 for _ in img.rglob("*") if _.is_file())
        else:
            n_images = sum(1 for _ in LEGACY_CONVEYOR_V2.rglob("*") if _.is_file())
    return {
        "path": str(LEGACY_CONVEYOR_V2.relative_to(ROOT)),
        "exists": exists,
        "approx_file_count": n_images,
        "gate": (
            "CONFLICT: 不得 --out/--append 到 artifacts/dataset/conveyor_v2；"
            "旧 padlock+foam 数据保留；hw_v2 必须用独立 train/holdout 目录"
            if exists else "legacy path absent"
        ),
        "blocked_for_hw_v2": True if exists else False,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", default=True)
    ap.add_argument("--allow-formal", action="store_true",
                    help="仅当用户确认 VIS 新图并冻结相机后才允许；仍不自动执行")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    scripts = {
        "collect": ROOT / "scripts/collect_dataset.py",
        "train": ROOT / "scripts/train_detector.py",
    }
    suggested = _build_suggested_commands()
    legacy = _legacy_conflict()

    parser_checks = {}
    try:
        parser_checks["collect_train"] = _validate_collect_argv(
            _parse_argv_from_command(suggested["collect_train"]))
        parser_checks["collect_holdout"] = _validate_collect_argv(
            _parse_argv_from_command(suggested["collect_holdout"]))
        parser_checks["train_detector"] = _validate_train_argv(
            _parse_argv_from_command(suggested["train_detector"]))
        parser_ok = all(v.get("ok") for v in parser_checks.values())
    except Exception as e:  # noqa: BLE001
        parser_checks = {"error": repr(e)}
        parser_ok = False

    # 额外：真实脚本 --help 含关键 flag（不执行采集）
    help_checks = {}
    for key, path in scripts.items():
        try:
            text = path.read_text(encoding="utf-8")
            if key == "collect":
                help_checks[key] = {
                    "has_free_camera": "--free-camera" in text,
                    "has_layout": "--layout" in text,
                }
            else:
                help_checks[key] = {
                    "has_dataset": '"--dataset"' in text or "'--dataset'" in text
                    or "--dataset" in text,
                    "has_holdout": "--holdout" in text,
                    "forbids_data_as_primary": "ap.add_argument(\"--data\"" not in text
                    and "ap.add_argument('--data'" not in text,
                }
        except Exception as e:  # noqa: BLE001
            help_checks[key] = {"error": repr(e)}

    report = {
        "dry_run": True,
        "formal_allowed": bool(args.allow_formal),
        "layout_v2": {
            "belt_length": LAYOUT_V2.belt_length,
            "bin_inner_half": LAYOUT_V2.bin_inner_half,
            "n_parts": len(LAYOUT_V2.spawn_order()),
            "classes": LAYOUT_V2.closed_class_names(),
        },
        "class_names_v1_current_weights": CONVEYOR_CLASS_NAMES,
        "class_names_v2_pending": CONVEYOR_V2_CLASS_NAMES,
        "actor_map_v2_n": len(CONVEYOR_V2_ACTOR_TO_CLASS),
        "scripts_exist": {k: p.exists() for k, p in scripts.items()},
        "paths": {
            "legacy_blocked": str(LEGACY_CONVEYOR_V2.relative_to(ROOT)),
            "train": TRAIN_OUT,
            "holdout": HOLDOUT_OUT,
            "model": MODEL_OUT,
        },
        "legacy_dataset_conflict": legacy,
        "suggested": suggested,
        "parser_self_check": parser_checks,
        "parser_self_check_ok": parser_ok,
        "script_flag_presence": help_checks,
        "gate": (
            "BLOCKED: VIS 新图未确认前禁止正式 collect/train；"
            "冻结 front/render/布局后用独立 conveyor_hw_v2_{train,holdout} 各采一次再 train"
        ),
        "action": (
            "formal-ready-but-caller-must-run-three-commands-once"
            if args.allow_formal else "dry-run-only"
        ),
    }

    path = OUT / "conveyor_v2_train_gate.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("WROTE", path)
    if not all(report["scripts_exist"].values()):
        raise SystemExit(2)
    if not parser_ok:
        raise SystemExit(3)
    if legacy.get("exists") and any(
        TRAIN_OUT.endswith("conveyor_v2") or HOLDOUT_OUT.endswith("conveyor_v2")
        for _ in (0,)
    ):
        pass  # paths already distinct; conflict only informational
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
