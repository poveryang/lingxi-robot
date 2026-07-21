"""prepare_conveyor_v2_train dry-run：命令参数自检 + 旧路径冲突门。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/prepare_conveyor_v2_train.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("prepare_conveyor_v2_train", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_suggested_commands_parser_accepts_and_blocks_legacy():
    mod = _load_mod()
    cmds = mod._build_suggested_commands()
    assert set(cmds) == {"collect_train", "collect_holdout", "train_detector"}

    ct = mod._validate_collect_argv(mod._parse_argv_from_command(cmds["collect_train"]))
    ch = mod._validate_collect_argv(mod._parse_argv_from_command(cmds["collect_holdout"]))
    tr = mod._validate_train_argv(mod._parse_argv_from_command(cmds["train_detector"]))
    assert ct["ok"] and ct["free_camera"] and ct["layout"] == "v2"
    assert ch["ok"] and ch["seed"] != ct["seed"]
    assert tr["ok"] and not tr["has_forbidden_data_flag"]
    assert "conveyor_hw_v2_train" in ct["out"]
    assert "conveyor_hw_v2_holdout" in ch["out"]
    assert "--min-class-instances 0" in cmds["collect_holdout"]
    assert ch["exact_deploy_pose"] is True
    assert ct["exact_deploy_pose"] is False
    assert not ct["conveyor_edge_bias"] and not ch["conveyor_edge_bias"]
    assert ct["out"] != "artifacts/dataset/conveyor_v2"

    # 假命令：--data 必须失败
    bad = mod._validate_train_argv([
        "--data", "artifacts/dataset/conveyor_v2",
        "--out", "artifacts/models/x",
    ])
    assert bad["ok"] is False


def test_dry_run_main_writes_gate(tmp_path, monkeypatch):
    import sys

    mod = _load_mod()
    monkeypatch.setattr(mod, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["prepare_conveyor_v2_train.py", "--dry-run"])
    rc = mod.main()
    assert rc == 0
    report = json.loads((tmp_path / "conveyor_v2_train_gate.json").read_text())
    assert report["parser_self_check_ok"] is True
    assert "collect_holdout" in report["suggested"]
    assert report["legacy_dataset_conflict"]["blocked_for_hw_v2"] in (True, False)
    assert "free-camera" in report["suggested"]["collect_train"]
    assert "--dataset" in report["suggested"]["train_detector"]
    assert "--data " not in report["suggested"]["train_detector"]


def test_exact_deploy_pose_matches_r4_front():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import collect_dataset as collect

    eye, target, dist, _elev, _azim = collect.exact_conveyor_view()
    assert eye.tolist() == [0.62, -0.18, 0.52]
    assert target.tolist() == [0.02, 0.05, 0.04]
    assert abs(dist - 0.8020598481) < 1e-9


def test_edge_labels_and_border_gate_are_opt_in():
    import sys

    import numpy as np

    sys.path.insert(0, str(ROOT / "scripts"))
    import collect_dataset as collect

    assert collect._line_at_horizontal_edge("0 0.01 0.2 0.10 0.3")
    assert collect._line_at_horizontal_edge("1 0.91 0.2 0.99 0.3")
    assert not collect._line_at_horizontal_edge("1 0.20 0.2 0.80 0.3")
    seg = np.zeros((100, 100), dtype=np.int32)
    seg[20:80, :10] = 7
    assert collect.validate_conveyor_frame(
        seg, {7: 0}, min_mask_px=100)[0] is False
    assert collect.validate_conveyor_frame(
        seg, {7: 0}, min_mask_px=100, allow_border=True)[0] is True
