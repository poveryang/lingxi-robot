"""OVD-00-R：事后 IoU 排名辅助函数（GT 不进候选排序）。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "spike_ovd", ROOT / "scripts" / "spike_ovd.py")
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(mod)


def _cand(conf: float, mask: np.ndarray) -> dict:
    return {
        "conf": conf,
        "mask": mask,
        "bbox": [0, 0, 1, 1],
        "remain_px": int(mask.sum() // 255),
        "rejected_closed": False,
    }


def test_best_cube_match_picks_highest_iou_keeps_conf_rank():
    gt = np.zeros((8, 8), dtype=np.uint8)
    gt[2:6, 2:6] = 255
    loose = np.zeros((8, 8), dtype=np.uint8)
    loose[1:7, 1:7] = 255  # high IoU with gt
    distractor = np.zeros((8, 8), dtype=np.uint8)
    distractor[0:3, 5:8] = 255  # low IoU, higher conf
    kept = [_cand(0.9, distractor), _cand(0.4, loose), _cand(0.3, distractor)]
    best = mod.best_cube_match(kept, gt)
    assert best is not None
    assert best["rank"] == 2
    assert best["conf"] == 0.4
    assert best["iou"] >= 0.30
    assert mod.topk_hit(best, 1) is False
    assert mod.topk_hit(best, 2) is True
    assert mod.topk_hit(best, 3) is True


def test_best_cube_match_none_when_empty_or_no_gt():
    assert mod.best_cube_match([], np.ones((4, 4), dtype=np.uint8) * 255) is None
    mask = np.ones((4, 4), dtype=np.uint8) * 255
    assert mod.best_cube_match([_cand(0.5, mask)], np.zeros((4, 4), dtype=np.uint8)) is None


def test_topk_hit_requires_iou_and_rank():
    assert mod.topk_hit({"rank": 3, "iou": 0.29, "conf": 0.5}, 3) is False
    assert mod.topk_hit({"rank": 4, "iou": 0.9, "conf": 0.5}, 3) is False
    assert mod.topk_hit({"rank": 3, "iou": 0.3, "conf": 0.5}, 3) is True
