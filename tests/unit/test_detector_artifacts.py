"""检测器产物轻量检查（不加载模型；desk_v4 训完后生效）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from lingxi.perception.dataset import CLASS_NAMES

REPO = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO / "artifacts/models/desk_v4"


@pytest.mark.skipif(not (MODEL_DIR / "best.pt").is_file(),
                    reason="desk_v4 尚未训练")
def test_best_pt_exists():
    best = MODEL_DIR / "best.pt"
    assert best.stat().st_size > 1_000_000, "best.pt 体积异常小"


@pytest.mark.skipif(not (MODEL_DIR / "eval.md").is_file(),
                    reason="desk_v4 评估报告尚未生成")
def test_eval_md_covers_all_classes():
    text = (MODEL_DIR / "eval.md").read_text(encoding="utf-8")
    for cname in CLASS_NAMES:
        assert cname in text, f"eval.md 未包含类别 {cname}"
