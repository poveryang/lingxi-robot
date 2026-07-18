"""P3 检测器产物轻量检查（不加载模型）。"""

from __future__ import annotations

from pathlib import Path

from lingxi.perception.dataset import CLASS_NAMES

REPO = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO / "artifacts/models/desk_v1"


def test_best_pt_exists():
    best = MODEL_DIR / "best.pt"
    assert best.is_file(), f"缺少训练权重: {best}"
    assert best.stat().st_size > 1_000_000, "best.pt 体积异常小"


def test_eval_md_covers_all_classes():
    eval_md = MODEL_DIR / "eval.md"
    assert eval_md.is_file(), f"缺少评估报告: {eval_md}"
    text = eval_md.read_text(encoding="utf-8")
    for cname in CLASS_NAMES:
        assert cname in text, f"eval.md 未包含类别 {cname}"
