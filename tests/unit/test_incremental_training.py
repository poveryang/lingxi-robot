"""TRAIN-LITE-01-A：增量训练基础设施纯单测（不跑真实 GPU 训练）。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from lingxi.perception.incremental_training import (
    FINAL_CLASS_ORDER,
    FIXED_FRONT_DOMAIN,
    FRONT_HOLDOUT_MIN,
    FRONT_TRAIN_MIN,
    TrainingJobController,
    TrainingStatusStore,
    assert_base_weights_allowed,
    compute_eta_s,
    compute_progress_percent,
    evaluate_quality_gates,
    pending_weights_activatable,
    prepare_incremental_dataset,
    remap_yolo_label_text,
    validate_incremental_inputs,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/train_incremental.py"


def _load_train_script():
    spec = importlib.util.spec_from_file_location("train_incremental", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _write_tiny_png(path: Path, seed: int) -> None:
    import imageio.v2 as iio

    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, img)


def _make_yolo_set(root: Path, *, n: int, class_id: int, seed0: int, prefix: str = "") -> None:
    img_dir = root / "images"
    lbl_dir = root / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        stem = f"{prefix}{i:05d}"
        _write_tiny_png(img_dir / f"{stem}.png", seed0 + i)
        # 最小多边形
        (lbl_dir / f"{stem}.txt").write_text(
            f"{class_id} 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6\n",
            encoding="utf-8",
        )


def _fixture_tree(tmp_path: Path) -> dict[str, Path]:
    old_train = tmp_path / "desk_v4_train"
    old_holdout = tmp_path / "desk_v4_holdout"
    enroll = tmp_path / "enroll_rubiks"
    weights_dir = tmp_path / "artifacts" / "models" / "desk_v4"
    weights_dir.mkdir(parents=True)
    weights = weights_dir / "best.pt"
    weights.write_bytes(b"fake-weights")

    _make_yolo_set(old_train, n=3, class_id=0, seed0=100)
    # 再写一类 2 的样本
    _write_tiny_png(old_train / "images" / "00003.png", 103)
    (old_train / "labels" / "00003.txt").write_text(
        "2 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n", encoding="utf-8"
    )
    _make_yolo_set(old_holdout, n=2, class_id=1, seed0=200)
    _make_yolo_set(enroll, n=4, class_id=5, seed0=300)
    _make_yolo_set(enroll / "holdout", n=2, class_id=5, seed0=400)
    _make_yolo_set(
        enroll, n=FRONT_TRAIN_MIN, class_id=5, seed0=500, prefix="front_"
    )
    _make_yolo_set(
        enroll / "holdout", n=FRONT_HOLDOUT_MIN, class_id=5,
        seed0=600, prefix="front_",
    )
    # 至少一张固定前置图含完整 6 类；所有图均保留 rubiks=5。
    for root in (enroll, enroll / "holdout"):
        label = root / "labels" / "front_00000.txt"
        with label.open("a", encoding="utf-8") as f:
            for cid in range(5):
                f.write(f"{cid} 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n")
    (enroll / "manifest.json").write_text(json.dumps({
        "front_camera_fixed": True,
        "front_labels_complete": True,
        "label_schema": "final_6_class_v2",
        "camera_domains": ["desk_hand_camera_moving", FIXED_FRONT_DOMAIN],
        "front_train_frames": FRONT_TRAIN_MIN,
        "front_holdout_frames": FRONT_HOLDOUT_MIN,
        "front_class_instances": {
            "gelatin_box": 1, "banana": 1, "apple": 1,
            "potted_meat_can": 1, "plate": 1, "rubiks": 1,
        },
    }), encoding="utf-8")
    return {
        "old_train": old_train,
        "old_holdout": old_holdout,
        "enroll": enroll,
        "weights": weights,
    }


def test_remap_rubiks_0_to_5_keeps_old():
    text = "0 0.1 0.1 0.2 0.2\n3 0.3 0.3 0.4 0.4\n"
    out = remap_yolo_label_text(text, {0: 5})
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert lines[0].startswith("5 ")
    assert lines[1].startswith("3 ")


def test_prepare_remaps_and_isolates_without_mutating_source(tmp_path):
    fx = _fixture_tree(tmp_path)
    src_label = (fx["enroll"] / "labels" / "00000.txt").read_text(encoding="utf-8")
    assert src_label.startswith("5 ")

    other_job = tmp_path / "work" / "other_job"
    other_job.mkdir(parents=True)
    (other_job / "keep.txt").write_text("do-not-delete\n", encoding="utf-8")

    work = tmp_path / "work"
    man1 = prepare_incremental_dataset(
        work_dir=work,
        old_train_dir=fx["old_train"],
        old_holdout_dir=fx["old_holdout"],
        enroll_dir=fx["enroll"],
        base_weights=fx["weights"],
        seed=7,
        job_id="job_a",
    )
    man2 = prepare_incremental_dataset(
        work_dir=work,
        old_train_dir=fx["old_train"],
        old_holdout_dir=fx["old_holdout"],
        enroll_dir=fx["enroll"],
        base_weights=fx["weights"],
        seed=7,
        job_id="job_a",
    )
    # 语义 manifest 可确定比较（无 created_unix）
    assert "created_unix" not in man1
    assert man1 == man2
    assert man1["label_remap"] == {}
    assert man1["class_order"] == FINAL_CLASS_ORDER
    assert man1["split_seed"] == 7
    assert (other_job / "keep.txt").read_text(encoding="utf-8") == "do-not-delete\n"
    runtime = json.loads(
        (Path(man1["paths"]["job_dir"]) / "manifest_runtime.json").read_text(encoding="utf-8")
    )
    assert "created_unix" in runtime

    # 源未改写
    assert (fx["enroll"] / "labels" / "00000.txt").read_text(encoding="utf-8") == src_label

    job = Path(man1["paths"]["job_dir"])
    rubiks_lbl = (job / "train" / "labels" / "rubiks_00000.txt").read_text(encoding="utf-8")
    assert rubiks_lbl.startswith("5 ")
    old_lbl = (job / "train" / "labels" / "old_00003.txt").read_text(encoding="utf-8")
    assert old_lbl.startswith("2 ")

    rubiks_ho = (job / "rubiks_holdout" / "labels" / "00000.txt").read_text(encoding="utf-8")
    assert rubiks_ho.startswith("5 ")

    for key in ("data_train_yaml", "data_old_holdout_yaml", "data_rubiks_holdout_yaml"):
        yml = yaml.safe_load(Path(man1["paths"][key]).read_text(encoding="utf-8"))
        names = yml["names"]
        assert [names[i] for i in range(6)] == FINAL_CLASS_ORDER

    # holdout 隔离：train 指纹与 holdout 不相交（由 prepare 内部保证；此处再读计数）
    assert man1["counts"]["train_total"] == man1["counts"]["old_train"] + man1["counts"]["new_train"]
    assert man1["counts"]["new_holdout"] == 2 + FRONT_HOLDOUT_MIN
    assert man1["counts"]["fit_train"] + man1["counts"]["fit_val"] == man1["counts"]["train_total"]


def test_validate_rejects_holdout_mixed_into_train(tmp_path):
    fx = _fixture_tree(tmp_path)
    # 把 holdout 图像内容拷进 train
    import shutil

    src = next((fx["enroll"] / "holdout" / "images").glob("*.png"))
    dst_img = fx["enroll"] / "images" / "dup_from_holdout.png"
    dst_lbl = fx["enroll"] / "labels" / "dup_from_holdout.txt"
    shutil.copy2(src, dst_img)
    dst_lbl.write_text("5 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="holdout 内容混入 train"):
        validate_incremental_inputs(
            old_train_dir=fx["old_train"],
            old_holdout_dir=fx["old_holdout"],
            enroll_dir=fx["enroll"],
            base_weights=fx["weights"],
        )


def test_validate_rejects_legacy_wrist_only_enrollment(tmp_path):
    fx = _fixture_tree(tmp_path)
    (fx["enroll"] / "manifest.json").write_text(json.dumps({
        "valid_frames": 60,
        "holdout_frames": 20,
        "camera_domain": "desk_hand_camera_fixed_lights",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="缺少固定前置相机部署域"):
        validate_incremental_inputs(
            old_train_dir=fx["old_train"],
            old_holdout_dir=fx["old_holdout"],
            enroll_dir=fx["enroll"],
            base_weights=fx["weights"],
        )


def test_progress_percent_eta_and_atomic_snapshot(tmp_path):
    assert compute_progress_percent("training", epoch=3, epochs=10) == 27.0
    assert compute_progress_percent("evaluating", epoch=10, epochs=10) == 95.0
    assert compute_progress_percent("passed", epoch=10, epochs=10) == 100.0
    # failed：保留训练进度，epoch0/有 epochs 时不得伪装成 95
    assert compute_progress_percent("failed", epoch=0, epochs=30) == 0.0
    assert compute_progress_percent("failed", epoch=3, epochs=10) == 27.0
    assert compute_progress_percent("failed", epoch=10, epochs=10) == 90.0
    assert compute_eta_s(100.0, 0, 10) is None
    assert compute_eta_s(100.0, 5, 10) == 100.0
    assert compute_eta_s(50.0, 10, 10) == 0.0

    store = TrainingStatusStore(tmp_path / "progress.json", tmp_path / "result.json")
    store.write_progress(state="training", epoch=0, epochs=30, elapsed_s=0.0, message="start")
    store.write_progress(state="failed", message="boom", error="ValueError: no labels")
    failed = store.read_progress()
    assert failed["state"] == "failed"
    assert failed["epoch"] == 0
    assert failed["epochs"] == 30
    assert failed["percent"] == 0.0

    store.write_progress(state="training", epoch=2, epochs=8, elapsed_s=20.0, message="e2")
    snap = store.read_progress()
    assert snap["percent"] == 22.5
    assert snap["eta_s"] == 60.0
    assert "read_warning" not in snap

    # 损坏 JSON 不得静默变 passed
    (tmp_path / "progress.json").write_text("{not-json", encoding="utf-8")
    broken = store.read_progress()
    assert "read_warning" in broken
    assert broken["state"] == "training"
    assert broken.get("passed") is not True

    store.write_result({"passed": False, "error": "boom", "class_order": FINAL_CLASS_ORDER})
    (tmp_path / "result.json").write_text('{"passed": true, ', encoding="utf-8")
    res = store.read_result()
    assert "read_warning" in res
    assert res.get("passed") is not True


def test_quality_gates_fail_individually_and_pass_together():
    baseline = 0.99
    both = evaluate_quality_gates(
        rubiks_detection_rate=0.95,
        old_map50=0.97,
        baseline_old_map50=baseline,
    )
    assert both.passed and both.rubiks_ok and both.old_ok and not both.failures

    rubiks_fail = evaluate_quality_gates(
        rubiks_detection_rate=0.80,
        old_map50=0.97,
        baseline_old_map50=baseline,
    )
    assert not rubiks_fail.passed and not rubiks_fail.rubiks_ok and rubiks_fail.old_ok
    assert any("rubiks" in f for f in rubiks_fail.failures)

    old_fail = evaluate_quality_gates(
        rubiks_detection_rate=0.95,
        old_map50=0.90,
        baseline_old_map50=baseline,
    )
    assert not old_fail.passed and old_fail.rubiks_ok and not old_fail.old_ok
    assert any("old mAP50" in f for f in old_fail.failures)

    # 失败路径无自动重试字段语义：纯函数本身无副作用/重试
    assert rubiks_fail.failures != old_fail.failures


def test_front_class_confidence_exposes_low_plate(tmp_path):
    mod = _load_train_script()
    holdout = tmp_path / "holdout"
    _write_tiny_png(holdout / "images" / "front_00000.png", 7)
    (holdout / "labels").mkdir(parents=True)
    (holdout / "labels" / "front_00000.txt").write_text(
        "".join(
            f"{cid} 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n" for cid in range(6)
        ), encoding="utf-8",
    )

    class Arr:
        def __init__(self, values):
            self.values = np.asarray(values)
        def cpu(self):
            return self
        def numpy(self):
            return self.values

    boxes = SimpleNamespace(
        cls=Arr(range(6)), conf=Arr([0.96, 0.97, 0.95, 0.94, 0.84, 0.98])
    )
    model = SimpleNamespace(predict=lambda *_a, **_k: [SimpleNamespace(boxes=boxes)])
    metrics = mod.evaluate_front_class_confidence(model, holdout)
    assert metrics["rubiks"]["display_pass_rate"] == 1.0
    assert metrics["plate"]["median_conf"] == pytest.approx(0.84)
    assert metrics["plate"]["display_pass_rate"] == 0.0


def test_pending_weights_only_when_passed_file_and_order(tmp_path):
    weights = tmp_path / "desk_v4" / "best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"x")

    ok = pending_weights_activatable(
        {
            "passed": True,
            "class_order": list(FINAL_CLASS_ORDER),
            "weights_path": str(weights),
        }
    )
    assert ok["activatable"] is True

    assert pending_weights_activatable({"passed": False, "class_order": FINAL_CLASS_ORDER})[
        "activatable"
    ] is False
    assert pending_weights_activatable(
        {"passed": True, "class_order": FINAL_CLASS_ORDER + ["extra"], "weights_path": str(weights)}
    )["activatable"] is False
    missing = tmp_path / "nope.pt"
    assert pending_weights_activatable(
        {"passed": True, "class_order": FINAL_CLASS_ORDER, "weights_path": str(missing)}
    )["activatable"] is False

    # 带 read_warning 的回退快照即使 passed=True 也禁止激活
    warned = pending_weights_activatable(
        {
            "passed": True,
            "class_order": list(FINAL_CLASS_ORDER),
            "weights_path": str(weights),
            "read_warning": "primary missing or corrupt: result.json; used last_good",
        }
    )
    assert warned["activatable"] is False
    assert "read_warning" in warned["reason"]


def test_fit_train_val_split_no_leakage(tmp_path):
    fx = _fixture_tree(tmp_path)
    man = prepare_incremental_dataset(
        work_dir=tmp_path / "work",
        old_train_dir=fx["old_train"],
        old_holdout_dir=fx["old_holdout"],
        enroll_dir=fx["enroll"],
        base_weights=fx["weights"],
        seed=42,
        job_id="split",
    )
    yml = yaml.safe_load(Path(man["paths"]["data_train_yaml"]).read_text(encoding="utf-8"))
    assert yml["train"] == "splits/fit_train.txt"
    assert yml["val"] == "splits/fit_val.txt"
    assert yml["train"] != yml["val"]

    train_lines = [
        ln.strip()
        for ln in Path(man["paths"]["fit_train_txt"]).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    val_lines = [
        ln.strip()
        for ln in Path(man["paths"]["fit_val_txt"]).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert train_lines and val_lines
    assert set(train_lines).isdisjoint(set(val_lines))
    for line in train_lines + val_lines:
        p = Path(line)
        assert p.is_absolute(), f"split 行必须是绝对路径: {line}"
        assert p.is_file(), f"split 图像不存在: {line}"
    assert set(man["splits"]["fit_train"]).isdisjoint(set(man["splits"]["fit_val"]))
    assert man["counts"]["fit_train"] == len(train_lines)
    assert man["counts"]["fit_val"] == len(val_lines)
    # 旧/新组分别切：两边都至少有一条进 fit_val（fixture 每组 >=2）
    assert any(n.startswith("old_") for n in man["splits"]["fit_val"])
    assert any(n.startswith("rubiks_") for n in man["splits"]["fit_val"])


def test_ultralytics_format_smoke_no_gpu(tmp_path):
    from lingxi.perception.incremental_training import smoke_check_yolo_seg_yaml

    fx = _fixture_tree(tmp_path)
    man = prepare_incremental_dataset(
        work_dir=tmp_path / "work",
        old_train_dir=fx["old_train"],
        old_holdout_dir=fx["old_holdout"],
        enroll_dir=fx["enroll"],
        base_weights=fx["weights"],
        seed=42,
        job_id="smoke",
    )
    out = smoke_check_yolo_seg_yaml(
        man["paths"]["data_train_yaml"],
        expected_train=man["counts"]["fit_train"],
        expected_val=man["counts"]["fit_val"],
        imgsz=32,
    )
    assert out["n_train"] == man["counts"]["fit_train"]
    assert out["n_val"] == man["counts"]["fit_val"]
    assert out["nc"] == 6


def test_validate_rejects_illegal_or_empty_label_ids(tmp_path):
    fx = _fixture_tree(tmp_path)
    bad_old = fx["old_train"] / "labels" / "00000.txt"
    bad_old.write_text("5 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="非法 class id"):
        validate_incremental_inputs(
            old_train_dir=fx["old_train"],
            old_holdout_dir=fx["old_holdout"],
            enroll_dir=fx["enroll"],
            base_weights=fx["weights"],
        )

    fx2 = _fixture_tree(tmp_path / "b")
    empty = fx2["enroll"] / "labels" / "00000.txt"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="空标签"):
        validate_incremental_inputs(
            old_train_dir=fx2["old_train"],
            old_holdout_dir=fx2["old_holdout"],
            enroll_dir=fx2["enroll"],
            base_weights=fx2["weights"],
        )

    fx3 = _fixture_tree(tmp_path / "c")
    (fx3["enroll"] / "labels" / "00001.txt").write_text(
        "6 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="enroll_train"):
        validate_incremental_inputs(
            old_train_dir=fx3["old_train"],
            old_holdout_dir=fx3["old_holdout"],
            enroll_dir=fx3["enroll"],
            base_weights=fx3["weights"],
        )


def test_prepare_manifest_copy_uses_atomic_write(tmp_path, monkeypatch):
    mod = _load_train_script()
    fx = _fixture_tree(tmp_path)
    calls: list[Path] = []
    real_atomic = mod.atomic_write_json

    def spy(path, data):
        calls.append(Path(path))
        return real_atomic(path, data)

    monkeypatch.setattr(mod, "atomic_write_json", spy)
    out = tmp_path / "out_atom"
    rc = mod.main(
        [
            "--weights",
            str(fx["weights"]),
            "--old-train",
            str(fx["old_train"]),
            "--old-holdout",
            str(fx["old_holdout"]),
            "--enroll",
            str(fx["enroll"]),
            "--work-dir",
            str(tmp_path / "work"),
            "--out",
            str(out),
            "--job-id",
            "atom",
            "--prepare-only",
        ]
    )
    assert rc == 0
    assert any(p.name == "prepare_manifest.json" for p in calls)
    payload = json.loads((out / "prepare_manifest.json").read_text(encoding="utf-8"))
    assert "created_unix" not in payload
    assert payload["counts"]["fit_train"] > 0


def test_cli_parses_and_rejects_yolo11s_init(tmp_path, monkeypatch):
    mod = _load_train_script()
    ns = mod.build_arg_parser().parse_args(
        ["--epochs", "12", "--batch", "8", "--workers", "2", "--device", "1"]
    )
    assert ns.epochs == 12 and ns.batch == 8 and ns.workers == 2 and ns.device == "1"

    with pytest.raises(ValueError, match="yolo11s-seg"):
        assert_base_weights_allowed(tmp_path / "yolo11s-seg.pt")

    fx = _fixture_tree(tmp_path)
    # fake YOLO：记录初始化权重，并触发 callback，不加载真实模型
    calls: dict = {"weights": None, "trained": False, "callbacks": []}

    class FakeTrainer:
        epoch = 0

    class FakeYOLO:
        def __init__(self, weights):
            calls["weights"] = weights

        def add_callback(self, name, fn):
            calls["callbacks"].append((name, fn))

        def train(self, **kwargs):
            calls["trained"] = True
            calls["train_kwargs"] = kwargs
            out = Path(kwargs["project"]) / kwargs["name"] / "weights"
            out.mkdir(parents=True, exist_ok=True)
            (out / "best.pt").write_bytes(b"new")
            for name, fn in calls["callbacks"]:
                if name == "on_fit_epoch_end":
                    FakeTrainer.epoch = 0
                    fn(FakeTrainer)
            return SimpleNamespace()

        def predict(self, *a, **k):
            raise AssertionError("不应在本测调用真实 predict")

        def val(self, *a, **k):
            raise AssertionError("不应在本测调用真实 val")

    out_dir = tmp_path / "out"
    store = TrainingStatusStore(out_dir / "progress.json", out_dir / "result.json")
    man = prepare_incremental_dataset(
        work_dir=tmp_path / "work",
        old_train_dir=fx["old_train"],
        old_holdout_dir=fx["old_holdout"],
        enroll_dir=fx["enroll"],
        base_weights=fx["weights"],
        job_id="j1",
    )
    best = mod.run_training(
        data_yaml=Path(man["paths"]["data_train_yaml"]),
        weights=fx["weights"],
        out_dir=out_dir,
        store=store,
        epochs=3,
        batch=2,
        workers=0,
        device="cpu",
        seed=1,
        imgsz=32,
        yolo_cls=FakeYOLO,
    )
    assert Path(calls["weights"]).name == "best.pt"
    assert "desk_v4" in str(calls["weights"]).replace("\\", "/")
    assert calls["trained"] is True
    assert best.is_file()
    prog = store.read_progress()
    assert prog["state"] == "training"
    assert prog["epoch"] == 1

    # CLI 拒绝 yolo11s
    rc = mod.main(
        [
            "--weights",
            str(tmp_path / "yolo11s-seg.pt"),
            "--out",
            str(tmp_path / "out_bad"),
            "--prepare-only",
        ]
    )
    assert rc == 1
    bad_result = json.loads((tmp_path / "out_bad" / "result.json").read_text(encoding="utf-8"))
    assert bad_result["passed"] is False
    assert bad_result.get("retried") is False
    assert "yolo11s" in (bad_result.get("error") or "").lower() or "desk_v4" in (
        bad_result.get("error") or ""
    )


def test_main_prepare_only_no_gpu(tmp_path):
    mod = _load_train_script()
    fx = _fixture_tree(tmp_path)
    out = tmp_path / "out_prep"
    rc = mod.main(
        [
            "--weights",
            str(fx["weights"]),
            "--old-train",
            str(fx["old_train"]),
            "--old-holdout",
            str(fx["old_holdout"]),
            "--enroll",
            str(fx["enroll"]),
            "--work-dir",
            str(tmp_path / "work"),
            "--out",
            str(out),
            "--job-id",
            "prep",
            "--prepare-only",
        ]
    )
    assert rc == 0
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["prepare_only"] is True
    assert result["passed"] is False
    assert result["retried"] is False


def test_controller_ignores_stale_passed_result_on_fresh_service(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    weights = out / "best.pt"
    weights.write_bytes(b"weights")
    (out / "result.json").write_text(json.dumps({
        "passed": True,
        "weights_path": str(weights),
        "class_order": FINAL_CLASS_ORDER,
    }), encoding="utf-8")
    controller = TrainingJobController(
        repo_root=tmp_path, out_dir=out, work_dir=tmp_path / "work",
        log_path=tmp_path / "train.log",
    )
    assert controller.snapshot()["launched_this_session"] is False
    assert controller.pending_activation()["activatable"] is False
    assert controller.pending_activation()["reason"] == "not launched this session"


def test_controller_launches_fixed_subprocess_and_rejects_duplicate(tmp_path, monkeypatch):
    calls = []

    class FakeProcess:
        def __init__(self):
            self.returncode = None

        def poll(self):
            return self.returncode

        def wait(self):
            return 0

    process = FakeProcess()

    def fake_popen(argv, **kwargs):
        calls.append((argv, kwargs))
        return process

    monkeypatch.setattr("lingxi.perception.incremental_training.subprocess.Popen", fake_popen)
    controller = TrainingJobController(
        repo_root=tmp_path, out_dir=tmp_path / "out", work_dir=tmp_path / "work",
        log_path=tmp_path / "train.log", epochs=30, device="1",
    )
    ok, _ = controller.start()
    assert ok is True
    ok2, message = controller.start()
    assert ok2 is False and "正在进行" in message
    argv, kwargs = calls[0]
    assert argv[0] == sys.executable
    assert "--epochs" in argv and argv[argv.index("--epochs") + 1] == "30"
    # 物理 GPU 1 通过子进程可见性隔离；进程内唯一可见卡编号必须是逻辑 0。
    assert "--device" in argv and argv[argv.index("--device") + 1] == "0"
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert kwargs["cwd"] == tmp_path.resolve()
    assert kwargs["start_new_session"] is True
