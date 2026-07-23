"""增量训练基础设施：数据准备、进度/结果协议、质量门、状态读取。

TRAIN-LITE-01-A：纯函数 + 原子落盘；不触碰 UI / ManiSkill env / 正式 GPU 训练入口之外的运行时。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

# 最终闭集顺序（旧 5 + rubiks）；禁止改动。
FINAL_CLASS_ORDER: list[str] = [
    "gelatin_box",
    "banana",
    "apple",
    "potted_meat_can",
    "plate",
    "rubiks",
]
OLD_CLASS_ORDER: list[str] = FINAL_CLASS_ORDER[:5]
RUBIKS_SRC_CLASS_ID = 5
RUBIKS_DST_CLASS_ID = 5
OLD_ALLOWED_CLASS_IDS = frozenset(range(5))  # 0..4
ENROLL_ALLOWED_CLASS_IDS = frozenset(range(6))

TRAIN_STATES = frozenset(
    {"idle", "preparing", "training", "evaluating", "passed", "failed"}
)

RUBIKS_DETECT_GATE = 0.90
OLD_MAP50_DROP_MAX = 0.05
FIT_TRAIN_RATIO = 0.9
FRONT_TRAIN_MIN = 15
FRONT_HOLDOUT_MIN = 10
FIXED_FRONT_DOMAIN = "desk_front_camera_fixed_calibration"

DEFAULT_BASE_WEIGHTS = Path("artifacts/models/desk_v4/best.pt")
DEFAULT_BASELINE_EVAL = Path("artifacts/models/desk_v4/eval.json")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


# ---------------------------------------------------------------------------
# 原子 JSON / 进度协议
# ---------------------------------------------------------------------------


def default_progress(
    *,
    state: str = "idle",
    stage: str = "idle",
    epoch: int = 0,
    epochs: int = 0,
    message: str = "",
    error: str | None = None,
    elapsed_s: float = 0.0,
    eta_s: float | None = None,
) -> dict[str, Any]:
    if state not in TRAIN_STATES:
        raise ValueError(f"非法 state: {state}")
    percent = compute_progress_percent(state, epoch=epoch, epochs=epochs)
    return {
        "state": state,
        "stage": stage or state,
        "epoch": int(epoch),
        "epochs": int(epochs),
        "percent": float(percent),
        "elapsed_s": float(elapsed_s),
        "eta_s": None if eta_s is None else float(eta_s),
        "message": message,
        "error": error,
    }


def compute_progress_percent(state: str, *, epoch: int = 0, epochs: int = 0) -> float:
    """诚实进度：训练按 epoch/epochs 映射到 [0,90]；评估 95；通过 100。

    failed 保留实际已完成训练进度（至多 90*epoch/epochs），不得伪装成评估 95%。
    """
    if state == "idle":
        return 0.0
    if state == "preparing":
        return 1.0
    if state == "training":
        if epochs <= 0:
            return 0.0
        e = max(0, min(int(epoch), int(epochs)))
        return round(90.0 * e / float(epochs), 4)
    if state == "evaluating":
        return 95.0
    if state == "passed":
        return 100.0
    if state == "failed":
        if epochs <= 0 or epoch <= 0:
            return 0.0
        e = max(0, min(int(epoch), int(epochs)))
        return round(90.0 * e / float(epochs), 4)
    raise ValueError(f"非法 state: {state}")


def compute_eta_s(elapsed_s: float, epoch: int, epochs: int) -> float | None:
    """基于已完成 epoch 的线性 ETA；epoch==0 时未知。"""
    if elapsed_s < 0 or epochs <= 0:
        return None
    if epoch <= 0:
        return None
    if epoch >= epochs:
        return 0.0
    per = float(elapsed_s) / float(epoch)
    return max(0.0, per * (epochs - epoch))


def atomic_write_json(path: Path | str, data: Mapping[str, Any]) -> None:
    """原子写 JSON：临时文件 + fsync + os.replace。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(data), ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    last_good = path.with_name(f"{path.name}.last_good")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        # 成功后再刷新 last_good，读侧损坏时可回退。
        try:
            with open(last_good, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            pass
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _try_load_json(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            return None
        data = json.loads(text)
        if not isinstance(data, dict):
            return None
        return data
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError):
        return None


def read_json_resilient(
    path: Path | str,
    *,
    fallback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """读 JSON；文件暂缺/损坏/替换中时回退 last_good 或 fallback，并带 read_warning。"""
    path = Path(path)
    last_good_path = path.with_name(f"{path.name}.last_good")
    data = _try_load_json(path)
    if data is not None:
        out = dict(data)
        out.pop("read_warning", None)
        return out

    for candidate, warning in (
        (last_good_path, f"primary missing or corrupt: {path.name}; used last_good"),
        (None, f"primary missing or corrupt: {path.name}; used in-memory/fallback"),
    ):
        if candidate is not None:
            lg = _try_load_json(candidate)
            if lg is not None:
                out = dict(lg)
                out["read_warning"] = warning
                return out
        elif fallback is not None:
            out = dict(fallback)
            out["read_warning"] = warning
            return out

    out = dict(fallback or default_progress())
    out["read_warning"] = f"primary missing or corrupt: {path.name}; used default"
    return out


@dataclass
class TrainingStatusStore:
    """写侧原子落盘；读侧损坏时回退上一有效快照并显式 read_warning。

    不持有 ManiSkill env，不调用 render / RGBD / env.step。
    """

    progress_path: Path
    result_path: Path | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _last_progress: dict[str, Any] = field(default_factory=default_progress, repr=False)
    _last_result: dict[str, Any] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.progress_path = Path(self.progress_path)
        if self.result_path is None:
            self.result_path = self.progress_path.parent / "result.json"
        else:
            self.result_path = Path(self.result_path)

    def write_progress(self, **fields: Any) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._last_progress)
            snap.update(fields)
            state = snap.get("state", "idle")
            if state not in TRAIN_STATES:
                raise ValueError(f"非法 state: {state}")
            snap["percent"] = compute_progress_percent(
                state,
                epoch=int(snap.get("epoch", 0) or 0),
                epochs=int(snap.get("epochs", 0) or 0),
            )
            if "eta_s" not in fields and state == "training":
                snap["eta_s"] = compute_eta_s(
                    float(snap.get("elapsed_s", 0.0) or 0.0),
                    int(snap.get("epoch", 0) or 0),
                    int(snap.get("epochs", 0) or 0),
                )
            snap.pop("read_warning", None)
            atomic_write_json(self.progress_path, snap)
            self._last_progress = dict(snap)
            return dict(snap)

    def read_progress(self) -> dict[str, Any]:
        with self._lock:
            out = read_json_resilient(self.progress_path, fallback=self._last_progress)
            if "read_warning" not in out:
                self._last_progress = {k: v for k, v in out.items() if k != "read_warning"}
            return out

    def write_result(self, result: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            snap = dict(result)
            snap.pop("read_warning", None)
            # 禁止把损坏/失败伪造成 passed
            if snap.get("passed") is True and snap.get("error"):
                raise ValueError("passed=True 时不得同时带 error")
            atomic_write_json(self.result_path, snap)
            self._last_result = dict(snap)
            return dict(snap)

    def read_result(self) -> dict[str, Any]:
        with self._lock:
            fallback = self._last_result if self._last_result is not None else {
                "passed": False,
                "error": "result.json missing",
            }
            out = read_json_resilient(self.result_path, fallback=fallback)
            if "read_warning" not in out and self.result_path.is_file():
                self._last_result = {k: v for k, v in out.items() if k != "read_warning"}
            return out


def pending_weights_activatable(
    result: Mapping[str, Any] | None,
    *,
    weights_path: Path | str | None = None,
    expected_class_order: Sequence[str] = FINAL_CLASS_ORDER,
) -> dict[str, Any]:
    """是否有可供重置激活的 pending 权重（纯函数）。

    仅当 result.passed is True、权重文件存在、类别顺序完全匹配、且无 read_warning
    时返回可激活。损坏/回退快照即使曾 passed 也禁止静默切模。
    """
    expected = list(expected_class_order)
    if not result:
        return {
            "activatable": False,
            "reason": "result missing",
            "weights_path": None,
        }
    warning = result.get("read_warning")
    if warning:
        return {
            "activatable": False,
            "reason": f"read_warning present: {warning}",
            "weights_path": None,
        }
    if result.get("passed") is not True:
        return {
            "activatable": False,
            "reason": f"not passed (passed={result.get('passed')!r})",
            "weights_path": None,
        }
    order = result.get("class_order") or result.get("classes")
    if list(order or []) != expected:
        return {
            "activatable": False,
            "reason": "class_order mismatch",
            "weights_path": None,
            "got": list(order or []),
            "expected": expected,
        }
    wp = weights_path if weights_path is not None else result.get("weights_path")
    if not wp:
        return {
            "activatable": False,
            "reason": "weights_path missing",
            "weights_path": None,
        }
    path = Path(wp)
    if not path.is_file():
        return {
            "activatable": False,
            "reason": f"weights file missing: {path}",
            "weights_path": str(path),
        }
    return {
        "activatable": True,
        "reason": "ok",
        "weights_path": str(path.resolve()),
    }


class TrainingJobController:
    """UI 侧训练子进程控制器；不持有仿真环境，也不自动激活模型。

    只有本服务进程亲自启动且成功结束的 job 才能成为 pending。磁盘上遗留的
    ``result.json`` 不会在服务重启后自动恢复，保证启动默认仍是 desk_v4。
    """

    def __init__(
        self,
        *,
        repo_root: Path | str,
        out_dir: Path | str,
        work_dir: Path | str,
        log_path: Path | str,
        epochs: int = 30,
        device: str = "1",
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.out_dir = Path(out_dir).resolve()
        self.work_dir = Path(work_dir).resolve()
        self.log_path = Path(log_path).resolve()
        self.epochs = int(epochs)
        # 这里保存物理 GPU 选择器。子进程会用 CUDA_VISIBLE_DEVICES 隔离后，
        # Ultralytics 必须请求其进程内的逻辑 device=0，而不是再次请求物理编号。
        self.device = str(device)
        self.store = TrainingStatusStore(
            self.out_dir / "progress.json", self.out_dir / "result.json")
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._returncode: int | None = None
        self._launched_this_session = False
        self._activated_weights: str | None = None
        self._activation_error: str | None = None

    def start(self) -> tuple[bool, str]:
        """启动一次固定参数训练；正在运行时拒绝重复点击。"""
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return False, "训练正在进行，请勿重复启动。"
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.store.write_progress(
                state="preparing", stage="preparing", epoch=0,
                epochs=self.epochs, elapsed_s=0.0, eta_s=None,
                message="正在准备增量训练数据", error=None,
            )
            self.store.write_result({
                "passed": False,
                "error": "training in progress",
                "class_order": list(FINAL_CLASS_ORDER),
                "weights_path": None,
                "retried": False,
            })
            use_cpu = self.device.strip().lower() == "cpu"
            cli_device = "cpu" if use_cpu else "0"
            child_env = os.environ.copy()
            if use_cpu:
                child_env.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                child_env["CUDA_VISIBLE_DEVICES"] = self.device
            argv = [
                sys.executable,
                str(self.repo_root / "scripts" / "train_incremental.py"),
                "--epochs", str(self.epochs),
                "--batch", "16",
                "--workers", "4",
                "--device", cli_device,
                "--work-dir", str(self.work_dir),
                "--out", str(self.out_dir),
                "--job-id", "desk_v4_rubiks",
            ]
            log_file = None
            try:
                log_file = open(self.log_path, "w", encoding="utf-8")
                proc = subprocess.Popen(
                    argv,
                    cwd=self.repo_root,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env=child_env,
                )
            except Exception as exc:
                try:
                    if log_file is not None:
                        log_file.close()
                except Exception:
                    pass
                self.store.write_progress(
                    state="failed", stage="failed", epoch=0,
                    epochs=self.epochs, elapsed_s=0.0, eta_s=0.0,
                    message="训练进程启动失败", error=repr(exc),
                )
                self.store.write_result({
                    "passed": False, "error": repr(exc),
                    "class_order": list(FINAL_CLASS_ORDER),
                    "weights_path": None, "retried": False,
                })
                return False, f"训练进程启动失败：{exc}"
            self._process = proc
            self._returncode = None
            self._launched_this_session = True
            self._activated_weights = None
            self._activation_error = None

            def _wait() -> None:
                rc = proc.wait()
                log_file.close()
                with self._lock:
                    if self._process is proc:
                        self._returncode = int(rc)

            threading.Thread(
                target=_wait, name="lingxi-incremental-train-wait", daemon=True,
            ).start()
            return True, "增量训练已开始，系统仍使用原模型；训练通过后请重置场景启用。"

    def snapshot(self) -> dict[str, Any]:
        """线程安全只读训练状态；不等待子进程。"""
        with self._lock:
            proc = self._process
            running = proc is not None and proc.poll() is None
            returncode = None if running else self._returncode
            launched = self._launched_this_session
            activated = self._activated_weights
            activation_error = self._activation_error
        progress = self.store.read_progress()
        result = self.store.read_result()
        return {
            "running": running,
            "returncode": returncode,
            "launched_this_session": launched,
            "progress": progress,
            "result": result,
            "activated_weights": activated,
            "activation_error": activation_error,
        }

    def pending_activation(self) -> dict[str, Any]:
        """仅返回本服务本次成功训练、尚未激活的权重。"""
        snap = self.snapshot()
        if not snap["launched_this_session"]:
            return {"activatable": False, "reason": "not launched this session"}
        if snap["running"]:
            return {"activatable": False, "reason": "training still running"}
        if snap["returncode"] != 0:
            return {
                "activatable": False,
                "reason": f"training returncode={snap['returncode']!r}",
            }
        if snap["activated_weights"]:
            return {"activatable": False, "reason": "already activated"}
        return pending_weights_activatable(snap["result"])

    def mark_activated(self, weights_path: Path | str) -> None:
        with self._lock:
            self._activated_weights = str(Path(weights_path).resolve())
            self._activation_error = None

    def mark_activation_failed(self, error: str) -> None:
        with self._lock:
            self._activation_error = str(error)

    @property
    def activated_weights(self) -> str | None:
        with self._lock:
            return self._activated_weights


# ---------------------------------------------------------------------------
# 质量门
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QualityGateResult:
    passed: bool
    rubiks_detection_rate: float
    old_map50: float
    baseline_old_map50: float
    old_map50_drop: float
    rubiks_ok: bool
    old_ok: bool
    failures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_baseline_old_map50(eval_json: Path | str) -> float:
    data = json.loads(Path(eval_json).read_text(encoding="utf-8"))
    holdout_map = data.get("holdout_map") or {}
    overall = holdout_map.get("overall") or {}
    if "mAP50" not in overall:
        raise KeyError(f"baseline eval 缺少 holdout_map.overall.mAP50: {eval_json}")
    return float(overall["mAP50"])


def evaluate_quality_gates(
    *,
    rubiks_detection_rate: float,
    old_map50: float,
    baseline_old_map50: float,
    rubiks_gate: float = RUBIKS_DETECT_GATE,
    max_drop: float = OLD_MAP50_DROP_MAX,
) -> QualityGateResult:
    """两个质量门：新类检出率、旧类 mAP50 相对下降。失败不重试。"""
    drop = float(baseline_old_map50) - float(old_map50)
    rubiks_ok = float(rubiks_detection_rate) >= float(rubiks_gate)
    old_ok = drop <= float(max_drop)
    failures: list[str] = []
    if not rubiks_ok:
        failures.append(
            f"rubiks detection_rate {rubiks_detection_rate:.4f} < gate {rubiks_gate:.2f}"
        )
    if not old_ok:
        failures.append(
            f"old mAP50 drop {drop:.4f} > max {max_drop:.2f} "
            f"(baseline={baseline_old_map50:.4f}, measured={old_map50:.4f})"
        )
    return QualityGateResult(
        passed=rubiks_ok and old_ok,
        rubiks_detection_rate=float(rubiks_detection_rate),
        old_map50=float(old_map50),
        baseline_old_map50=float(baseline_old_map50),
        old_map50_drop=float(drop),
        rubiks_ok=rubiks_ok,
        old_ok=old_ok,
        failures=tuple(failures),
    )


# ---------------------------------------------------------------------------
# 数据准备
# ---------------------------------------------------------------------------


def _list_images(images_dir: Path) -> list[Path]:
    files: list[Path] = []
    for suf in IMAGE_SUFFIXES:
        files.extend(images_dir.glob(f"*{suf}"))
    return sorted(files, key=lambda p: p.name)


def _file_digest(path: Path, nbytes: int = 1_048_576) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(nbytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def pair_images_and_labels(dataset_dir: Path) -> list[tuple[Path, Path]]:
    """图像/标签一一对应；缺任一侧即报错。"""
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"缺少 images/: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"缺少 labels/: {labels_dir}")
    images = _list_images(images_dir)
    if not images:
        raise FileNotFoundError(f"images/ 为空: {images_dir}")
    label_stems = {p.stem for p in labels_dir.glob("*.txt")}
    image_stems = {p.stem for p in images}
    if image_stems != label_stems:
        only_img = sorted(image_stems - label_stems)
        only_lbl = sorted(label_stems - image_stems)
        raise ValueError(
            f"{dataset_dir}: 图像/标签不一一对应 "
            f"(only_images={only_img[:5]}{'…' if len(only_img) > 5 else ''}, "
            f"only_labels={only_lbl[:5]}{'…' if len(only_lbl) > 5 else ''})"
        )
    return [(img, labels_dir / f"{img.stem}.txt") for img in images]


def _content_fingerprints(pairs: Sequence[tuple[Path, Path]]) -> set[str]:
    return {_file_digest(img) for img, _ in pairs}


def parse_label_class_ids(label_path: Path) -> list[int]:
    """解析 YOLO 标签文件中的 class id；空文件返回 []。"""
    text = Path(label_path).read_text(encoding="utf-8")
    ids: list[int] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        ids.append(int(line.split()[0]))
    return ids


def validate_label_ids(
    pairs: Sequence[tuple[Path, Path]],
    *,
    allowed: frozenset[int] | set[int],
    name: str,
) -> None:
    """校验标签 id 集合；空标签或非法 id 立即失败。"""
    allowed_set = frozenset(allowed)
    for _img, lbl in pairs:
        ids = parse_label_class_ids(lbl)
        if not ids:
            raise ValueError(f"{name}: 空标签 {lbl}")
        bad = sorted({i for i in ids if i not in allowed_set})
        if bad:
            raise ValueError(
                f"{name}: 非法 class id {bad} in {lbl}，允许 {sorted(allowed_set)}"
            )


def validate_incremental_inputs(
    *,
    old_train_dir: Path | str,
    old_holdout_dir: Path | str,
    enroll_dir: Path | str,
    base_weights: Path | str = DEFAULT_BASE_WEIGHTS,
) -> dict[str, Any]:
    """校验输入目录、配对、标签 id、holdout 不混入 train（按内容指纹）。"""
    old_train_dir = Path(old_train_dir)
    old_holdout_dir = Path(old_holdout_dir)
    enroll_dir = Path(enroll_dir)
    base_weights = Path(base_weights)

    for p, name in (
        (old_train_dir, "old_train_dir"),
        (old_holdout_dir, "old_holdout_dir"),
        (enroll_dir, "enroll_dir"),
    ):
        if not p.is_dir():
            raise FileNotFoundError(f"{name} 不存在: {p}")
    if not base_weights.is_file():
        raise FileNotFoundError(f"基线权重不存在: {base_weights}")

    manifest_path = enroll_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"增量数据缺少 manifest.json: {manifest_path}")
    try:
        enroll_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"增量数据 manifest 无法读取: {exc}") from exc
    domains = enroll_manifest.get("camera_domains")
    if not (
        enroll_manifest.get("front_camera_fixed") is True
        and enroll_manifest.get("front_labels_complete") is True
        and enroll_manifest.get("label_schema") == "final_6_class_v2"
        and isinstance(domains, list)
        and FIXED_FRONT_DOMAIN in domains
    ):
        raise ValueError(
            "增量数据缺少固定前置相机部署域或完整旧类标签；请重新采集"
        )
    front_train_declared = int(enroll_manifest.get("front_train_frames") or 0)
    front_holdout_declared = int(enroll_manifest.get("front_holdout_frames") or 0)
    if front_train_declared < FRONT_TRAIN_MIN:
        raise ValueError(
            f"固定前置相机训练帧不足: {front_train_declared}/{FRONT_TRAIN_MIN}"
        )
    if front_holdout_declared < FRONT_HOLDOUT_MIN:
        raise ValueError(
            f"固定前置相机 holdout 不足: {front_holdout_declared}/{FRONT_HOLDOUT_MIN}"
        )

    enroll_train_dir = enroll_dir
    enroll_holdout_dir = enroll_dir / "holdout"
    if not enroll_holdout_dir.is_dir():
        raise FileNotFoundError(f"enroll holdout 不存在: {enroll_holdout_dir}")

    old_train = pair_images_and_labels(old_train_dir)
    old_holdout = pair_images_and_labels(old_holdout_dir)
    new_train = pair_images_and_labels(enroll_train_dir)
    new_holdout = pair_images_and_labels(enroll_holdout_dir)

    # manifest 数字不能单独作为通行证；磁盘必须真有对应的部署域样本。
    front_train_actual = sum(1 for img, _ in new_train if img.stem.startswith("front_"))
    front_holdout_actual = sum(
        1 for img, _ in new_holdout if img.stem.startswith("front_")
    )
    if front_train_actual < FRONT_TRAIN_MIN:
        raise ValueError(
            f"固定前置相机训练文件不足: {front_train_actual}/{FRONT_TRAIN_MIN}"
        )
    if front_holdout_actual < FRONT_HOLDOUT_MIN:
        raise ValueError(
            f"固定前置相机 holdout 文件不足: {front_holdout_actual}/{FRONT_HOLDOUT_MIN}"
        )
    for name, pairs in (("训练", new_train), ("holdout", new_holdout)):
        front_ids: set[int] = set()
        for img, lbl in pairs:
            if img.stem.startswith("front_"):
                front_ids.update(parse_label_class_ids(lbl))
        if front_ids != set(range(6)):
            raise ValueError(
                f"固定前置相机{name}标签类别不完整: got={sorted(front_ids)} expected=0..5"
            )

    validate_label_ids(old_train, allowed=OLD_ALLOWED_CLASS_IDS, name="old_train")
    validate_label_ids(old_holdout, allowed=OLD_ALLOWED_CLASS_IDS, name="old_holdout")
    validate_label_ids(new_train, allowed=ENROLL_ALLOWED_CLASS_IDS, name="enroll_train")
    validate_label_ids(
        new_holdout, allowed=ENROLL_ALLOWED_CLASS_IDS, name="enroll_holdout"
    )
    for name, pairs in (("enroll_train", new_train), ("enroll_holdout", new_holdout)):
        missing_rubiks = [str(lbl) for _img, lbl in pairs
                          if RUBIKS_DST_CLASS_ID not in parse_label_class_ids(lbl)]
        if missing_rubiks:
            raise ValueError(f"{name}: {len(missing_rubiks)} 帧缺少 rubiks class 5")

    # holdout 不得混入 train（内容哈希）
    old_overlap = _content_fingerprints(old_train) & _content_fingerprints(old_holdout)
    if old_overlap:
        raise ValueError(
            f"旧类 holdout 内容混入 train（{len(old_overlap)} 帧相同内容）"
        )
    new_overlap = _content_fingerprints(new_train) & _content_fingerprints(new_holdout)
    if new_overlap:
        raise ValueError(
            f"新类 holdout 内容混入 train（{len(new_overlap)} 帧相同内容）"
        )

    return {
        "old_train": old_train,
        "old_holdout": old_holdout,
        "new_train": new_train,
        "new_holdout": new_holdout,
        "base_weights": base_weights,
        "enroll_manifest": enroll_manifest,
        "counts": {
            "old_train": len(old_train),
            "old_holdout": len(old_holdout),
            "new_train": len(new_train),
            "new_holdout": len(new_holdout),
        },
    }


def link_or_copy(src: Path, dst: Path) -> str:
    """优先硬链接，失败则复制。"""
    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def remap_yolo_label_text(
    text: str,
    mapping: Mapping[int, int],
) -> str:
    """按 mapping 重写每行 class id；未出现在 mapping 的 id 原样保留。"""
    out_lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        cid = int(parts[0])
        new_cid = int(mapping.get(cid, cid))
        out_lines.append(" ".join([str(new_cid), *parts[1:]]))
    return ("\n".join(out_lines) + ("\n" if out_lines else ""))


def stratified_fit_split(
    groups: Mapping[str, Sequence[Path]],
    *,
    seed: int,
    train_ratio: float = FIT_TRAIN_RATIO,
) -> tuple[list[Path], list[Path]]:
    """按组（旧类/新类）分别做确定性 fit-train/fit-val 划分。

    组内先按文件名排序再 shuffle；保证同 seed 可复现。n>=2 时每组至少 1 条 val。
    """
    if not (0.0 < float(train_ratio) < 1.0):
        raise ValueError(f"train_ratio 必须在 (0,1): {train_ratio}")
    rng = np.random.default_rng(int(seed))
    fit_train: list[Path] = []
    fit_val: list[Path] = []
    for key in sorted(groups.keys()):
        items = sorted((Path(p) for p in groups[key]), key=lambda p: p.name)
        n = len(items)
        if n == 0:
            continue
        idxs = np.arange(n)
        rng.shuffle(idxs)
        if n == 1:
            n_train = 1
        else:
            n_train = int(n * float(train_ratio))
            n_train = max(1, min(n - 1, n_train))
        train_idx = idxs[:n_train]
        val_idx = idxs[n_train:]
        fit_train.extend(items[int(i)] for i in train_idx)
        fit_val.extend(items[int(i)] for i in val_idx)
    # 最终列表按文件名排序，便于 manifest/文本确定比较（集合由 seed 决定）
    fit_train_sorted = sorted(fit_train, key=lambda p: p.name)
    fit_val_sorted = sorted(fit_val, key=lambda p: p.name)
    train_names = {p.name for p in fit_train_sorted}
    val_names = {p.name for p in fit_val_sorted}
    if train_names & val_names:
        raise RuntimeError("fit_train/fit_val 存在文件名交集")
    return fit_train_sorted, fit_val_sorted


def _write_split_list(path: Path, image_paths: Sequence[Path]) -> Path:
    """写入 split 列表：绝对图像路径（Ultralytics 按 cwd 解析相对路径，不能写 images/...）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [str(Path(p).resolve()) for p in image_paths]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def smoke_check_yolo_seg_yaml(
    data_yaml: Path | str,
    *,
    expected_train: int | None = None,
    expected_val: int | None = None,
    imgsz: int = 32,
) -> dict[str, Any]:
    """无 GPU、无 epoch：用 Ultralytics check_det_dataset + YOLODataset 扫描标签。

    证明 split 绝对路径可被当前 Ultralytics 正确解析；禁止启动正式训练。
    """
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import check_det_dataset

    data_yaml = Path(data_yaml)
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data yaml 不存在: {data_yaml}")

    data = check_det_dataset(str(data_yaml), autodownload=False)
    train_ds = YOLODataset(
        img_path=data["train"],
        data=data,
        task="segment",
        imgsz=int(imgsz),
        augment=False,
        prefix="smoke-train: ",
    )
    val_ds = YOLODataset(
        img_path=data["val"],
        data=data,
        task="segment",
        imgsz=int(imgsz),
        augment=False,
        prefix="smoke-val: ",
    )
    n_train = len(train_ds)
    n_val = len(val_ds)
    if n_train <= 0:
        raise ValueError(f"smoke: fit-train 未扫描到样本: {data_yaml}")
    if n_val <= 0:
        raise ValueError(f"smoke: fit-val 未扫描到样本: {data_yaml}")
    # YOLODataset 在无标签时会报错；此处再确认每条有 cls/segments
    for name, ds in (("train", train_ds), ("val", val_ds)):
        empty = sum(1 for lab in ds.labels if lab.get("cls") is None or len(lab.get("cls")) == 0)
        if empty:
            raise ValueError(f"smoke: {name} 有 {empty} 条空标签")
    if expected_train is not None and n_train != int(expected_train):
        raise ValueError(f"smoke: fit-train 数量 {n_train} != expected {expected_train}")
    if expected_val is not None and n_val != int(expected_val):
        raise ValueError(f"smoke: fit-val 数量 {n_val} != expected {expected_val}")
    return {
        "data_yaml": str(data_yaml.resolve()),
        "n_train": n_train,
        "n_val": n_val,
        "nc": int(data.get("nc", 0)),
        "train": str(data["train"]),
        "val": str(data["val"]),
    }


def _write_data_yaml(
    path: Path,
    *,
    data_root: Path,
    train_rel: str,
    val_rel: str,
    class_names: Sequence[str],
) -> Path:
    names = {i: n for i, n in enumerate(class_names)}
    cfg = {
        "path": str(data_root.resolve()),
        "train": train_rel,
        "val": val_rel,
        "names": names,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.dump(cfg, default_flow_style=False, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def prepare_incremental_dataset(
    *,
    work_dir: Path | str,
    old_train_dir: Path | str,
    old_holdout_dir: Path | str,
    enroll_dir: Path | str,
    base_weights: Path | str = DEFAULT_BASE_WEIGHTS,
    seed: int = 42,
    class_order: Sequence[str] = FINAL_CLASS_ORDER,
    job_id: str | None = None,
    fit_train_ratio: float = FIT_TRAIN_RATIO,
) -> dict[str, Any]:
    """构造独立工作目录：旧类标签保留，rubiks 0→5；生成三份 YAML + manifest。

    - 不修改源数据
    - 优先硬链接，失败复制
    - 仅在 work_dir 内重建本次 job 子树，不删除 work_dir 之外的目录
    - 训练池内按 seed 分层确定性 fit-train/fit-val（旧/新组分别切），holdout 完全隔离
    - 重复调用语义结果确定（manifest 不含墙钟字段）
    """
    work_dir = Path(work_dir)
    class_order = list(class_order)
    if class_order != list(FINAL_CLASS_ORDER):
        if len(class_order) != len(FINAL_CLASS_ORDER):
            raise ValueError(f"class_order 长度必须为 {len(FINAL_CLASS_ORDER)}")
        raise ValueError(
            f"class_order 必须为冻结顺序 {FINAL_CLASS_ORDER}，得到 {class_order}"
        )

    validated = validate_incremental_inputs(
        old_train_dir=old_train_dir,
        old_holdout_dir=old_holdout_dir,
        enroll_dir=enroll_dir,
        base_weights=base_weights,
    )

    job = job_id or "incremental_job"
    job_dir = work_dir / job
    # 仅清理本次 job 目录；若 work_dir 下有其它 job，一律保留
    if job_dir.exists():
        shutil.rmtree(job_dir)
    train_img = job_dir / "train" / "images"
    train_lbl = job_dir / "train" / "labels"
    splits_dir = job_dir / "train" / "splits"
    old_ho_img = job_dir / "old_holdout" / "images"
    old_ho_lbl = job_dir / "old_holdout" / "labels"
    new_ho_img = job_dir / "rubiks_holdout" / "images"
    new_ho_lbl = job_dir / "rubiks_holdout" / "labels"
    for d in (
        train_img,
        train_lbl,
        splits_dir,
        old_ho_img,
        old_ho_lbl,
        new_ho_img,
        new_ho_lbl,
    ):
        d.mkdir(parents=True, exist_ok=True)

    link_stats = {"hardlink": 0, "copy": 0}
    label_remap: dict[int, int] = {}

    def _link(src: Path, dst: Path) -> None:
        mode = link_or_copy(src, dst)
        link_stats[mode] = link_stats.get(mode, 0) + 1

    old_train_imgs: list[Path] = []
    new_train_imgs: list[Path] = []

    # 旧类 train：图像硬链，标签原样硬链（0..4）
    for img, lbl in validated["old_train"]:
        stem = f"old_{img.stem}"
        dst_img = train_img / f"{stem}{img.suffix}"
        _link(img, dst_img)
        _link(lbl, train_lbl / f"{stem}.txt")
        old_train_imgs.append(dst_img)

    # 新采集 train 已使用最终 6 类编号；原样复制标签，不改源。
    for img, lbl in validated["new_train"]:
        stem = f"rubiks_{img.stem}"
        dst_img = train_img / f"{stem}{img.suffix}"
        _link(img, dst_img)
        remapped = remap_yolo_label_text(lbl.read_text(encoding="utf-8"), label_remap)
        (train_lbl / f"{stem}.txt").write_text(remapped, encoding="utf-8")
        new_train_imgs.append(dst_img)

    # 旧类 holdout
    for img, lbl in validated["old_holdout"]:
        stem = img.stem
        _link(img, old_ho_img / f"{stem}{img.suffix}")
        _link(lbl, old_ho_lbl / f"{stem}.txt")

    # 新采集 holdout：最终 6 类编号原样保留。
    for img, lbl in validated["new_holdout"]:
        stem = img.stem
        _link(img, new_ho_img / f"{stem}{img.suffix}")
        remapped = remap_yolo_label_text(lbl.read_text(encoding="utf-8"), label_remap)
        (new_ho_lbl / f"{stem}.txt").write_text(remapped, encoding="utf-8")

    fit_train_imgs, fit_val_imgs = stratified_fit_split(
        {"old": old_train_imgs, "new": new_train_imgs},
        seed=int(seed),
        train_ratio=float(fit_train_ratio),
    )
    fit_train_txt = _write_split_list(splits_dir / "fit_train.txt", fit_train_imgs)
    fit_val_txt = _write_split_list(splits_dir / "fit_val.txt", fit_val_imgs)

    train_yaml = _write_data_yaml(
        job_dir / "data_train.yaml",
        data_root=job_dir / "train",
        train_rel="splits/fit_train.txt",
        val_rel="splits/fit_val.txt",
        class_names=class_order,
    )
    old_holdout_yaml = _write_data_yaml(
        job_dir / "data_old_holdout.yaml",
        data_root=job_dir / "old_holdout",
        train_rel="images",
        val_rel="images",
        class_names=class_order,
    )
    rubiks_holdout_yaml = _write_data_yaml(
        job_dir / "data_rubiks_holdout.yaml",
        data_root=job_dir / "rubiks_holdout",
        train_rel="images",
        val_rel="images",
        class_names=class_order,
    )

    # 二次校验：job 内 train 不含 holdout 内容；fit split 无交集
    train_pairs = pair_images_and_labels(job_dir / "train")
    old_ho_pairs = pair_images_and_labels(job_dir / "old_holdout")
    new_ho_pairs = pair_images_and_labels(job_dir / "rubiks_holdout")
    train_fp = _content_fingerprints(train_pairs)
    if train_fp & _content_fingerprints(old_ho_pairs):
        raise RuntimeError("内部错误：旧 holdout 混入 train 工作区")
    if train_fp & _content_fingerprints(new_ho_pairs):
        raise RuntimeError("内部错误：新 holdout 混入 train 工作区")
    fit_train_names = {p.name for p in fit_train_imgs}
    fit_val_names = {p.name for p in fit_val_imgs}
    if fit_train_names & fit_val_names:
        raise RuntimeError("内部错误：fit_train/fit_val 有交集")
    if fit_train_names | fit_val_names != {p.name for p in old_train_imgs + new_train_imgs}:
        raise RuntimeError("内部错误：fit split 未覆盖全部训练池")

    # 抽检：每张新采集图必须包含 rubiks=5；前置图还可包含完整旧类。
    sample_new = (
        job_dir / "train" / "labels" / f"rubiks_{validated['new_train'][0][0].stem}.txt"
    )
    for line in sample_new.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cid = int(line.split()[0])
            continue
    if RUBIKS_DST_CLASS_ID not in parse_label_class_ids(sample_new):
        raise RuntimeError(f"rubiks 标签缺少 class 5: {sample_new}")

    # 语义 manifest：不含墙钟；运行时戳隔离写入 manifest_runtime.json
    manifest = {
        "job_id": job,
        "seed": int(seed),
        "split_seed": int(seed),
        "fit_train_ratio": float(fit_train_ratio),
        "class_order": list(class_order),
        "label_remap": {},
        "sources": {
            "old_train_dir": str(Path(old_train_dir).resolve()),
            "old_holdout_dir": str(Path(old_holdout_dir).resolve()),
            "enroll_dir": str(Path(enroll_dir).resolve()),
            "base_weights": str(Path(base_weights).resolve()),
        },
        "counts": {
            "train_total": len(train_pairs),
            "fit_train": len(fit_train_imgs),
            "fit_val": len(fit_val_imgs),
            "old_train": validated["counts"]["old_train"],
            "new_train": validated["counts"]["new_train"],
            "old_holdout": validated["counts"]["old_holdout"],
            "new_holdout": validated["counts"]["new_holdout"],
        },
        "splits": {
            "fit_train": sorted(fit_train_names),
            "fit_val": sorted(fit_val_names),
        },
        "paths": {
            "job_dir": str(job_dir.resolve()),
            "train_dir": str((job_dir / "train").resolve()),
            "old_holdout_dir": str((job_dir / "old_holdout").resolve()),
            "rubiks_holdout_dir": str((job_dir / "rubiks_holdout").resolve()),
            "data_train_yaml": str(train_yaml.resolve()),
            "data_old_holdout_yaml": str(old_holdout_yaml.resolve()),
            "data_rubiks_holdout_yaml": str(rubiks_holdout_yaml.resolve()),
            "fit_train_txt": str(fit_train_txt.resolve()),
            "fit_val_txt": str(fit_val_txt.resolve()),
        },
        "link_stats": link_stats,
    }
    atomic_write_json(job_dir / "manifest.json", manifest)
    atomic_write_json(
        job_dir / "manifest_runtime.json",
        {"created_unix": time.time(), "job_id": job},
    )
    return manifest


def assert_base_weights_allowed(weights: Path | str) -> Path:
    """禁止退回 yolo11s-seg.pt 从头训练；必须从 desk_v4/best.pt 起步。"""
    path = Path(weights)
    text = str(path).replace("\\", "/")
    if path.name == "yolo11s-seg.pt" or text.endswith("/yolo11s-seg.pt"):
        raise ValueError("禁止使用 yolo11s-seg.pt 从头训练；必须从 desk_v4/best.pt 增量")
    if "desk_v4" not in text or path.name != "best.pt":
        raise ValueError(f"初始权重必须是 desk_v4/best.pt，收到: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"初始权重不存在: {path}")
    return path
