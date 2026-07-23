"""在线学习 UI 状态聚合（纯函数，无 Gradio / ManiSkill）。

输入仅为普通 dict / path；由调用方传入 OVD 状态、enrollment 进度、
TrainingJobController.snapshot() 与数据根。遗留磁盘成功结果不自动变成
passed（必须以 launched_this_session 为准）。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

# 与 EnrollmentConfig 达标线一致
DATASET_MIN_VALID = 60
DATASET_MIN_HOLDOUT = 20
FRONT_TRAIN_MIN = 15
FRONT_HOLDOUT_MIN = 10
FIXED_FRONT_DOMAIN = "desk_front_camera_fixed_calibration"

PHASES = frozenset({
    "empty",
    "target_ready",
    "capturing",
    "dataset_ready",
    "training",
    "passed",
    "failed",
})


@dataclass(frozen=True)
class LearningUIState:
    phase: str
    target_name: str = ""
    slug: str = ""
    message: str = ""
    collect_visible: bool = False
    cancel_visible: bool = False
    train_visible: bool = False
    valid_frames: int = 0
    holdout_frames: int = 0
    views_done: int = 0
    views_total: int = 0
    faces_seen: list[int] = field(default_factory=list)
    coverage_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _faces_list(value: Any) -> list[int]:
    if not isinstance(value, (list, tuple)):
        return []
    out: list[int] = []
    for item in value:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            continue
    return out


def _coverage(views_done: int, views_total: int) -> float:
    if views_total <= 0:
        return 0.0
    ratio = float(views_done) / float(views_total)
    return max(0.0, min(1.0, ratio))


def _views_from_enrollment(enrollment: Mapping[str, Any]) -> tuple[int, int]:
    """已完成有效视点 / 计划总视点（禁止用墙钟或帧数伪造空间覆盖）。"""
    n_rounds = _safe_int(enrollment.get("n_rounds"))
    n_views = _safe_int(enrollment.get("n_views"))
    round_idx = _safe_int(enrollment.get("round_idx"))
    view_idx = _safe_int(enrollment.get("view_idx"))
    views_total = max(0, n_rounds * n_views)
    if views_total <= 0:
        return 0, 0
    # view_idx 在进入该视点时写入，故此前完成数 = round_idx*n_views + view_idx
    views_done = min(views_total, max(0, round_idx * n_views + view_idx))
    return views_done, views_total


def _views_from_manifest(manifest: Mapping[str, Any]) -> tuple[int, int]:
    rounds = manifest.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        return 0, 0
    views_done = 0
    views_total = 0
    for item in rounds:
        if not isinstance(item, Mapping):
            continue
        ok = _safe_int(item.get("views_ok"))
        views_done += max(0, ok)
        # 计划视点：若缺省则按本轮实际成功视点计（不夸大）
        planned = item.get("views_planned", item.get("n_views", ok))
        views_total += max(0, _safe_int(planned, ok))
    return views_done, views_total


def read_enroll_manifest(
    dataset_root: Path | str | None,
    slug: str,
) -> Optional[dict[str, Any]]:
    """读取 enroll_<slug>/manifest.json；损坏或缺失返回 None。"""
    if not dataset_root or not slug:
        return None
    path = Path(dataset_root) / f"enroll_{slug}" / "manifest.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def manifest_dataset_ready(manifest: Mapping[str, Any] | None) -> bool:
    """达标数据集：不得只凭目录存在。"""
    if not isinstance(manifest, Mapping):
        return False
    valid = _safe_int(manifest.get("valid_frames"))
    holdout = _safe_int(manifest.get("holdout_frames"))
    label_src = str(manifest.get("training_label_source") or "").strip()
    recon = manifest.get("recon_quality")
    recon_pass = isinstance(recon, Mapping) and recon.get("pass") is True
    domains = manifest.get("camera_domains")
    has_fixed_front = (
        manifest.get("front_camera_fixed") is True
        and manifest.get("front_labels_complete") is True
        and manifest.get("label_schema") == "final_6_class_v2"
        and isinstance(domains, (list, tuple))
        and FIXED_FRONT_DOMAIN in domains
        and isinstance(manifest.get("front_class_instances"), Mapping)
        and all(
            _safe_int(manifest["front_class_instances"].get(name)) > 0
            for name in ("gelatin_box", "banana", "apple",
                         "potted_meat_can", "plate", "rubiks")
        )
    )
    return (
        valid >= DATASET_MIN_VALID
        and holdout >= DATASET_MIN_HOLDOUT
        and bool(label_src)
        and recon_pass
        and has_fixed_front
        and _safe_int(manifest.get("front_train_frames")) >= FRONT_TRAIN_MIN
        and _safe_int(manifest.get("front_holdout_frames")) >= FRONT_HOLDOUT_MIN
    )


def _training_phase(training: Mapping[str, Any]) -> Optional[str]:
    """仅本服务本次启动的训练结果有效；遗留 result.json 不自动 passed。"""
    # 重置场景已成功启用模型后，训练流程已经收口，在线学习卡恢复空闲态。
    if training.get("activated_weights"):
        return None
    if not training.get("launched_this_session"):
        return None
    progress = _as_mapping(training.get("progress"))
    result = _as_mapping(training.get("result"))
    state = str(progress.get("state") or "idle")
    running = bool(training.get("running"))
    if running or state in ("preparing", "training", "evaluating"):
        return "training"
    if state == "passed" and result.get("passed") is True:
        return "passed"
    if state == "failed":
        return "failed"
    # 进程已结束但未通过：诚实 failed，禁止伪装 passed
    if not running and training.get("returncode") not in (None, 0):
        return "failed"
    if not running and result.get("passed") is False and state not in ("idle", ""):
        return "failed"
    return None


def aggregate_learning_state(
    *,
    ovd: Mapping[str, Any] | None = None,
    enrollment: Mapping[str, Any] | None = None,
    training: Mapping[str, Any] | None = None,
    dataset_root: Path | str | None = None,
) -> LearningUIState:
    """确定性状态聚合。

    优先级：capturing → training/passed/failed → dataset_ready → target_ready → empty
    """
    ovd = _as_mapping(ovd)
    enrollment = _as_mapping(enrollment)
    training = _as_mapping(training)

    object_id = ovd.get("object_id")
    learning_requested = bool(ovd.get("learning_requested"))
    target_name = str(
        ovd.get("enroll_display_name")
        or enrollment.get("display_name")
        or ""
    ).strip()
    slug = str(
        ovd.get("enroll_slug")
        or enrollment.get("slug")
        or ""
    ).strip()

    ep_state = str(enrollment.get("state") or "idle")
    views_done, views_total = _views_from_enrollment(enrollment)
    faces_seen = _faces_list(enrollment.get("faces_seen"))
    valid_frames = _safe_int(enrollment.get("valid_frames"))
    holdout_frames = _safe_int(enrollment.get("holdout_frames"))

    manifest = read_enroll_manifest(dataset_root, slug) if slug else None
    if manifest is not None:
        if not faces_seen:
            faces_seen = _faces_list(manifest.get("faces_seen"))
        if valid_frames <= 0:
            valid_frames = _safe_int(manifest.get("valid_frames"))
        if holdout_frames <= 0:
            holdout_frames = _safe_int(manifest.get("holdout_frames"))
        if views_total <= 0:
            views_done, views_total = _views_from_manifest(manifest)

    coverage_ratio = _coverage(views_done, views_total)
    has_target = bool(object_id) and learning_requested

    # 1) 采集进行中优先
    if ep_state in ("running", "cancelling"):
        msg = str(enrollment.get("message") or "正在采集")
        if ep_state == "cancelling":
            msg = str(enrollment.get("message") or "正在取消采集")
        return LearningUIState(
            phase="capturing",
            target_name=target_name or str(enrollment.get("display_name") or ""),
            slug=slug,
            message=msg,
            collect_visible=False,
            cancel_visible=True,
            train_visible=False,
            valid_frames=valid_frames,
            holdout_frames=holdout_frames,
            views_done=views_done,
            views_total=views_total,
            faces_seen=faces_seen,
            coverage_ratio=coverage_ratio,
        )

    # 2) 本服务训练快照
    train_phase = _training_phase(training)
    if train_phase is not None:
        progress = _as_mapping(training.get("progress"))
        result = _as_mapping(training.get("result"))
        if train_phase == "training":
            message = str(progress.get("message") or "增量训练进行中")
        elif train_phase == "passed":
            message = str(progress.get("message") or "质量门通过，重置场景后启用")
        else:
            err = progress.get("error") or result.get("error") or "训练失败"
            message = str(err).splitlines()[0]
        return LearningUIState(
            phase=train_phase,
            target_name=target_name,
            slug=slug,
            message=message,
            collect_visible=False,
            cancel_visible=False,
            train_visible=False,
            valid_frames=valid_frames,
            holdout_frames=holdout_frames,
            views_done=views_done,
            views_total=views_total,
            faces_seen=faces_seen,
            coverage_ratio=coverage_ratio,
        )

    # 3) 无当前确认 guest：即便磁盘有历史 rubiks 数据 → empty
    if not has_target:
        return LearningUIState(
            phase="empty",
            target_name="",
            slug="",
            message="尚未确认学习对象",
            collect_visible=False,
            cancel_visible=False,
            train_visible=False,
        )

    # 4) 当前 slug 数据集是否达标
    if manifest_dataset_ready(manifest):
        assert manifest is not None
        m_views_done, m_views_total = _views_from_manifest(manifest)
        if m_views_total > 0:
            views_done, views_total = m_views_done, m_views_total
            coverage_ratio = _coverage(views_done, views_total)
        return LearningUIState(
            phase="dataset_ready",
            target_name=target_name,
            slug=slug,
            message="数据集已达标，可开始训练",
            collect_visible=False,
            cancel_visible=False,
            train_visible=True,
            valid_frames=_safe_int(manifest.get("valid_frames"), valid_frames),
            holdout_frames=_safe_int(manifest.get("holdout_frames"), holdout_frames),
            views_done=views_done,
            views_total=views_total,
            faces_seen=_faces_list(manifest.get("faces_seen")) or faces_seen,
            coverage_ratio=coverage_ratio,
        )

    # 5) 已确认对象且请求学习，但无达标数据
    reason = "尚无达标采集数据"
    if manifest is None:
        reason = "尚无采集数据"
    elif not (
        manifest.get("front_camera_fixed") is True
        and isinstance(manifest.get("camera_domains"), (list, tuple))
        and FIXED_FRONT_DOMAIN in manifest.get("camera_domains", [])
    ):
        reason = "缺少固定前置相机数据，请重新采集"
    elif not (
        manifest.get("front_labels_complete") is True
        and manifest.get("label_schema") == "final_6_class_v2"
        and isinstance(manifest.get("front_class_instances"), Mapping)
        and all(
            _safe_int(manifest["front_class_instances"].get(name)) > 0
            for name in ("gelatin_box", "banana", "apple",
                         "potted_meat_can", "plate", "rubiks")
        )
    ):
        reason = "前置全景缺少旧物体完整标签，请重新采集"
    elif _safe_int(manifest.get("front_train_frames")) < FRONT_TRAIN_MIN:
        reason = (
            f"前置相机训练帧不足（{_safe_int(manifest.get('front_train_frames'))}"
            f"/{FRONT_TRAIN_MIN}）"
        )
    elif _safe_int(manifest.get("front_holdout_frames")) < FRONT_HOLDOUT_MIN:
        reason = (
            f"前置相机 holdout 不足（{_safe_int(manifest.get('front_holdout_frames'))}"
            f"/{FRONT_HOLDOUT_MIN}）"
        )
    elif not str(manifest.get("training_label_source") or "").strip():
        reason = "标签来源缺失"
    elif not (
        isinstance(manifest.get("recon_quality"), Mapping)
        and manifest["recon_quality"].get("pass") is True
    ):
        reason = "重建质量未达标"
    elif _safe_int(manifest.get("valid_frames")) < DATASET_MIN_VALID:
        reason = (
            f"有效帧不足（{_safe_int(manifest.get('valid_frames'))}"
            f"/{DATASET_MIN_VALID}）"
        )
    elif _safe_int(manifest.get("holdout_frames")) < DATASET_MIN_HOLDOUT:
        reason = (
            f"holdout 不足（{_safe_int(manifest.get('holdout_frames'))}"
            f"/{DATASET_MIN_HOLDOUT}）"
        )
    return LearningUIState(
        phase="target_ready",
        target_name=target_name,
        slug=slug,
        message=reason,
        collect_visible=True,
        cancel_visible=False,
        train_visible=False,
        valid_frames=valid_frames,
        holdout_frames=holdout_frames,
        views_done=views_done,
        views_total=views_total,
        faces_seen=faces_seen,
        coverage_ratio=coverage_ratio,
    )
