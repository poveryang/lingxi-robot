"""桌面开放词汇检测（OVD）：事件触发 YOLOE，原始候选 + 闭集冲突标注。

铁律（OVD-01-A）：
- 使用 YOLOE 原始 masks/conf；去重后 top-3；**绝不**因闭集重叠硬删候选；
- 闭集检测只确定性附带「重叠类/置信度」供话术；
- GT / actor ID **绝不**参与运行时排序、选择或问句；
- 模型事件触发并预热，不与闭集每帧竞争。

OVD-01-B（冲突展示/语义门，非推理阈值）：
- 闭集重叠 conf < CLOSED_KNOWN_DISPLAY_CONF → UI/语义只呈现「疑似…」；
  **不得**绑定为确定已知对象，**不得**合成 apple_2 等实例名；
- conf ≥ 门限 → 保留「目前被识别为…」已知类话术；
- **绝不**全局抬高闭集模型推理 conf；CLOSED_CONF / 候选排序不变。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lingxi.perception.runtime_assets import (
    YOLOE_WEIGHTS,
    ensure_ultralytics_runtime_assets,
)

PROMPT = "colored cube"  # 冻结；不得在本卡改提示词刷分
CONF_KEEP = 0.01         # 原始召回下限（排序用）；确认交互取 top-k
TOP_K = 3
DEDUPE_IOU = 0.50
CLOSED_ATTACH_IOU = 0.05
CLOSED_ATTACH_INTER_PX = 20
CLOSED_CONF = 0.25
# OVD 冲突展示门：仅话术/语义；不改 ModelDetector / predict_closed_dets 推理阈值
CLOSED_KNOWN_DISPLAY_CONF = 0.90
DEVICE = 0
MAX_DET = 30

ensure_ultralytics_runtime_assets()


@dataclass
class ClosedOverlap:
    class_name: str
    conf: float
    iou: float


@dataclass
class OVDCandidate:
    conf: float
    mask: np.ndarray
    bbox: tuple[int, int, int, int] | None
    closed_overlap: ClosedOverlap | None = None
    position: list[float] | None = None  # 世界系 xyz；反投影后填写


@dataclass
class ClosedDet:
    class_name: str
    conf: float
    mask: np.ndarray


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.astype(bool)
    bb = b.astype(bool)
    inter = np.logical_and(aa, bb).sum()
    union = np.logical_or(aa, bb).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def mask_inter_px(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.logical_and(a.astype(bool), b.astype(bool)).sum())


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def dedupe_raw_candidates(cands: list[OVDCandidate],
                          iou_thresh: float = DEDUPE_IOU) -> list[OVDCandidate]:
    """按 conf 降序贪心去重；保留高分，不看闭集、不看 GT。"""
    ordered = sorted(cands, key=lambda c: c.conf, reverse=True)
    kept: list[OVDCandidate] = []
    for c in ordered:
        if any(mask_iou(c.mask, k.mask) >= iou_thresh for k in kept):
            continue
        kept.append(c)
    return kept


def attach_closed_overlaps(cands: list[OVDCandidate],
                           closed: list[ClosedDet]) -> list[OVDCandidate]:
    """为每候选附带重叠闭集类/置信度；绝不删除候选。"""
    out: list[OVDCandidate] = []
    for c in cands:
        best: ClosedOverlap | None = None
        for d in closed:
            iou = mask_iou(c.mask, d.mask)
            inter = mask_inter_px(c.mask, d.mask)
            if inter < CLOSED_ATTACH_INTER_PX and iou < CLOSED_ATTACH_IOU:
                continue
            if best is None or d.conf > best.conf or (
                    d.conf == best.conf and iou > best.iou):
                best = ClosedOverlap(class_name=d.class_name, conf=float(d.conf),
                                     iou=float(iou))
        out.append(OVDCandidate(
            conf=c.conf, mask=c.mask, bbox=c.bbox,
            closed_overlap=best, position=c.position,
        ))
    return out


def select_raw_topk(cands: list[OVDCandidate], k: int = TOP_K) -> list[OVDCandidate]:
    """原始 YOLOE → 去重 → conf top-k。闭集信息不参与排序。"""
    return dedupe_raw_candidates(cands)[:k]


def is_definite_known_overlap(overlap: ClosedOverlap | None) -> bool:
    """闭集重叠是否达到「确定已知类」展示门（≠ 推理阈值）。"""
    return overlap is not None and float(overlap.conf) >= CLOSED_KNOWN_DISPLAY_CONF


def known_instance_id_for_overlap(overlap: ClosedOverlap | None) -> None:
    """OVD 冲突层永不合成已知实例 ID（禁止 apple_2 等）。

    返回类型固定为 None，供语义/UI 明示：冲突附带不是对象绑定。
    """
    _ = overlap
    return None


def conflict_display(overlap: ClosedOverlap | None) -> dict[str, Any] | None:
    """OVD 冲突的只读展示视图（不改候选、不绑定实例）。"""
    if overlap is None:
        return None
    from lingxi.scene.catalog import cn_name
    name = cn_name(overlap.class_name)
    conf = float(overlap.conf)
    definite = conf >= CLOSED_KNOWN_DISPLAY_CONF
    pct = int(round(conf * 100))
    if definite:
        phrase = f"目前被识别为{name}（置信度{conf:.2f}）"
        label = name
    else:
        phrase = f"疑似{name}（置信度 {pct}%）"
        label = f"疑似{name}"
    return {
        "phrase": phrase,
        "label": label,
        "class_name": overlap.class_name,
        "conf": conf,
        "definite_known": definite,
        "known_instance_id": known_instance_id_for_overlap(overlap),
    }


def conflict_phrase(overlap: ClosedOverlap | None) -> str:
    """冲突话术；无重叠则空串。低置信走「疑似」，高置信保留原已知类句式。"""
    view = conflict_display(overlap)
    return "" if view is None else str(view["phrase"])


def _container_self_mention(relative_where: str) -> str | None:
    """「右边的黄色盒子本身」→「右边有一个黄色盒子」；非容器本体则 None。"""
    if not relative_where.endswith("本身"):
        return None
    base = relative_where[:-2]
    for side in ("左边", "右边"):
        prefix = f"{side}的"
        if base.startswith(prefix) and base.endswith("盒子"):
            return f"{side}有一个{base[len(prefix):]}"
    return base or None


def confirm_question(relative_where: str, overlap: ClosedOverlap | None,
                     index: int, total: int) -> str:
    """逐个确认候选；固定模板（非 LLM），问法口语化。

    贴容器中心的候选按 conf 序先问盒子本身，例如：
    「我看到右边有一个黄色盒子。这是你说的魔方吗？」
    """
    _ = total
    lead = "我看到" if index == 0 else "那再看"
    mention = _container_self_mention(relative_where)
    if mention is not None:
        prefix = f"{lead}{mention}。"
    else:
        prefix = f"{lead}{relative_where}有个彩色方块。"
    view = conflict_display(overlap)
    if view and mention is None:
        # 容器本体不问「疑似苹果」类冲突；普通候选保留闭集附带
        pct = int(round(float(view["conf"]) * 100))
        label = str(view["label"])
        prefix += f"它目前{label}，置信度{pct}%。"
    return prefix + "这是你说的魔方吗？"


def learning_question() -> str:
    return "要让机器人记住这是魔方吗？"


def learning_ack_requested() -> str:
    return "好，魔方已加入待学习列表。"


def learning_ack_declined() -> str:
    return "好，先不学习。"


def is_guest_object_query(query) -> bool:
    """闭集 catalog 无法命中的客座说法：魔方 / 彩色方块。"""
    if query is None:
        return False
    shape = getattr(query, "shape", None)
    category = getattr(query, "category", None)
    object_id = getattr(query, "object_id", None)
    # object_id=rubiks_01：本地 LLM 常从场景说明抄出 id，却把 category 标成 padlock
    return (
        shape in ("rubiks", "cube")
        or category in ("cube", "rubiks")
        or object_id == "rubiks_01"
    )


def filter_unconfirmed_guests(snapshot: list[dict],
                              confirmed_ids: set[str] | None = None) -> list[dict]:
    """未确认 guest 不进闭集 resolver / LLM snapshot / UI 已知列表。"""
    from lingxi.scene.catalog import OBJECT_META
    confirmed = confirmed_ids or set()
    out = []
    for e in snapshot:
        meta = OBJECT_META.get(e["id"], {})
        if meta.get("guest") and e["id"] not in confirmed:
            continue
        out.append(e)
    return out


def parse_yes_no(text: str) -> str | None:
    """自然肯定/否定判断；兼容口语、ASR 标点与完整短句。"""
    import re

    t = re.sub(r"[^\w\u4e00-\u9fff]", "", (text or "").strip().lower())
    if not t:
        return None
    no_markers = (
        "不是", "不对", "不太对", "认错", "搞错", "看错", "错了",
        "换一个", "下一个", "别选", "不要这个", "否", "no",
    )
    yes_markers = (
        "就是它", "就是这个", "这个没错", "找对了", "你找到了",
        "没错", "对的", "对啊", "对呀", "对就是", "是的", "是这个",
        "确认", "可以", "行", "好啊", "好的", "嗯对", "没问题", "yes",
    )
    if any(m in t for m in no_markers) or t in ("不", "否", "n"):
        return "no"
    if any(m in t for m in yes_markers) or t in ("是", "对", "嗯", "好", "行", "y"):
        return "yes"
    return None


class OpenWorldDetector:
    """预热后的 YOLOE 包装；仅事件触发。"""

    def __init__(self, weights: Path | str | None = None, prompt: str = PROMPT,
                 device: int = DEVICE):
        self.weights = Path(weights) if weights else YOLOE_WEIGHTS
        self.prompt = prompt
        self.device = device
        self._model = None
        self._warmed = False

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.weights.is_file():
            raise FileNotFoundError(f"YOLOE weights missing: {self.weights}")
        ensure_ultralytics_runtime_assets()
        from ultralytics import YOLO
        self._model = YOLO(str(self.weights))
        pe = self._model.get_text_pe([self.prompt])
        self._model.set_classes([self.prompt], pe)

    def warmup(self) -> float:
        """启动时调用一次；返回预测耗时 ms。"""
        import time
        self.ensure_loaded()
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy[200:280, 280:360] = (40, 180, 220)
        bgr = cv2.cvtColor(dummy, cv2.COLOR_RGB2BGR)
        t0 = time.perf_counter()
        self._model.predict(bgr, conf=CONF_KEEP, verbose=False,
                            device=self.device, max_det=MAX_DET)
        self._warmed = True
        return (time.perf_counter() - t0) * 1000.0

    def predict_raw(self, rgb: np.ndarray) -> list[OVDCandidate]:
        """原始 YOLOE 候选（含 mask）；不读 GT/actor ID。"""
        self.ensure_loaded()
        if not self._warmed:
            self.warmup()
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        results = self._model.predict(
            bgr, conf=CONF_KEEP, verbose=False, device=self.device, max_det=MAX_DET)
        cands: list[OVDCandidate] = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return cands
        r = results[0]
        for i in range(len(r.boxes)):
            conf = float(r.boxes.conf[i].cpu().numpy())
            if r.masks is None:
                continue
            mask_small = r.masks.data[i].cpu().numpy()
            mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
            raw = (mask > 0.5).astype(np.uint8) * 255
            cands.append(OVDCandidate(
                conf=conf, mask=raw, bbox=bbox_from_mask(raw)))
        return cands


def predict_closed_dets(closed_model, rgb: np.ndarray,
                        conf: float = CLOSED_CONF) -> list[ClosedDet]:
    """闭集 YOLO → 带 mask 的检测列表（仅用于冲突附带）。"""
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    results = closed_model.predict(
        bgr, conf=conf, verbose=False, device=DEVICE, max_det=MAX_DET)
    out: list[ClosedDet] = []
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return out
    r = results[0]
    names = r.names if isinstance(r.names, dict) else {
        i: n for i, n in enumerate(r.names)}
    for i in range(len(r.boxes)):
        c = float(r.boxes.conf[i].cpu().numpy())
        cls_id = int(r.boxes.cls[i].cpu().numpy())
        cname = names.get(cls_id, str(cls_id))
        if r.masks is None:
            continue
        mask_small = r.masks.data[i].cpu().numpy()
        mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
        raw = (mask > 0.5).astype(np.uint8) * 255
        out.append(ClosedDet(class_name=str(cname), conf=c, mask=raw))
    return out


def run_ovd_on_rgb(ovd: OpenWorldDetector, closed_model, rgb: np.ndarray,
                   depth_m: np.ndarray | None = None,
                   K: np.ndarray | None = None,
                   E: np.ndarray | None = None) -> list[OVDCandidate]:
    """事件路径：raw YOLOE → 去重 top-3 → 附带闭集冲突 → 可选反投影。"""
    raw = ovd.predict_raw(rgb)
    top = select_raw_topk(raw, k=TOP_K)
    # 附带前先拷贝：保证闭集路径无法「删掉」候选
    n_before = len(top)
    closed = predict_closed_dets(closed_model, rgb) if closed_model is not None else []
    top = attach_closed_overlaps(top, closed)
    assert len(top) == n_before, "closed overlap must not drop candidates"
    if depth_m is not None and K is not None and E is not None:
        from lingxi.perception.rgbd import detection_from_mask
        for i, c in enumerate(top):
            det = detection_from_mask(
                c.mask, depth_m, K, E, color=None, shape="cube")
            if det is not None:
                top[i] = OVDCandidate(
                    conf=c.conf, mask=c.mask, bbox=c.bbox,
                    closed_overlap=c.closed_overlap,
                    position=[float(x) for x in det.position],
                )
    return top


def candidate_to_public_dict(c: OVDCandidate) -> dict[str, Any]:
    """UI/对话用可序列化视图（不含 mask 大数组时可剥）。"""
    display = conflict_display(c.closed_overlap)
    d: dict[str, Any] = {
        "conf": round(float(c.conf), 4),
        "bbox": list(c.bbox) if c.bbox is not None else None,
        "position": c.position,
        "closed_overlap": None if c.closed_overlap is None else {
            "class": c.closed_overlap.class_name,
            "conf": round(float(c.closed_overlap.conf), 4),
            "iou": round(float(c.closed_overlap.iou), 4),
            "definite_known": bool(display and display["definite_known"]),
            "display_label": None if display is None else display["label"],
            "known_instance_id": None,
        },
    }
    return d
