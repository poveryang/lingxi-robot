"""相对空间描述：用已知物体锚定未知/低置信检测位置（确定性模板，无 LLM）。"""

from __future__ import annotations

from typing import Optional

import numpy as np

from lingxi.dialogue.resolver import describe


def nearest_anchor(position: np.ndarray, snapshot: list[dict],
                   exclude_ids: Optional[set[str]] = None) -> Optional[dict]:
    """选距离最近的已知可抓物或容器作为空间锚点。"""
    exclude_ids = exclude_ids or set()
    best, best_d = None, 1e9
    p = np.asarray(position, dtype=np.float64)[:2]
    for e in snapshot:
        if e["id"] in exclude_ids:
            continue
        if "pickable" not in e["affordances"] and "container" not in e["affordances"]:
            continue
        q = np.asarray(e["state"]["position"], dtype=np.float64)[:2]
        d = float(np.linalg.norm(p - q))
        if d < best_d:
            best, best_d = e, d
    return best


def relative_phrase(position: np.ndarray, snapshot: list[dict],
                    exclude_ids: Optional[set[str]] = None) -> str:
    """生成「在XX左边/右边/旁边/前面/后面」类短语。

    约定（与 desk_scene 相机一致）：世界 +y ≈ 图像右侧，+x ≈ 远离相机（桌面远侧）。
    """
    anchor = nearest_anchor(position, snapshot, exclude_ids=exclude_ids)
    if anchor is None:
        return "桌上某个位置"
    p = np.asarray(position, dtype=np.float64)
    a = np.asarray(anchor["state"]["position"], dtype=np.float64)
    dx, dy = float(p[0] - a[0]), float(p[1] - a[1])
    name = describe(anchor["id"])
    if abs(dx) < 0.04 and abs(dy) < 0.04:
        return f"{name}旁边"
    # 主轴选更大分量
    if abs(dy) >= abs(dx):
        side = "右边" if dy > 0 else "左边"
    else:
        side = "前面" if dx > 0 else "后面"
    return f"{name}{side}"


def low_conf_question(position: np.ndarray, snapshot: list[dict],
                      guessed_label: str | None = None) -> str:
    """低置信问询话术。"""
    where = relative_phrase(position, snapshot)
    if guessed_label:
        return f"我不太确定{where}是不是{guessed_label}，你能告诉我那是什么吗？"
    return f"我不太确定{where}是什么，你能告诉我吗？"


def correction_ack(object_desc: str, correct_label: str | None) -> str:
    if correct_label:
        return f"好的，我记下了：{object_desc}其实是{correct_label}。需要我现在就记住并采集学习吗？"
    return f"好的，我知道认错了（{object_desc}）。正确名称是什么？可以说「那是XXX」。"
