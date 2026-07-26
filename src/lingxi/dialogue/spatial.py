"""相对空间描述：用已知物体锚定未知/低置信检测位置（确定性模板，无 LLM）。"""

from __future__ import annotations

from typing import Optional

import numpy as np

from lingxi.dialogue.resolver import describe


def nearest_anchor(position: np.ndarray, snapshot: list[dict],
                   exclude_ids: Optional[set[str]] = None,
                   *, prefer_containers: bool = False) -> Optional[dict]:
    """按主相机画面距离选最近已知锚点；OVD 可优先静态容器地标。"""
    exclude_ids = exclude_ids or set()
    best, best_d = None, 1e9
    candidates = [
        e for e in snapshot
        if e["id"] not in exclude_ids
        and ("pickable" in e["affordances"] or "container" in e["affordances"])
    ]
    if prefer_containers:
        stable = [e for e in candidates if "container" in e["affordances"]]
        if stable:
            candidates = stable
    p = _project_to_front_camera(position)
    for e in candidates:
        q = _project_to_front_camera(e["state"]["position"])
        d = float(np.linalg.norm(p - q))
        if d < best_d:
            best, best_d = e, d
    return best


def _project_to_front_camera(position: np.ndarray) -> np.ndarray:
    """世界点投到冻结前置相机的归一化画面坐标（右、上为正）。"""
    from lingxi.simulation.desk_scene import FRONT_CAMERA_EYE, FRONT_CAMERA_TARGET

    eye = np.asarray(FRONT_CAMERA_EYE, dtype=np.float64)
    target = np.asarray(FRONT_CAMERA_TARGET, dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    delta = np.asarray(position, dtype=np.float64)[:3] - eye
    depth = float(delta @ forward)
    if depth <= 1e-6:
        return np.array([float(delta @ right), float(delta @ up)])
    return np.array([float(delta @ right) / depth, float(delta @ up) / depth])


# 世界系 XY：候选落在容器锚点附近 → 话术「XX本身」（YOLOE 常误检黄盒本体）
CONTAINER_SELF_XY_M = 0.12


def relative_phrase(position: np.ndarray, snapshot: list[dict],
                    exclude_ids: Optional[set[str]] = None,
                    *, prefer_containers: bool = False) -> str:
    """生成主相机画面中的「XX左/右/上/下方」短语；贴容器则「XX本身」。"""
    anchor = nearest_anchor(
        position, snapshot, exclude_ids=exclude_ids,
        prefer_containers=prefer_containers)
    if anchor is None:
        return "桌上某个位置"
    name = describe(anchor["id"])
    # 优先识别「就是容器本体」：避免「黄盒右边」指的其实是黄盒自己
    if "container" in (anchor.get("affordances") or ()):
        p_xy = np.asarray(position, dtype=np.float64)[:2]
        a_xy = np.asarray(anchor["state"]["position"], dtype=np.float64)[:2]
        if float(np.linalg.norm(p_xy - a_xy)) < CONTAINER_SELF_XY_M:
            return f"{name}本身"
    p = _project_to_front_camera(position)
    a = _project_to_front_camera(anchor["state"]["position"])
    du, dv = float(p[0] - a[0]), float(p[1] - a[1])
    if abs(du) < 0.04 and abs(dv) < 0.04:
        return f"{name}旁边"
    if abs(du) >= abs(dv):
        side = "右边" if du > 0 else "左边"
    else:
        side = "上方" if dv > 0 else "下方"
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
        return f"明白，{object_desc}是{correct_label}。要记住它吗？"
    return f"我认错了。{object_desc}应该叫什么？"
