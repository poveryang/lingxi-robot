"""PACKAGE 质检循环运行时模块（编排器与脚本共用）。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import sapien

from lingxi.perception.enrollment import _hand_to_tcp, _ik_to_lookat, capture_hand_rgb
from lingxi.perception.package_photo import default_roi_rect, save_package_photo
from lingxi.scene.catalog import PACKAGE_IDS, is_ng
from lingxi.scene.package_trace import build_trace_row, summarize_trace_rows, trace_id_for_object
from lingxi.simulation.package_scene import (
    INSPECT_PLATFORM_HALF_SIZE,
    INSPECT_PLATFORM_TOP_Z,
    INSPECT_PLATFORM_XY,
    NG_BIN_ID,
    OK_BIN_ID,
)
from lingxi.skills.base import SkillErrorCode
from lingxi.skills.core import CARRY_Z, pick, place_in

INSPECT_XY = INSPECT_PLATFORM_XY
INSPECT_RELEASE_Z = INSPECT_PLATFORM_TOP_Z + 0.072
INSPECT_CAMERA_EYE_Z = INSPECT_PLATFORM_TOP_Z + 0.165
INSPECT_CAMERA_TARGET_Z = INSPECT_PLATFORM_TOP_Z + 0.022

DEFAULT_PROCESS = {
    "staging": None,
    "each": True,
    "inspect": "photo",
    "route": {"ng": NG_BIN_ID, "default": OK_BIN_ID},
}


def normalize_package_process(process: Optional[dict]) -> dict:
    """归一化结构化工序意图。"""
    cfg = {
        "staging": DEFAULT_PROCESS["staging"],
        "each": DEFAULT_PROCESS["each"],
        "inspect": DEFAULT_PROCESS["inspect"],
        "route": dict(DEFAULT_PROCESS["route"]),
    }
    if not process:
        return cfg
    staging = process.get("staging", cfg["staging"])
    if staging not in (None, "inspect_platform_01"):
        raise ValueError(f"不支持的中转位: {staging}")
    inspect = process.get("inspect", cfg["inspect"])
    if inspect not in ("photo", "none"):
        raise ValueError(f"不支持的质检动作: {inspect}")
    route = process.get("route", {}) or {}
    route_ng = str(route.get("ng", cfg["route"]["ng"]))
    route_default = str(route.get("default", cfg["route"]["default"]))
    cfg["staging"] = staging
    cfg["each"] = bool(process.get("each", cfg["each"]))
    cfg["inspect"] = inspect
    cfg["route"] = {"ng": route_ng, "default": route_default}
    return cfg


def _result_dict(res) -> dict:
    return {
        "success": bool(res.success),
        "phase": res.phase,
        "message": res.message,
        "error_code": str(getattr(res, "error_code", None)),
    }


def _fail(phase: str, message: str, error_code: str | None = None) -> dict:
    return {
        "success": False,
        "phase": phase,
        "message": message,
        "error_code": error_code,
    }


def _ok(phase: str, message: str, **extra) -> dict:
    out = {"success": True, "phase": phase, "message": message, "error_code": None}
    out.update(extra)
    return out


def _is_cancelled_result(res) -> bool:
    return getattr(res, "error_code", None) == SkillErrorCode.CANCELLED


def _place_on_platform_at(session, object_id: str, xy: tuple[float, float]) -> dict:
    if not session.world.is_grasped(object_id):
        return _fail("pre_check", f"夹爪当前未持有 {object_id}")
    tcp_q = session.base_env.agent.tcp.pose.sp.q
    over_pose = sapien.Pose([xy[0], xy[1], CARRY_Z], tcp_q)
    if not session.move_to_pose(over_pose):
        return _fail("move_over", "无法规划到检视位上方", "SkillErrorCode.PLAN_FAILED")
    if not session.world.is_grasped(object_id):
        return _fail("move_over", "移动到检视位上方时掉落", "SkillErrorCode.OBJECT_DROPPED")
    release_pose = sapien.Pose([xy[0], xy[1], INSPECT_RELEASE_Z], tcp_q)
    if not session.move_to_pose(release_pose):
        return _fail("descend", "检视位下降段规划失败", "SkillErrorCode.PLAN_FAILED")
    session.open_gripper()
    session.move_to_pose(over_pose)
    session.settle(15)
    pos = np.asarray(session.world.positions()[object_id], dtype=float)
    if session.world.containment(object_id) is not None or session.world.is_grasped(object_id):
        return _fail("post_check", "成品盒未稳定放在检视平台", "SkillErrorCode.VERIFY_FAILED")
    dx = float(pos[0] - xy[0])
    dy = float(pos[1] - xy[1])
    hx, hy, _ = INSPECT_PLATFORM_HALF_SIZE
    if abs(dx) > (hx - 0.01) or abs(dy) > (hy - 0.01):
        return _fail("post_check", "成品盒未落在检视平台有效区域", "SkillErrorCode.VERIFY_FAILED")
    if float(pos[2]) < (INSPECT_PLATFORM_TOP_Z + 0.015):
        return _fail("post_check", "成品盒高度异常，疑似未稳放到平台", "SkillErrorCode.VERIFY_FAILED")
    return _ok(
        "done",
        "已放到检视平台",
        final_xy=[float(pos[0]), float(pos[1])],
        final_z=float(pos[2]),
    )


def _move_hand_camera_to_inspect(session, t_hand_tcp, xy: tuple[float, float]) -> dict:
    eye = np.array([xy[0], xy[1], INSPECT_CAMERA_EYE_Z], dtype=np.float64)
    tgt = np.array([xy[0], xy[1], INSPECT_CAMERA_TARGET_Z], dtype=np.float64)
    if not _ik_to_lookat(session, eye, tgt, t_hand_tcp):
        return _fail("move_hand_camera", "腕相机俯视位姿 IK 失败", "SkillErrorCode.PLAN_FAILED")
    session.settle(4)
    session.capture_frame()
    return _ok("done", "已移动到腕相机俯视位姿")


def run_package_qc_cycle(
    session,
    *,
    photo_dir: Path | str,
    process: Optional[dict] = None,
    package_ids: Sequence[str] = PACKAGE_IDS,
    trace_append: Optional[Callable[[dict], None]] = None,
    stop_check: Optional[Callable[[], None]] = None,
) -> dict:
    """执行整套 package 质检循环，并在逐件完成后实时回调 trace_append。"""
    cfg = normalize_package_process(process)
    photo_dir = Path(photo_dir)
    photo_dir.mkdir(parents=True, exist_ok=True)
    base = session.env.unwrapped
    hand_camera_mounted = "hand_camera" in base.scene.sensors
    t_hand_tcp = _hand_to_tcp(base)

    rows: list[dict] = []
    trace_records: list[dict] = []
    saved_photo_paths: list[str] = []
    roi_xyxy: tuple[int, int, int, int] | None = None
    cancelled = False
    ordered_ids = list(package_ids)
    if not cfg["each"]:
        ordered_ids = ordered_ids[:1]

    for oid in ordered_ids:
        if stop_check is not None:
            stop_check()
        released_before = False
        if session.world.grasped_id() is not None:
            session.open_gripper()
            session.settle(8)
            released_before = True

        ng_flag = bool(is_ng(oid))
        target_id = cfg["route"]["ng"] if ng_flag else cfg["route"]["default"]
        row = {
            "object_id": oid,
            "id": trace_id_for_object(oid),
            "is_ng": ng_flag,
            "target_bin": target_id,
            "cleanup_release_before_pick": released_before,
            "steps": {},
            "photo_path": None,
            "success": False,
        }

        pick_res = pick(session, oid)
        row["steps"]["pick_from_cluster"] = _result_dict(pick_res)
        if _is_cancelled_result(pick_res):
            cancelled = True
            break

        using_platform = cfg["staging"] == "inspect_platform_01"
        if pick_res.success and using_platform:
            row["steps"]["place_to_inspect"] = _place_on_platform_at(session, oid, INSPECT_XY)
        elif pick_res.success:
            row["steps"]["place_to_inspect"] = _ok(
                "skipped", "未配置中转位，保持手持路径"
            )
        else:
            row["steps"]["place_to_inspect"] = _fail("skipped", "pick 失败，未执行中转步骤")

        image_rgb = None
        if cfg["inspect"] == "none":
            row["steps"]["move_hand_camera"] = _ok(
                "skipped", "已配置为不拍照，跳过腕相机移动"
            )
            row["steps"]["capture_hand_rgb"] = _ok(
                "skipped", "已配置为不拍照，跳过腕拍"
            )
            row["steps"]["save_photo"] = _ok("skipped", "已配置为不拍照，未保存照片")
        else:
            if not pick_res.success:
                row["steps"]["move_hand_camera"] = _fail(
                    "skipped", "抓取失败，未执行拍照步骤"
                )
            elif using_platform:
                if row["steps"]["place_to_inspect"]["success"]:
                    row["steps"]["move_hand_camera"] = _move_hand_camera_to_inspect(
                        session, t_hand_tcp, INSPECT_XY
                    )
                else:
                    row["steps"]["move_hand_camera"] = _fail(
                        "skipped", "平台中转失败，未执行腕相机俯视移动"
                    )
            else:
                row["steps"]["move_hand_camera"] = _ok(
                    "skipped", "无中转位，保持手持就地拍照"
                )
            if row["steps"]["move_hand_camera"]["success"]:
                image_rgb = capture_hand_rgb(session.env, "hand_camera")
                if image_rgb is None:
                    row["steps"]["capture_hand_rgb"] = _fail(
                        "capture", "capture_hand_rgb 返回 None", "no_hand_camera_frame"
                    )
                else:
                    row["steps"]["capture_hand_rgb"] = _ok(
                        "done",
                        "腕拍成功",
                        image_shape=[int(v) for v in image_rgb.shape],
                    )
            else:
                row["steps"]["capture_hand_rgb"] = _fail("skipped", "相机位失败，未执行腕拍")

            if image_rgb is not None:
                if roi_xyxy is None:
                    roi_xyxy = default_roi_rect(image_rgb.shape)
                path = save_package_photo(
                    image_rgb,
                    photo_dir,
                    oid,
                    is_ng=ng_flag,
                    roi_xyxy=roi_xyxy,
                )
                row["photo_path"] = str(path)
                row["steps"]["save_photo"] = _ok(
                    "done",
                    "照片已保存",
                    path=str(path),
                    ng_overlay=bool(ng_flag),
                    roi_xyxy=[int(v) for v in roi_xyxy],
                )
                saved_photo_paths.append(str(path))
            else:
                row["steps"]["save_photo"] = _fail("skipped", "无有效腕拍图，未保存")

        if using_platform:
            if row["steps"]["place_to_inspect"]["success"]:
                pick_back = pick(session, oid)
                row["steps"]["pick_from_inspect"] = _result_dict(pick_back)
                if _is_cancelled_result(pick_back):
                    cancelled = True
                    break
            else:
                row["steps"]["pick_from_inspect"] = _fail(
                    "skipped", "中转失败，未执行平台位回抓"
                )
        else:
            if pick_res.success:
                row["steps"]["pick_from_inspect"] = _ok(
                    "skipped", "无中转位，沿用初次抓取结果"
                )
            else:
                row["steps"]["pick_from_inspect"] = _fail(
                    "skipped", "首抓失败，无法进入路由放置"
                )

        if row["steps"]["pick_from_inspect"]["success"]:
            place_res = place_in(session, oid, target_id)
            row["steps"]["place_in_route"] = _result_dict(place_res)
            if _is_cancelled_result(place_res):
                cancelled = True
                break
        else:
            row["steps"]["place_in_route"] = _fail(
                "skipped", "未持有目标，未执行路由放盒"
            )

        if session.world.grasped_id() is not None:
            session.open_gripper()
            session.settle(8)

        row["success"] = all(
            row["steps"][k]["success"]
            for k in (
                "pick_from_cluster",
                "place_to_inspect",
                "move_hand_camera",
                "capture_hand_rgb",
                "save_photo",
                "pick_from_inspect",
                "place_in_route",
            )
        )
        row["trace_row"] = build_trace_row(
            object_id=oid,
            is_ng=ng_flag,
            routed_bin=target_id,
            photo_path=row["photo_path"],
        )
        rows.append(row)
        trace_records.append(dict(row["trace_row"]))
        if trace_append is not None:
            trace_append(dict(row["trace_row"]))

    trace_summary = summarize_trace_rows(trace_records)
    ng_rows = [r for r in rows if r["is_ng"]]
    ok_rows = [r for r in rows if not r["is_ng"]]
    summary = {
        "n_total": len(rows),
        "n_ok_route_objects": len(ok_rows),
        "n_ng_route_objects": len(ng_rows),
        "ok_bin_success": (
            f"{sum(1 for r in ok_rows if r['steps']['place_in_route']['success'])}/{len(ok_rows)}"
        ),
        "ng_bin_success": (
            f"{sum(1 for r in ng_rows if r['steps']['place_in_route']['success'])}/{len(ng_rows)}"
        ),
        "all_steps_success": all(r["success"] for r in rows),
        "ng_object_ids": [r["object_id"] for r in ng_rows],
        "ok_count": int(trace_summary["ok_count"]),
        "ng_count": int(trace_summary["ng_count"]),
    }
    return {
        "boxes": rows,
        "trace_records": trace_records,
        "trace_summary": trace_summary,
        "summary": summary,
        "photo_count": len(saved_photo_paths),
        "saved_photo_paths": saved_photo_paths,
        "roi_xyxy": ([int(v) for v in roi_xyxy] if roi_xyxy is not None else None),
        "hand_camera_mounted": hand_camera_mounted,
        "hand_camera_check": {
            "mounted": bool(hand_camera_mounted),
            "sensors": sorted(base.scene.sensors.keys()),
        },
        "cancelled": cancelled,
        "process": cfg,
    }
