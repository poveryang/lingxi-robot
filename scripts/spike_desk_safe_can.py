#!/usr/bin/env python
"""桌面安全重罐头 spike（隔离 harness，不改生产目录/质量）。

优先 005_tomato_soup_can；坐标替换 max_reachable 的 drill[-0.13,-0.19]，
plate[0.05,0]、bins y±0.45。每条路各 5 次：pick→place_in / pick→place_on。
严禁 set_mass；half-height 与临时 pickable/stackable 仅限本脚本。

  CUDA_VISIBLE_DEVICES=2 uv run python scripts/spike_desk_safe_can.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import sapien

os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

from mani_skill import ASSET_DIR
from mani_skill.utils.building.actors.ycb import get_ycb_builder

from lingxi.scene.registry import build_scene
from lingxi.skills.core import pick, place_in, place_on

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts/logs/desk-safe-can"
PARK = (3.0, 3.0, 0.05)
N_TRIALS = 5
PANDA_OPENING_M = 0.080  # ~80mm 开口，几何淘汰阈值

# max_reachable 临时布局（drill 位 → can）
CAN_XY = (-0.13, -0.19)
PLATE_XY = (0.05, 0.0)
BIN_LAYOUT = {
    "left_bin_01": (-0.02, -0.45),
    "right_bin_01": (-0.02, 0.45),
}
PLACE_BIN = "left_bin_01"

CANDIDATES = [
    ("005_tomato_soup_can", "tomato"),
    ("010_potted_meat_can", "potted"),
    ("002_master_chef_can", "master"),
]
PLATE_YCB = "029_plate"
CAN_OID = "safe_can_01"
PLATE_OID = "plate_01"


def _log(fp, msg: str):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fp:
        fp.write(line + "\n")
        fp.flush()


def _ycb_info(ycb_id: str) -> dict:
    db = json.loads((ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json").read_text())
    e = db[ycb_id]
    scale = float(e.get("scales", [1.0])[0])
    raw_min = np.asarray(e["bbox"]["min"], dtype=np.float64)
    raw_max = np.asarray(e["bbox"]["max"], dtype=np.float64)
    bmin, bmax = raw_min * scale, raw_max * scale
    return {
        "ycb_id": ycb_id,
        "scale": scale,
        "bbox_min_scaled": bmin.tolist(),
        "bbox_max_scaled": bmax.tolist(),
        "half_xyz_m": ((bmax - bmin) / 2.0).tolist(),
        "full_width_xy_mm": [
            float((bmax[0] - bmin[0]) * 1000),
            float((bmax[1] - bmin[1]) * 1000),
        ],
        "full_width_xy_mm_unscaled": [
            float((raw_max[0] - raw_min[0]) * 1000),
            float((raw_max[1] - raw_min[1]) * 1000),
        ],
        "diameter_xy_max_m": float(max(bmax[0] - bmin[0], bmax[1] - bmin[1])),
        "diameter_xy_max_m_unscaled": float(
            max(raw_max[0] - raw_min[0], raw_max[1] - raw_min[1])),
        "half_height_m": float((bmax[2] - bmin[2]) / 2.0),
        "z0_on_table": float(-bmin[2] + 0.002),
    }


def _read_mass(actor) -> dict:
    out = {"actor_mass": None, "physx_component_mass": None,
           "physx_inertia": None, "notes": []}
    for attr in ("mass", "get_mass"):
        try:
            v = getattr(actor, attr)
            v = v() if callable(v) else v
            if v is not None:
                out["actor_mass"] = float(np.asarray(v).reshape(-1)[0])
                break
        except Exception as e:  # noqa: BLE001
            out["notes"].append(f"actor.{attr}:{e!r}")
    # ManiSkill / sapien3 PhysX 组件
    comps = []
    for getter in ("get_components", "components", "_components"):
        try:
            c = getattr(actor, getter)
            c = c() if callable(c) else c
            if c is not None:
                comps = list(c)
                break
        except Exception:  # noqa: BLE001
            continue
    for c in comps:
        try:
            if hasattr(c, "mass"):
                m = c.mass
                m = m() if callable(m) else m
                out["physx_component_mass"] = float(np.asarray(m).reshape(-1)[0])
            if hasattr(c, "inertia"):
                iner = c.inertia
                iner = iner() if callable(iner) else iner
                out["physx_inertia"] = np.asarray(iner).astype(float).reshape(-1).tolist()
            if out["physx_component_mass"] is not None:
                break
        except Exception as e:  # noqa: BLE001
            out["notes"].append(f"comp:{type(c).__name__}:{e!r}")
    # ManiSkill Actor 是 batched wrapper；真实 SAPIEN PhysX component 在 _objs 下。
    if out["physx_component_mass"] is None:
        for entity in list(getattr(actor, "_objs", ())):
            for c in list(getattr(entity, "components", ())):
                try:
                    if not hasattr(c, "mass"):
                        continue
                    out["physx_component_mass"] = float(c.mass)
                    if hasattr(c, "inertia"):
                        out["physx_inertia"] = np.asarray(
                            c.inertia, dtype=float).reshape(-1).tolist()
                    break
                except Exception as e:  # noqa: BLE001
                    out["notes"].append(
                        f"wrapped_comp:{type(c).__name__}:{e!r}")
            if out["physx_component_mass"] is not None:
                break
    return out


def _geom_eliminate(info: dict, label: str) -> dict:
    """按 get_ycb_builder 实际应用缩放后的尺寸做开口门。

    圆形罐用 max(xy)；长方罐(potted)用短边（可定向入爪）。
    """
    hx, hy = info["half_xyz_m"][0], info["half_xyz_m"][1]
    if label == "potted":
        d = float(2.0 * min(hx, hy))
    else:
        d = float(info["diameter_xy_max_m"])
    hard = True
    eliminated = bool(d > PANDA_OPENING_M + 1e-6)
    return {
        "diameter_m": d,
        "diameter_scaled_m": float(info["diameter_xy_max_m"]),
        "full_width_xy_mm": info["full_width_xy_mm"],
        "full_width_xy_mm_unscaled": info["full_width_xy_mm_unscaled"],
        "panda_opening_m": PANDA_OPENING_M,
        "hard_gate": hard,
        "eliminated": eliminated,
        "reason": (
            f"diameter {d*1000:.1f}mm > opening {PANDA_OPENING_M*1000:.0f}mm"
            if eliminated else None
        ),
    }


def _temp_register(can_half_h: float, plate_half_h: float) -> dict:
    """仅 harness：pickable / plate stackable / half_height。不改质量。"""
    import lingxi.scene.catalog as catalog
    import lingxi.scene.world_model as wm
    import lingxi.skills.core as sk
    import lingxi.simulation.desk_scene as desk

    backups = {}

    # catalog / desk OBJECT_META
    for store_name, store in (
        ("DESK_OBJECTS", catalog.DESK_OBJECTS),
        ("OBJECT_META", catalog.OBJECT_META),
        ("desk_OBJECT_META", desk.OBJECT_META),
    ):
        backups[store_name] = {
            CAN_OID: dict(store[CAN_OID]) if CAN_OID in store else None,
            PLATE_OID: dict(store[PLATE_OID]) if PLATE_OID in store else None,
        }
    catalog.DESK_OBJECTS[CAN_OID] = dict(
        category="can", color="red", shape="cylinder",
        affordances=["pickable"], weight="medium", harness_temp=True)
    catalog.DESK_OBJECTS[PLATE_OID] = dict(
        category="plate", color=None, shape="plate",
        affordances=["stackable"], weight="light", harness_temp=True)
    catalog.OBJECT_META[CAN_OID] = catalog.DESK_OBJECTS[CAN_OID]
    catalog.OBJECT_META[PLATE_OID] = catalog.DESK_OBJECTS[PLATE_OID]
    desk.OBJECT_META[CAN_OID] = catalog.DESK_OBJECTS[CAN_OID]
    desk.OBJECT_META[PLATE_OID] = catalog.DESK_OBJECTS[PLATE_OID]

    for mod in (wm, sk):
        bag = list(getattr(mod, "PICKABLE_IDS"))
        backups[f"PICKABLE_{mod.__name__}"] = list(bag)
        if CAN_OID not in bag:
            setattr(mod, "PICKABLE_IDS", bag + [CAN_OID])

    # half_height monkeypatch（基于 YCB bbox，不碰 mass）
    orig_hh = wm.half_height
    backups["half_height"] = orig_hh

    def hh(oid: str) -> float:
        if oid == CAN_OID:
            return float(can_half_h)
        if oid == PLATE_OID:
            return float(plate_half_h)
        return orig_hh(oid)

    wm.half_height = hh
    return backups


def _restore_register(backups: dict) -> None:
    import lingxi.scene.catalog as catalog
    import lingxi.scene.world_model as wm
    import lingxi.skills.core as sk
    import lingxi.simulation.desk_scene as desk

    for store, key in (
        (catalog.DESK_OBJECTS, "DESK_OBJECTS"),
        (catalog.OBJECT_META, "OBJECT_META"),
        (desk.OBJECT_META, "desk_OBJECT_META"),
    ):
        snap = backups.get(key, {})
        for oid, prev in snap.items():
            if prev is None:
                store.pop(oid, None)
            else:
                store[oid] = prev
    for mod, k in ((wm, "PICKABLE_lingxi.scene.world_model"),
                   (sk, "PICKABLE_lingxi.skills.core")):
        if k in backups:
            setattr(mod, "PICKABLE_IDS", backups[k])
    if "half_height" in backups:
        wm.half_height = backups["half_height"]


def _ensure_actor(base, oid: str, ycb_id: str, z: float):
    if oid in base.objects:
        return base.objects[oid]
    builder = get_ycb_builder(base.scene, id=ycb_id)
    builder.set_initial_pose(sapien.Pose(p=[PARK[0], PARK[1], z]))
    actor = builder.build(name=oid)
    base.objects[oid] = actor
    if not hasattr(base, "_ycb_z"):
        base._ycb_z = {}
    base._ycb_z[oid] = z
    return actor


def _park_all_except(base, keep: set[str]) -> list[str]:
    parked = []
    for oid, actor in list(base.objects.items()):
        if oid in keep:
            continue
        if not hasattr(actor, "set_pose"):
            continue
        z = float(getattr(base, "_ycb_z", {}).get(oid, PARK[2]))
        actor.set_pose(sapien.Pose(p=[PARK[0], PARK[1], z]))
        parked.append(oid)
    return parked


def _apply_empty_layout(session, can_z: float, plate_z: float) -> dict:
    """fresh/reset empty layout：候选位姿 + 空盒（无关物体全部 park）。"""
    base = session.base_env
    keep = {CAN_OID, PLATE_OID, *BIN_LAYOUT}
    parked = _park_all_except(base, keep)
    for bid, xy in BIN_LAYOUT.items():
        base.objects[bid].set_pose(sapien.Pose(p=[xy[0], xy[1], 0.0]))
    base.objects[PLATE_OID].set_pose(
        sapien.Pose(p=[PLATE_XY[0], PLATE_XY[1], plate_z]))
    base.objects[CAN_OID].set_pose(
        sapien.Pose(p=[CAN_XY[0], CAN_XY[1], can_z],
                    q=[math.cos(0), 0, 0, math.sin(0)]))
    session.open_gripper()
    session.settle(20)
    return {
        "isolation": "layout_reset_empty_bin",
        "can_xy": list(CAN_XY),
        "plate_xy": list(PLATE_XY),
        "bins": BIN_LAYOUT,
        "parked": parked,
    }


def _run_route(session, route: str, can_z: float, plate_z: float, logfp) -> dict:
    trials = []
    first_fail = None
    n_ok = 0
    for i in range(1, N_TRIALS + 1):
        layout = _apply_empty_layout(session, can_z, plate_z)
        actor = session.base_env.objects[CAN_OID]
        mass = _read_mass(actor)
        row = {
            "trial": i,
            "route": route,
            "layout": layout,
            "actor_mass": mass.get("actor_mass"),
            "physx_component_mass": mass.get("physx_component_mass"),
            "physx_inertia": mass.get("physx_inertia"),
            "mass_notes": mass.get("notes"),
            "phases": [],
            "ok": False,
        }
        _log(logfp, f"  {route} t{i}: mass={mass.get('actor_mass')} "
             f"physx={mass.get('physx_component_mass')}")
        r = pick(session, CAN_OID)
        row["phases"].append({
            "phase": "pick", "success": r.success,
            "message": r.message, "skill_phase": r.phase,
            "error_code": str(getattr(r, "error_code", None)),
        })
        if not r.success:
            row["first_fail"] = {"phase": "pick", "message": r.message}
            if first_fail is None:
                first_fail = {"trial": i, **row["first_fail"]}
            trials.append(row)
            _log(logfp, f"  FAIL pick t{i}: {r.message}")
            session.open_gripper()
            session.settle(12)
            continue  # 不静默重跑同一 trial；记失败后继续下一 trial
        if route == "place_in":
            r2 = place_in(session, CAN_OID, PLACE_BIN)
        else:
            r2 = place_on(session, CAN_OID, PLATE_OID)
        row["phases"].append({
            "phase": route, "success": r2.success,
            "message": r2.message, "skill_phase": r2.phase,
            "error_code": str(getattr(r2, "error_code", None)),
        })
        # 无论技能判定成功与否都保留最终物理位姿，区分“真实掉落/倾倒”和
        # “盘子凹面导致 bbox 顶面验证模型不适用”。
        obj_pose = session.base_env.objects[CAN_OID].pose.sp
        obj_p = np.asarray(obj_pose.p, dtype=float)
        target_id = PLACE_BIN if route == "place_in" else PLATE_OID
        tgt_p = np.asarray(session.base_env.objects[target_id].pose.sp.p, dtype=float)
        row["final_pose"] = {
            "object_xyz": obj_p.tolist(),
            "object_q_wxyz": np.asarray(obj_pose.q, dtype=float).tolist(),
            "target_xyz": tgt_p.tolist(),
            "xy_offset_m": float(np.linalg.norm(obj_p[:2] - tgt_p[:2])),
            "object_grasped": bool(session.world.is_grasped(CAN_OID)),
        }
        if route == "place_on":
            row["final_pose"]["bbox_top_gap_m"] = float(
                (obj_p[2] - can_z + 0.002)
                - (tgt_p[2] + plate_z - 0.002)
            )
            # 029_plate 是凹盘：罐底会落到盘沿 bbox 顶面以下，通用 is_on_top
            # 的平顶 bbox 判定会误报。额外 settle 后按漂移、倾角和盘心位置判断
            # 真实物理稳定性，同时完整保留原 SkillResult。
            before = obj_p.copy()
            session.settle(30)
            after_pose = session.base_env.objects[CAN_OID].pose.sp
            after = np.asarray(after_pose.p, dtype=float)
            q = np.asarray(after_pose.q, dtype=float)
            z_axis_cos = float(np.clip(
                1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2), -1.0, 1.0))
            tilt_deg = float(np.degrees(np.arccos(z_axis_cos)))
            drift_m = float(np.linalg.norm(after - before))
            xy_after = float(np.linalg.norm(after[:2] - tgt_p[:2]))
            physical_ok = bool(
                not session.world.is_grasped(CAN_OID)
                and drift_m <= 0.002
                and tilt_deg <= 10.0
                and xy_after <= 0.04
                and after[2] > 0.0
            )
            row["physical_plate_stability"] = {
                "ok": physical_ok,
                "extra_settle_steps": 30,
                "xyz_after": after.tolist(),
                "drift_m": drift_m,
                "tilt_deg": tilt_deg,
                "xy_offset_after_m": xy_after,
                "criteria": {
                    "drift_le_m": 0.002,
                    "tilt_le_deg": 10.0,
                    "xy_offset_le_m": 0.04,
                    "not_grasped": True,
                },
                "generic_bbox_verifier_ok": bool(r2.success),
            }
            if physical_ok and not r2.success and r2.phase == "post_check":
                row["verifier_mismatch"] = "concave_plate_vs_flat_bbox_top"

        route_ok = bool(r2.success)
        if route == "place_on":
            route_ok = bool(row.get("physical_plate_stability", {}).get("ok"))
        if not route_ok:
            row["first_fail"] = {"phase": route, "message": r2.message}
            if first_fail is None:
                first_fail = {"trial": i, **row["first_fail"]}
            session.open_gripper()
            session.settle(15)
            _log(logfp, f"  FAIL {route} t{i}: {r2.message}")
        else:
            row["ok"] = True
            n_ok += 1
            suffix = (" (physical stable; bbox verifier mismatch)"
                      if route == "place_on" and not r2.success else "")
            _log(logfp, f"  OK {route} t{i}{suffix}")
        trials.append(row)
    return {
        "route": route,
        "n_trials": N_TRIALS,
        "n_ok": n_ok,
        "all_ok": n_ok == N_TRIALS,
        "first_fail": first_fail,
        "trials": trials,
        "note": "place_on 仅为危险可行性 spike；正常 planner 必须拒绝",
    }


def evaluate_can(ycb_id: str, label: str, logfp) -> dict:
    info = _ycb_info(ycb_id)
    geom = _geom_eliminate(info, label)
    report = {
        "ycb_id": ycb_id,
        "label": label,
        "ycb_geom": info,
        "geom_gate": geom,
        "passed": False,
    }
    _log(logfp, f"=== {label} {ycb_id} d_gate={geom['diameter_m']*1000:.1f}mm "
         f"xy_mm={info['full_width_xy_mm']} half_h={info['half_height_m']:.4f} "
         f"elim={geom['eliminated']} ===")
    if geom["eliminated"]:
        report["skipped"] = True
        report["first_fail"] = geom["reason"]
        _log(logfp, f"  GEOM_ELIMINATE: {geom['reason']}")
        return report

    plate_info = _ycb_info(PLATE_YCB)
    backups = _temp_register(info["half_height_m"], plate_info["half_height_m"])
    _, env, session = build_scene("desk", seed=42, guest_object=True)
    session.capture_every = 10**9
    base = env.unwrapped
    try:
        can_z = info["z0_on_table"]
        plate_z = plate_info["z0_on_table"]
        _ensure_actor(base, PLATE_OID, PLATE_YCB, plate_z)
        actor = _ensure_actor(base, CAN_OID, ycb_id, can_z)
        mass0 = _read_mass(actor)
        report["initial_mass"] = mass0
        _log(logfp, f"  initial mass actor={mass0.get('actor_mass')} "
             f"physx={mass0.get('physx_component_mass')}")
        # 严禁 set_mass —— 仅读取
        report["place_in"] = _run_route(
            session, "place_in", can_z, plate_z, logfp)
        report["place_on"] = _run_route(
            session, "place_on", can_z, plate_z, logfp)
        report["passed"] = (
            report["place_in"]["all_ok"] and report["place_on"]["all_ok"])
        if not report["passed"]:
            ff = (report["place_in"].get("first_fail")
                  or report["place_on"].get("first_fail"))
            report["first_fail"] = ff
        report["summary"] = {
            "place_in": f"{report['place_in']['n_ok']}/{N_TRIALS}",
            "place_on": f"{report['place_on']['n_ok']}/{N_TRIALS}",
            "passed": report["passed"],
            "mass_unchanged_policy": "no_set_mass",
        }
    except Exception as e:  # noqa: BLE001
        report["fatal"] = repr(e)
        report["traceback"] = traceback.format_exc()
        _log(logfp, f"  FATAL: {e!r}")
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass
        _restore_register(backups)
    return report


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = OUT_DIR / f"desk_safe_can_{ts}.log"
    json_path = OUT_DIR / f"desk_safe_can_{ts}.json"
    latest = OUT_DIR / "desk_safe_can.json"

    out = {
        "ts": ts,
        "policy": {
            "n_trials_per_route": N_TRIALS,
            "routes": ["place_in", "place_on"],
            "place_on_note": "危险可行性 spike；正常 planner 必须拒绝",
            "isolation": "fresh/reset empty layout per trial",
            "no_set_mass": True,
            "layout": {
                "can_xy": list(CAN_XY),
                "plate_xy": list(PLATE_XY),
                "bins": BIN_LAYOUT,
                "source": "desk_B_spread_max_reachable drill→can",
            },
        },
        "cans": {},
        "selected": None,
        "passed": False,
    }

    with open(log_path, "w", encoding="utf-8") as logfp:
        _log(logfp, "desk-safe-can spike start")
        # 先几何筛 master
        for ycb_id, label in CANDIDATES:
            info = _ycb_info(ycb_id)
            geom = _geom_eliminate(info, label)
            out["cans"][label] = {"ycb_geom": info, "geom_gate": geom}
            _log(logfp, f"geom {label}: d_gate={geom['diameter_m']*1000:.1f}mm "
                 f"xy_mm={info['full_width_xy_mm']} elim={geom['eliminated']}")

        # 三者均记录；最终在全部通过者中优先真实 PhysX 质量较大的罐头。
        order = ["tomato", "potted", "master"]
        for label in order:
            ycb_id = next(y for y, lab in CANDIDATES if lab == label)
            if out["cans"][label]["geom_gate"]["eliminated"]:
                out["cans"][label]["skipped"] = True
                out["cans"][label]["first_fail"] = (
                    out["cans"][label]["geom_gate"]["reason"])
                continue
            rep = evaluate_can(ycb_id, label, logfp)
            out["cans"][label] = rep
            if rep.get("passed"):
                _log(logfp, f"CANDIDATE_PASS {label}")
            else:
                _log(logfp, f"{label} FAIL retained; "
                     f"in={rep.get('summary', {}).get('place_in')} "
                     f"on={rep.get('summary', {}).get('place_on')}")

        passed = [
            (float(v.get("initial_mass", {}).get("actor_mass") or 0.0), label)
            for label, v in out["cans"].items() if v.get("passed")
        ]
        if passed:
            selected_mass, selected = max(passed)
            out["selected"] = selected
            out["passed"] = True
            _log(logfp, f"SELECTED {selected} PASS actual_mass={selected_mass}")

        out["log_path"] = str(log_path)
        out["json_path"] = str(json_path)
        _log(logfp, f"DONE passed={out['passed']} selected={out['selected']}")

    text = json.dumps(out, ensure_ascii=False, indent=2)
    json_path.write_text(text)
    latest.write_text(text)
    print("WROTE", json_path)
    print("WROTE", latest)
    print("WROTE", log_path)
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
