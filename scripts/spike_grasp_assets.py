"""逐个试抓：桌面闭集+魔方客座；流水线候选件 5 连抓入盒。"""

from __future__ import annotations

import json
import os

import numpy as np
import sapien

os.environ.setdefault("LINGXI_PERCEPTION", "groundtruth")

from mani_skill import ASSET_DIR
from mani_skill.utils.building.actors.ycb import get_ycb_builder

from lingxi.scene.registry import build_scene
from lingxi.simulation.conveyor_scene import (
    BELT_TOP_Z,
    BELT_X_CENTER,
    STATION_Y,
)
from lingxi.skills.core import pick, place_in

CONVEYOR_CANDIDATES = [
    ("038_padlock", "padlock"),
    ("061_foam_brick", "foam_brick"),
    ("010_potted_meat_can", "can"),
    ("050_medium_clamp", "clamp"),
]
WRENCH_YCB = ("042_adjustable_wrench", "wrench")
N_TRIALS = 5


def try_desk():
    print("=== desk grasp spike ===")
    _, env, session = build_scene("desk", seed=0, guest_object=True)
    session.capture_every = 10**9
    session.settle(40)
    ids = [
        "gelatin_box_01", "banana_01", "apple_01",
        "baseball_01", "cup_01", "rubiks_01",
    ]
    results = {}
    for oid in ids:
        if oid not in env.unwrapped.objects:
            results[oid] = "MISSING"
            continue
        session.settle(20)
        r = pick(session, oid)
        if not r.success:
            results[oid] = f"pick_fail: {r.message}"
            print(f"  {oid}: {results[oid]}")
            continue
        r2 = place_in(session, oid, "left_bin_01")
        results[oid] = "OK" if r2.success else f"place_fail: {r2.message}"
        print(f"  {oid}: {results[oid]}")
        session.open_gripper()
        session.settle(30)
    env.close()
    return results


def _ycb_z(base, ycb_id: str) -> float:
    db = json.load(open(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json"))
    z0 = -db[ycb_id]["bbox"]["min"][2] * db[ycb_id].get("scales", [1.0])[0]
    return z0 + BELT_TOP_Z + 0.002


def _run_belt_trials(session, base, oid: str, z: float, target_bin: str) -> list[str]:
    results: list[str] = []
    for i in range(N_TRIALS):
        x = BELT_X_CENTER + 0.012 * (i % 3 - 1)
        yaw = np.pi / 2 + float(np.random.uniform(-0.15, 0.15))
        q = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
        base.objects[oid].set_pose(
            sapien.Pose(p=[x, STATION_Y, z], q=q))
        session.settle(25)
        r = pick(session, oid)
        if not r.success:
            results.append(f"t{i + 1}: pick_fail {r.message}")
            session.open_gripper()
            session.settle(15)
            continue
        r2 = place_in(session, oid, target_bin)
        ok = r2.success
        results.append(f"t{i + 1}: {'OK' if ok else f'place_fail {r2.message}'}")
        session.open_gripper()
        session.settle(30)
    return results


def spike_ycb_candidate(env, session, ycb_id: str, label: str) -> tuple[bool, list[str]]:
    """从皮带工位抓起→横移→入大料盒，连续 N_TRIALS 次（复用已开环境）。"""
    import lingxi.skills.core as skills_core

    base = env.unwrapped
    z = _ycb_z(base, ycb_id)
    name = f"spike_{label}"
    if name in base.objects:
        base.scene.remove_actor(base.objects[name])
    actor = get_ycb_builder(base.scene, id=ycb_id).build(name=name)
    base.objects[name] = actor
    if name not in skills_core.PICKABLE_IDS:
        skills_core.PICKABLE_IDS = list(skills_core.PICKABLE_IDS) + [name]
    results = _run_belt_trials(session, base, name, z, "good_bin_01")
    passed = len(results) == N_TRIALS and all(r.endswith("OK") for r in results)
    return passed, results


def spike_wrench(env, session) -> tuple[bool, list[str]]:
    base = env.unwrapped
    oid = "part_wrench_01"
    z = base._part_z[oid]
    results = _run_belt_trials(session, base, oid, z, "defect_bin_01")
    passed = len(results) == N_TRIALS and all(r.endswith("OK") for r in results)
    return passed, results


def try_conveyor_candidates():
    print(f"=== conveyor grasp spike ({N_TRIALS} consecutive each) ===")
    _, env, session = build_scene("conveyor", seed=0, guest_object=True)
    session.capture_every = 10**9
    session.settle(30)
    summary = {}
    qualified: list[tuple[str, str]] = []
    for ycb_id, label in CONVEYOR_CANDIDATES:
        print(f"\n--- {ycb_id} ({label}) ---")
        passed, results = spike_ycb_candidate(env, session, ycb_id, label)
        summary[label] = {"passed": passed, "trials": results}
        for r in results:
            print(f"  {r}")
        print(f"  => {'PASS' if passed else 'FAIL'}")
        if passed:
            qualified.append((ycb_id, label))
    print("\n--- clamp (guest candidate) ---")
    import lingxi.skills.core as skills_core
    base = env.unwrapped
    oid = "part_clamp_01"
    if oid not in base.objects:
        # guest 未加载时临时构建
        actor = get_ycb_builder(base.scene, id="050_medium_clamp").build(name=oid)
        base.objects[oid] = actor
        if oid not in skills_core.PICKABLE_IDS:
            skills_core.PICKABLE_IDS = list(skills_core.PICKABLE_IDS) + [oid]
    z = base._part_z.get(oid) or _ycb_z(base, "050_medium_clamp")
    c_pass, c_results = _run_belt_trials(session, base, oid, z, "defect_bin_01")
    for r in c_results:
        print(f"  {r}")
    print(f"  => {'PASS' if c_pass else 'FAIL'}")
    summary["clamp_guest"] = {"passed": c_pass, "trials": c_results}
    summary["_qualified"] = qualified[:2]
    summary["_clamp_ok"] = c_pass
    env.close()
    return summary


if __name__ == "__main__":
    d = try_desk()
    c = try_conveyor_candidates()
    print("\nSUMMARY desk", d)
    print("SUMMARY conveyor qualified (top 2):", c.get("_qualified"))
    print("SUMMARY clamp guest:", "OK" if c.get("_clamp_ok") else "FAIL")
