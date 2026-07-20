"""ConveyorLine-v1：工业流水线分拣场景（循环贯通版）。

产线形态：加长加宽皮带 + 工业台面；挂锁=缺陷件、泡棉块=合格件；
可选客座夹钳（O1 识别；扳手 spike 未过改选）；检测工位 y=0；缓速；RGBD 近距全视野；渲染斜俯第三人称。
"""

from __future__ import annotations

import json as _json
import math
from collections import deque

import numpy as np
import sapien
import torch

from mani_skill import ASSET_DIR
from mani_skill.agents.robots import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building.actors.ycb import get_ycb_builder
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose

from lingxi.scene.catalog import CONVEYOR_OBJECTS as OBJECT_META
from lingxi.simulation.desk_scene import COLOR_RGBA, DeskCollaborationEnv, _yaw_quat
from lingxi.simulation.layout_sampling import (
    poses_overlap,
    sample_non_overlapping_xy,
    ycb_xy_half_extents,
)

# ---------------- 布局常量（加长加宽；可达性：零件 x 仍靠近底座） ----------------
BELT_X_CENTER = 0.05         # 更靠近机械臂，长工具更易达
BELT_X_HALF = 0.20           # 带宽 0.40
BELT_Y_RANGE = (-1.45, 1.45)  # 通长约 2.9m
BELT_TOP_Z = 0.02
SPAWN_Y = -1.35
STATION_Y = 0.0
EXIT_Y = 1.35
QUEUE_GAP = 0.16             # 长工具留更大车距
LATERAL_SCATTER = 0.04       # 距底座更稳 ~0.70m
PARK_POS = (3.0, 3.0, 0.05)

COLLECT_Y_RANGE = (-0.9, 0.9)
COLLECT_X_MARGIN = 0.03
COLLECT_MIN_SEP = 0.03

PART_YCB = {
    **{f"part_padlock_{i:02d}": "038_padlock" for i in (1, 2, 3)},
    **{f"part_foam_brick_{i:02d}": "061_foam_brick" for i in (1, 2, 3)},
    "part_clamp_01": "050_medium_clamp",
}

# 料盒加大：内腔约 24×24cm、壁更高
BIN_INNER_HALF = 0.12
BIN_WALL_HALF_H = 0.045
BIN_LAYOUT = {
    "defect_bin_01": (-0.28, -0.48),
    "good_bin_01": (-0.28, 0.48),
}

SPAWN_ORDER = [
    "part_padlock_01", "part_foam_brick_01", "part_padlock_02",
    "part_foam_brick_02", "part_padlock_03", "part_foam_brick_03",
]
GUEST_SPAWN_ORDER = SPAWN_ORDER + ["part_clamp_01"]


@register_env("ConveyorLine-v1", max_episode_steps=1_000_000)
class ConveyorLineEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ("none", "sparse")
    agent: Panda
    GRASP_CLOSING_DIR = (1.0, 0.0, 0.0)

    def __init__(self, *args, robot_uids="panda", spawn_every: int = 200,
                 belt_step: float = 0.0009, dwell_steps: int = 2000,
                 recycle_steps: int = 2400, guest_object: bool = False,
                 collect_layout: bool = False, **kwargs):
        self.spawn_every = spawn_every
        self.belt_step = belt_step
        self.dwell_steps = dwell_steps
        self.recycle_steps = recycle_steps
        self.guest_object = guest_object
        self.collect_layout = collect_layout
        self._tick = 0
        order = GUEST_SPAWN_ORDER if guest_object else SPAWN_ORDER
        self._spawn_queue: deque[str] = deque(order)
        self._states: dict[str, dict] = {}
        self._spawn_events: deque[tuple[int, str]] = deque(maxlen=64)
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sensor_configs(self):
        # RGBD：近距覆盖皮带 y∈[-0.55,+0.55] + 工位 + 双料盒
        pose = sapien_utils.look_at(
            eye=[0.85, -0.60, 0.90], target=[0.0, 0.0, 0.05])
        return [CameraConfig("front_camera", pose, 640, 480, np.pi / 2.5, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        # 第三人称斜俯：机械臂全身 + 产线中段 + 双料盒
        pose = sapien_utils.look_at(
            eye=[0.72, -0.72, 0.66], target=[-0.06, 0.0, 0.07])
        return CameraConfig("render_camera", pose, 640, 480, np.pi / 3.0, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self)
        self.table_scene.build()
        from mani_skill.utils.building.ground import build_ground
        from lingxi.simulation.textures import ground_texture
        build_ground(self.scene, floor_width=40,
                     altitude=-self.table_scene.table_height + 0.001,
                     name="lingxi_floor", texture_file=ground_texture("concrete"),
                     texture_square_len=3, add_collision=False)
        self.objects: dict[str, object] = {}
        self._part_z: dict[str, float] = {}

        cy = (BELT_Y_RANGE[0] + BELT_Y_RANGE[1]) / 2
        half_len = (BELT_Y_RANGE[1] - BELT_Y_RANGE[0]) / 2

        # 工业台面：大块深灰板盖住木桌主视觉
        deck = self.scene.create_actor_builder()
        deck_mat = sapien.render.RenderMaterial(base_color=[0.5, 0.52, 0.55, 1.0])
        from lingxi.simulation.textures import ground_texture as _gt
        deck_mat.base_color_texture = sapien.render.RenderTexture2D(
            filename=_gt("brushed_metal"), mipmap_levels=2)
        deck.add_box_visual(
            half_size=[0.65, half_len + 0.15, 0.015], material=deck_mat)
        deck.set_initial_pose(sapien.Pose(p=[-0.12, cy, -0.005]))
        deck.build_static(name="industrial_deck")

        # 皮带本体
        builder = self.scene.create_actor_builder()
        belt_mat = sapien.render.RenderMaterial(base_color=[0.16, 0.16, 0.18, 1.0])
        belt_mat.base_color_texture = sapien.render.RenderTexture2D(
            filename=_gt("rubber_belt"), mipmap_levels=2)
        builder.add_box_collision(half_size=[BELT_X_HALF, half_len, BELT_TOP_Z / 2])
        builder.add_box_visual(
            half_size=[BELT_X_HALF, half_len, BELT_TOP_Z / 2], material=belt_mat)
        builder.set_initial_pose(sapien.Pose(p=[BELT_X_CENTER, cy, BELT_TOP_Z / 2]))
        self._belt = builder.build_static(name="belt")

        # 护栏 + 简易支架脚（视觉）
        rail_mat = sapien.render.RenderMaterial(base_color=[0.45, 0.47, 0.50, 1.0])
        for side in (-1.0, 1.0):
            rb = self.scene.create_actor_builder()
            rb.add_box_visual(half_size=[0.01, half_len, 0.018], material=rail_mat)
            rb.set_initial_pose(sapien.Pose(
                p=[BELT_X_CENTER + side * BELT_X_HALF, cy, BELT_TOP_Z + 0.018]))
            rb.build_static(name=f"belt_rail_{'l' if side < 0 else 'r'}")
        leg_mat = sapien.render.RenderMaterial(base_color=[0.35, 0.36, 0.38, 1.0])
        for y_leg in (BELT_Y_RANGE[0] + 0.2, 0.0, BELT_Y_RANGE[1] - 0.2):
            for side in (-1.0, 1.0):
                lb = self.scene.create_actor_builder()
                lb.add_box_visual(half_size=[0.02, 0.02, 0.08], material=leg_mat)
                lb.set_initial_pose(sapien.Pose(
                    p=[BELT_X_CENTER + side * (BELT_X_HALF + 0.03), y_leg, -0.08]))
                lb.build_static(name=f"belt_leg_{side}_{y_leg:.1f}")

        self._ycb_db = _json.load(open(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json"))
        active_parts = (GUEST_SPAWN_ORDER if self.guest_object else SPAWN_ORDER)
        for pid in active_parts:
            ycb_id = PART_YCB[pid]
            b = get_ycb_builder(self.scene, id=ycb_id)
            z0 = -self._ycb_db[ycb_id]["bbox"]["min"][2] * self._ycb_db[ycb_id].get("scales", [1.0])[0]
            self._part_z[pid] = z0 + BELT_TOP_Z + 0.002
            b.set_initial_pose(sapien.Pose(p=[*PARK_POS[:2], self._part_z[pid]]))
            self.objects[pid] = b.build(name=pid)

        for bin_id, xy in BIN_LAYOUT.items():
            self.objects[bin_id] = DeskCollaborationEnv._build_bin(
                self, bin_id, COLOR_RGBA[OBJECT_META[bin_id]["color"]], xy,
                inner_half=BIN_INNER_HALF, wall_half_h=BIN_WALL_HALF_H)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._tick = 0
            order = GUEST_SPAWN_ORDER if self.guest_object else SPAWN_ORDER
            self._spawn_queue = deque(order)
            self._states = {}
            self._spawn_events.clear()

            if self.collect_layout:
                rng = np.random.default_rng()
                for bi in range(b):
                    self._layout_collect_episode(rng)
                return

            for pid in order:
                xyz = torch.zeros((b, 3))
                xyz[:, 0] = PARK_POS[0]
                xyz[:, 1] = PARK_POS[1]
                xyz[:, 2] = self._part_z[pid]
                q = torch.tensor([[1.0, 0, 0, 0]]).repeat(b, 1)
                self.objects[pid].set_pose(Pose.create_from_pq(xyz, q))

    def _layout_collect_episode(self, rng: np.random.Generator) -> None:
        """采集专用：2~6 件闭集零件静置皮带，其余停驻 PARK。"""
        x_lo = BELT_X_CENTER - BELT_X_HALF + COLLECT_X_MARGIN
        x_hi = BELT_X_CENTER + BELT_X_HALF - COLLECT_X_MARGIN
        for _ in range(80):
            n = int(rng.integers(2, 7))
            chosen = list(rng.choice(SPAWN_ORDER, size=n, replace=False))
            half_ext = [
                ycb_xy_half_extents(
                    self._ycb_db[PART_YCB[pid]]["bbox"],
                    self._ycb_db[PART_YCB[pid]].get("scales", [1.0])[0],
                )
                for pid in chosen
            ]
            try:
                xys, yaws = sample_non_overlapping_xy(
                    n, rng, ((x_lo, x_hi), COLLECT_Y_RANGE), half_ext,
                    min_sep=COLLECT_MIN_SEP,
                )
            except RuntimeError:
                continue
            parked = [p for p in SPAWN_ORDER if p not in chosen]
            for pid in parked:
                self.objects[pid].set_pose(
                    sapien.Pose(p=[PARK_POS[0], PARK_POS[1], self._part_z[pid]]))
            for pid, xy, yaw in zip(chosen, xys, yaws):
                q = _yaw_quat(float(yaw))
                self.objects[pid].set_pose(
                    sapien.Pose(p=[float(xy[0]), float(xy[1]), self._part_z[pid]], q=q))
                self._states[pid] = {"phase": "dwell", "dwell_left": 10**9, "bin_since": None}
            return
        raise RuntimeError("collect_layout 无法在皮带上找到无交叠摆位")

    def collect_layout_overlap(self) -> bool:
        """settle 后检测皮带闭集件是否交叠。"""
        active = []
        half_ext = []
        yaws = []
        for pid in SPAWN_ORDER:
            st = self._states.get(pid)
            if not st or st.get("phase") != "dwell":
                continue
            p = self.objects[pid].pose.sp.p
            q = self.objects[pid].pose.sp.q
            yaw = 2.0 * math.atan2(float(q[3]), float(q[0]))
            active.append(np.asarray(p[:2], dtype=np.float64))
            half_ext.append(ycb_xy_half_extents(
                self._ycb_db[PART_YCB[pid]]["bbox"],
                self._ycb_db[PART_YCB[pid]].get("scales", [1.0])[0],
            ))
            yaws.append(yaw)
        if len(active) < 2:
            return False
        centers = [np.array([c[0], c[1], 0.0]) for c in active]
        return poses_overlap(centers, half_ext, yaws, min_gap=0.0)

    def on_sim_step(self):
        if self.collect_layout:
            return
        self._tick += 1
        self._maybe_spawn()
        on_belt = []
        for pid, st in self._states.items():
            if st["phase"] not in ("approach", "dwell", "pass"):
                continue
            p = self.objects[pid].pose.sp.p
            if not (abs(p[0] - BELT_X_CENTER) <= BELT_X_HALF + 0.04
                    and p[2] <= BELT_TOP_Z + 0.12):
                st["phase"] = "off_belt"
                continue
            on_belt.append((p[1], pid, p, st))
        on_belt.sort(reverse=True)

        prev_y = None
        for y, pid, p, st in on_belt:
            if st["phase"] == "pass":
                new_y = y + self.belt_step
                if new_y > EXIT_Y:
                    self._park(pid)
                    st["phase"] = "recycled"
                    continue
            elif st["phase"] == "dwell":
                st["dwell_left"] -= 1
                if st["dwell_left"] <= 0:
                    st["phase"] = "pass"
                new_y = y
            else:
                stop = STATION_Y if prev_y is None else min(STATION_Y, prev_y - QUEUE_GAP)
                new_y = min(y + self.belt_step, stop)
                if abs(new_y - STATION_Y) < 1e-9:
                    st["phase"] = "dwell"
                    st["dwell_left"] = self.dwell_steps
            if new_y != y:
                self.objects[pid].set_pose(
                    sapien.Pose(p=[p[0], new_y, self._part_z[pid]]))
            if st["phase"] in ("approach", "dwell"):
                prev_y = new_y
        self._recycle_binned()

    def _maybe_spawn(self):
        if self._tick % self.spawn_every != 0 or not self._spawn_queue:
            return
        for pid, st in self._states.items():
            if st["phase"] in ("approach", "dwell", "pass"):
                p = self.objects[pid].pose.sp.p
                if abs(p[1] - SPAWN_Y) < QUEUE_GAP:
                    return
        pid = self._spawn_queue.popleft()
        x = BELT_X_CENTER + float(
            self._episode_rng.uniform(-LATERAL_SCATTER, LATERAL_SCATTER))
        # 长轴沿皮带（绕 z 约 90° + 微扰），便于顶抓中段
        yaw = np.pi / 2 + float(self._episode_rng.uniform(-0.2, 0.2))
        q = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
        self.objects[pid].set_pose(
            sapien.Pose(p=[x, SPAWN_Y, self._part_z[pid]], q=q))
        self._states[pid] = {"phase": "approach", "dwell_left": 0, "bin_since": None}
        self._spawn_events.append((self._tick, pid))

    def _recycle_binned(self):
        for pid, st in self._states.items():
            if st["phase"] not in ("off_belt",):
                continue
            p = self.objects[pid].pose.sp.p
            in_bin = any(
                abs(p[0] - bx) < BIN_INNER_HALF + 0.02
                and abs(p[1] - by) < BIN_INNER_HALF + 0.02
                and p[2] < 0.18
                for bx, by in BIN_LAYOUT.values())
            if not in_bin:
                st["bin_since"] = None
                continue
            if st["bin_since"] is None:
                st["bin_since"] = self._tick
            elif self._tick - st["bin_since"] >= self.recycle_steps:
                self._park(pid)
                st["phase"] = "recycled"

    def _park(self, pid: str):
        self.objects[pid].set_pose(
            sapien.Pose(p=[PARK_POS[0], PARK_POS[1], self._part_z[pid]]))
        self._spawn_queue.append(pid)
        self._states[pid]["bin_since"] = None

    def release_station(self, pid: str) -> bool:
        st = self._states.get(pid)
        if st and st["phase"] == "dwell":
            st["phase"] = "pass"
            return True
        return False

    def parts_spawned(self) -> int:
        return len(self._states)

    def spawn_events(self) -> list[tuple[int, str]]:
        return list(self._spawn_events)

    def recycled_parts(self) -> set[str]:
        return {pid for pid, st in self._states.items() if st.get("phase") == "recycled"}

    def evaluate(self):
        return dict(success=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))

    def _get_obs_extra(self, info: dict):
        return dict()
