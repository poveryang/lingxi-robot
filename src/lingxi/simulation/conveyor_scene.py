"""ConveyorLine-v1：工业流水线分拣场景（循环贯通版）。

布局由 conveyor_layout 参数化（v1=挂锁+泡棉；v2=挂锁+夹钳/10件/3.5m/0.16盒）。
相机 pose/FOV/分辨率保持模块常量，正式冻结前不写入 VIS 候选值。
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
from lingxi.simulation.conveyor_layout import (
    LAYOUT_V1,
    ConveyorLayout,
    get_layout,
)
from lingxi.simulation.desk_scene import COLOR_RGBA, DeskCollaborationEnv, _yaw_quat
from lingxi.simulation.layout_sampling import (
    poses_overlap,
    sample_non_overlapping_xy,
    ycb_xy_half_extents,
)
from lingxi.video import RENDER_SIZE

# ---------------- 兼容旧导入的默认几何（= v1） ----------------
_DEFAULT = LAYOUT_V1
BELT_X_CENTER = _DEFAULT.belt_x_center
BELT_X_HALF = _DEFAULT.belt_x_half
BELT_Y_RANGE = _DEFAULT.belt_y_range
BELT_TOP_Z = _DEFAULT.belt_top_z
SPAWN_Y = _DEFAULT.spawn_y
STATION_Y = _DEFAULT.station_y
EXIT_Y = _DEFAULT.exit_y
QUEUE_GAP = _DEFAULT.queue_gap
LATERAL_SCATTER = _DEFAULT.lateral_scatter
PARK_POS = _DEFAULT.park_pos
BIN_INNER_HALF = _DEFAULT.bin_inner_half
BIN_WALL_HALF_H = _DEFAULT.bin_wall_half_h
BIN_LAYOUT = dict(_DEFAULT.bin_layout)

PART_YCB = _DEFAULT.part_ycb()
SPAWN_ORDER = _DEFAULT.spawn_order()
# 旧 guest 夹钳入口：仅 layout=v1 时可选追加
GUEST_SPAWN_ORDER = SPAWN_ORDER + ["part_clamp_01"]
GUEST_PART_YCB = {**PART_YCB, "part_clamp_01": "050_medium_clamp"}

COLLECT_Y_RANGE = (-0.9, 0.9)
COLLECT_X_MARGIN = 0.03
COLLECT_MIN_SEP = 0.03


@register_env("ConveyorLine-v1", max_episode_steps=1_000_000)
class ConveyorLineEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ("none", "sparse")
    agent: Panda
    GRASP_CLOSING_DIR = (1.0, 0.0, 0.0)

    def __init__(self, *args, robot_uids="panda", spawn_every: int = 200,
                 belt_step: float = 0.0009, dwell_steps: int = 2000,
                 recycle_steps: int = 2400, guest_object: bool = False,
                 collect_layout: bool = False,
                 layout: str | ConveyorLayout = "v1", **kwargs):
        self.layout = get_layout(layout)
        self.spawn_every = spawn_every
        self.belt_step = belt_step
        self.dwell_steps = dwell_steps
        self.recycle_steps = recycle_steps
        self.guest_object = guest_object and self.layout.name == "v1"
        self.collect_layout = collect_layout
        self._tick = 0
        self.bin_inner_half = self.layout.bin_inner_half
        self.bin_wall_half_h = self.layout.bin_wall_half_h
        self._part_ycb = dict(self.layout.part_ycb())
        if self.guest_object:
            self._part_ycb["part_clamp_01"] = "050_medium_clamp"
        order = list(self.layout.spawn_order())
        if self.guest_object:
            order = order + ["part_clamp_01"]
        self._spawn_order = order
        self._spawn_queue: deque[str] = deque(order)
        self._states: dict[str, dict] = {}
        self._spawn_events: deque[tuple[int, str]] = deque(maxlen=64)
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ---- 布局派生几何（实例级；旧模块常量仍保留给测试导入） ----
    @property
    def belt_y_range(self) -> tuple[float, float]:
        return self.layout.belt_y_range

    @property
    def spawn_y(self) -> float:
        return self.layout.spawn_y

    @property
    def exit_y(self) -> float:
        return self.layout.exit_y

    @property
    def queue_gap(self) -> float:
        return self.layout.queue_gap

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(
            eye=[0.62, -0.18, 0.52], target=[0.02, 0.05, 0.04])
        return [CameraConfig(
            "front_camera", pose, 640, 480, 0.9817477042468103, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(
            eye=[1.12, -0.88, 0.98], target=[0.0, 0.1, 0.08])
        return CameraConfig("render_camera", pose, *RENDER_SIZE, 1.2217, 0.01, 100)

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

        ly = self.layout
        cy = (ly.belt_y_range[0] + ly.belt_y_range[1]) / 2
        half_len = (ly.belt_y_range[1] - ly.belt_y_range[0]) / 2

        deck = self.scene.create_actor_builder()
        deck_mat = sapien.render.RenderMaterial(base_color=[0.5, 0.52, 0.55, 1.0])
        from lingxi.simulation.textures import ground_texture as _gt
        deck_mat.base_color_texture = sapien.render.RenderTexture2D(
            filename=_gt("brushed_metal"), mipmap_levels=2)
        deck.add_box_visual(
            half_size=[0.65, half_len + 0.15, 0.015], material=deck_mat)
        deck.set_initial_pose(sapien.Pose(p=[-0.12, cy, -0.005]))
        deck.build_static(name="industrial_deck")

        builder = self.scene.create_actor_builder()
        belt_mat = sapien.render.RenderMaterial(base_color=[0.16, 0.16, 0.18, 1.0])
        belt_mat.base_color_texture = sapien.render.RenderTexture2D(
            filename=_gt("rubber_belt"), mipmap_levels=2)
        builder.add_box_collision(
            half_size=[ly.belt_x_half, half_len, ly.belt_top_z / 2])
        builder.add_box_visual(
            half_size=[ly.belt_x_half, half_len, ly.belt_top_z / 2], material=belt_mat)
        builder.set_initial_pose(
            sapien.Pose(p=[ly.belt_x_center, cy, ly.belt_top_z / 2]))
        self._belt = builder.build_static(name="belt")

        rail_mat = sapien.render.RenderMaterial(base_color=[0.45, 0.47, 0.50, 1.0])
        for side in (-1.0, 1.0):
            rb = self.scene.create_actor_builder()
            rb.add_box_visual(half_size=[0.01, half_len, 0.018], material=rail_mat)
            rb.set_initial_pose(sapien.Pose(
                p=[ly.belt_x_center + side * ly.belt_x_half, cy,
                   ly.belt_top_z + 0.018]))
            rb.build_static(name=f"belt_rail_{'l' if side < 0 else 'r'}")
        leg_mat = sapien.render.RenderMaterial(base_color=[0.35, 0.36, 0.38, 1.0])
        for y_leg in (ly.belt_y_range[0] + 0.2, 0.0, ly.belt_y_range[1] - 0.2):
            for side in (-1.0, 1.0):
                lb = self.scene.create_actor_builder()
                lb.add_box_visual(half_size=[0.02, 0.02, 0.08], material=leg_mat)
                lb.set_initial_pose(sapien.Pose(
                    p=[ly.belt_x_center + side * (ly.belt_x_half + 0.03),
                       y_leg, -0.08]))
                lb.build_static(name=f"belt_leg_{side}_{y_leg:.1f}")

        self._ycb_db = _json.load(open(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json"))
        for pid, ycb_id in self._part_ycb.items():
            b = get_ycb_builder(self.scene, id=ycb_id)
            z0 = (-self._ycb_db[ycb_id]["bbox"]["min"][2]
                  * self._ycb_db[ycb_id].get("scales", [1.0])[0])
            self._part_z[pid] = z0 + ly.belt_top_z + 0.002
            b.set_initial_pose(sapien.Pose(p=[*ly.park_pos[:2], self._part_z[pid]]))
            self.objects[pid] = b.build(name=pid)

        for bin_id, xy in ly.bin_layout:
            bin_actor = DeskCollaborationEnv._build_bin(
                self, bin_id, COLOR_RGBA[OBJECT_META[bin_id]["color"]], xy,
                inner_half=ly.bin_inner_half, wall_half_h=ly.bin_wall_half_h)
            bin_actor.set_pose(sapien.Pose(p=[xy[0], xy[1], ly.bin_z]))
            self.objects[bin_id] = bin_actor

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._tick = 0
            order = list(self._spawn_order)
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
                xyz[:, 0] = self.layout.park_pos[0]
                xyz[:, 1] = self.layout.park_pos[1]
                xyz[:, 2] = self._part_z[pid]
                q = torch.tensor([[1.0, 0, 0, 0]]).repeat(b, 1)
                self.objects[pid].set_pose(Pose.create_from_pq(xyz, q))

    def _layout_collect_episode(self, rng: np.random.Generator) -> None:
        """采集专用：2~6 件闭集零件静置皮带，其余停驻 PARK。"""
        ly = self.layout
        x_lo = ly.belt_x_center - ly.belt_x_half + COLLECT_X_MARGIN
        x_hi = ly.belt_x_center + ly.belt_x_half - COLLECT_X_MARGIN
        closed = list(self.layout.spawn_order())
        y_lo = max(COLLECT_Y_RANGE[0], ly.belt_y_range[0] + 0.35)
        y_hi = min(COLLECT_Y_RANGE[1], ly.belt_y_range[1] - 0.35)
        for _ in range(80):
            n = int(rng.integers(2, min(7, len(closed) + 1)))
            chosen = list(rng.choice(closed, size=n, replace=False))
            half_ext = [
                ycb_xy_half_extents(
                    self._ycb_db[self._part_ycb[pid]]["bbox"],
                    self._ycb_db[self._part_ycb[pid]].get("scales", [1.0])[0],
                )
                for pid in chosen
            ]
            try:
                xys, yaws = sample_non_overlapping_xy(
                    n, rng, ((x_lo, x_hi), (y_lo, y_hi)), half_ext,
                    min_sep=COLLECT_MIN_SEP,
                )
            except RuntimeError:
                continue
            parked = [p for p in closed if p not in chosen]
            for pid in parked:
                self.objects[pid].set_pose(
                    sapien.Pose(p=[ly.park_pos[0], ly.park_pos[1], self._part_z[pid]]))
            for pid, xy, yaw in zip(chosen, xys, yaws):
                q = _yaw_quat(float(yaw))
                self.objects[pid].set_pose(
                    sapien.Pose(p=[float(xy[0]), float(xy[1]), self._part_z[pid]], q=q))
                self._states[pid] = {
                    "phase": "dwell", "dwell_left": 10**9, "bin_since": None}
            return
        raise RuntimeError("collect_layout 无法在皮带上找到无交叠摆位")

    def collect_layout_overlap(self) -> bool:
        active = []
        half_ext = []
        yaws = []
        for pid in self.layout.spawn_order():
            st = self._states.get(pid)
            if not st or st.get("phase") != "dwell":
                continue
            p = self.objects[pid].pose.sp.p
            q = self.objects[pid].pose.sp.q
            yaw = 2.0 * math.atan2(float(q[3]), float(q[0]))
            active.append(np.asarray(p[:2], dtype=np.float64))
            half_ext.append(ycb_xy_half_extents(
                self._ycb_db[self._part_ycb[pid]]["bbox"],
                self._ycb_db[self._part_ycb[pid]].get("scales", [1.0])[0],
            ))
            yaws.append(yaw)
        if len(active) < 2:
            return False
        centers = [np.array([c[0], c[1], 0.0]) for c in active]
        return poses_overlap(centers, half_ext, yaws, min_gap=0.0)

    def on_sim_step(self):
        if self.collect_layout:
            return
        ly = self.layout
        self._tick += 1
        self._maybe_spawn()
        on_belt = []
        for pid, st in self._states.items():
            if st["phase"] not in ("approach", "dwell", "pass"):
                continue
            p = self.objects[pid].pose.sp.p
            if not (abs(p[0] - ly.belt_x_center) <= ly.belt_x_half + 0.04
                    and p[2] <= ly.belt_top_z + 0.12):
                st["phase"] = "off_belt"
                continue
            on_belt.append((p[1], pid, p, st))
        on_belt.sort(reverse=True)

        prev_y = None
        for y, pid, p, st in on_belt:
            if st["phase"] == "pass":
                new_y = y + self.belt_step
                if new_y > ly.exit_y:
                    self._park(pid)
                    st["phase"] = "recycled"
                    continue
            elif st["phase"] == "dwell":
                st["dwell_left"] -= 1
                if st["dwell_left"] <= 0:
                    st["phase"] = "pass"
                new_y = y
            else:
                stop = (ly.station_y if prev_y is None
                        else min(ly.station_y, prev_y - ly.queue_gap))
                new_y = min(y + self.belt_step, stop)
                if abs(new_y - ly.station_y) < 1e-9:
                    st["phase"] = "dwell"
                    st["dwell_left"] = self.dwell_steps
            if new_y != y:
                self.objects[pid].set_pose(
                    sapien.Pose(p=[p[0], new_y, self._part_z[pid]]))
            if st["phase"] in ("approach", "dwell"):
                prev_y = new_y
        self._recycle_binned()

    def _maybe_spawn(self):
        ly = self.layout
        if self._tick % self.spawn_every != 0 or not self._spawn_queue:
            return
        for pid, st in self._states.items():
            if st["phase"] in ("approach", "dwell", "pass"):
                p = self.objects[pid].pose.sp.p
                if abs(p[1] - ly.spawn_y) < ly.queue_gap:
                    return
        pid = self._spawn_queue.popleft()
        x = ly.belt_x_center + float(
            self._episode_rng.uniform(-ly.lateral_scatter, ly.lateral_scatter))
        yaw = np.pi / 2 + float(self._episode_rng.uniform(-0.2, 0.2))
        q = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
        self.objects[pid].set_pose(
            sapien.Pose(p=[x, ly.spawn_y, self._part_z[pid]], q=q))
        self._states[pid] = {"phase": "approach", "dwell_left": 0, "bin_since": None}
        self._spawn_events.append((self._tick, pid))

    def _recycle_binned(self):
        ly = self.layout
        for pid, st in self._states.items():
            if st["phase"] not in ("off_belt",):
                continue
            p = self.objects[pid].pose.sp.p
            in_bin = any(
                abs(p[0] - bx) < ly.bin_inner_half + 0.02
                and abs(p[1] - by) < ly.bin_inner_half + 0.02
                and p[2] < 0.18
                for _bid, (bx, by) in ly.bin_layout)
            if not in_bin:
                st["bin_since"] = None
                continue
            if st["bin_since"] is None:
                st["bin_since"] = self._tick
            elif self._tick - st["bin_since"] >= self.recycle_steps:
                self._park(pid)
                st["phase"] = "recycled"

    def _park(self, pid: str):
        ly = self.layout
        self.objects[pid].set_pose(
            sapien.Pose(p=[ly.park_pos[0], ly.park_pos[1], self._part_z[pid]]))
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

    def off_scene_parts(self) -> set[str]:
        """park / recycled / 尚未入场：场外，感知不计 miss。

        已 unwrap 的 base env 直接暴露此接口；PerceivedWorldModel 经 WorldModel
        持有 unwrapped env，无需再剥 gym wrapper。
        """
        ly = self.layout
        out: set[str] = set()
        for pid in self._part_ycb:
            if pid not in self.objects:
                out.add(pid)
                continue
            st = self._states.get(pid)
            if st is None or st.get("phase") == "recycled":
                out.add(pid)
                continue
            p = self.objects[pid].pose.sp.p
            if (abs(float(p[0]) - ly.park_pos[0]) < 0.35
                    and abs(float(p[1]) - ly.park_pos[1]) < 0.35):
                out.add(pid)
        return out

    def evaluate(self):
        return dict(success=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))

    def _get_obs_extra(self, info: dict):
        return dict()
