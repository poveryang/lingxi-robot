"""DeskCollaboration-v1：灵犀主演示场景。

桌面为生活向 YCB 真实物品（无纯色几何可抓物）+ 左右容器；可选客座魔方（O1）。
坐标约定：桌面 z=0；机械臂基座在 (-0.615, 0, 0)；
前置相机从 +x 方向看向工作区，因此**图像左侧 = -y，图像右侧 = +y**。
"""

from __future__ import annotations

import json as _json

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

# 兼容旧常量名（技能/测试半高兜底）
CUBE_HALF = 0.02
CYL_RADIUS = 0.02
CYL_HALF_LEN = 0.03
CUP_RADIUS = 0.024
CUP_HALF_LEN = 0.035
BIN_INNER_HALF = 0.065
BIN_WALL_HALF_T = 0.005
BIN_FLOOR_HALF_H = 0.005
BIN_WALL_HALF_H = 0.02

# 固定布局（x, y）；不含客座（客座由 guest_object 另摆）
OBJECT_LAYOUT = {
    "gelatin_box_01": (-0.02, -0.08),
    "banana_01": (0.08, -0.14),
    "apple_01": (-0.10, 0.10),
    "baseball_01": (0.06, 0.04),
    "cup_01": (0.12, 0.12),
}
GUEST_LAYOUT = {"rubiks_01": (-0.12, -0.16)}

YCB_IDS = {
    # 003 饼干盒体积过大抓取不稳；009 果冻盒同属食品包装且可稳定抓取
    "gelatin_box_01": "009_gelatin_box",
    "banana_01": "011_banana",
    "apple_01": "013_apple",
    "rubiks_01": "077_rubiks_cube",
    "cup_01": "065-b_cups",
    "baseball_01": "055_baseball",
}
BIN_LAYOUT = {
    "left_bin_01": (-0.02, -0.28),
    "right_bin_01": (-0.02, 0.28),
}

SPAWN_XY_RANGE = ((-0.18, 0.20), (-0.20, 0.20))
SPAWN_MIN_SEP = 0.0   # 五件闭集+旋转 OBB 下 0.08 无可行解；0 仍禁止 OBB 交叠

from lingxi.scene.catalog import DESK_OBJECTS as OBJECT_META  # noqa: E402


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _yaw_quat(yaw: float) -> np.ndarray:
    h = 0.5 * yaw
    return np.array([np.cos(h), 0.0, 0.0, np.sin(h)], dtype=np.float64)


from lingxi.simulation.layout_sampling import (  # noqa: E402
    sample_non_overlapping_xy,
    ycb_xy_half_extents,
)


COLOR_RGBA = {
    "red": [1.0, 0.1, 0.1, 1.0],
    "blue": [0.1, 0.2, 1.0, 1.0],
    "gray": [0.5, 0.5, 0.55, 1.0],
    "yellow": [0.95, 0.8, 0.1, 1.0],
    "green": [0.1, 0.75, 0.25, 1.0],
}


@register_env("DeskCollaboration-v1", max_episode_steps=1_000_000)
class DeskCollaborationEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ("none", "sparse")
    agent: Panda

    def __init__(self, *args, robot_uids="panda", spawn_noise: float = 0.0,
                 wrist_camera: bool = False, random_layout: bool = False,
                 guest_object: bool = False, **kwargs):
        self.spawn_noise = spawn_noise
        self.wrist_camera = wrist_camera
        self.random_layout = random_layout
        self.guest_object = guest_object
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    def _active_layout(self) -> dict[str, tuple]:
        lay = dict(OBJECT_LAYOUT)
        if self.guest_object:
            lay.update(GUEST_LAYOUT)
        return lay

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[0.45, 0.0, 0.55], target=[-0.05, 0.0, 0.05])
        cams = [CameraConfig("front_camera", pose, 640, 480, np.pi / 2.5, 0.01, 100)]
        if self.wrist_camera:
            hand = self.agent.robot.links_map["panda_hand"]
            cams.append(CameraConfig(
                "hand_camera",
                sapien.Pose(
                    p=[0.0464982, -0.0200011, 0.0360011],
                    q=[0, 0.70710678, 0, 0.70710678],
                ),
                640, 480, np.pi / 2.5, 0.01, 100,
                mount=hand,
            ))
        return cams

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(eye=[0.72, -0.52, 0.60], target=[-0.08, 0.0, 0.06])
        return CameraConfig("render_camera", pose, 640, 480, np.pi / 3.0, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self)
        self.table_scene.build()
        self._apply_floor()
        self.objects: dict[str, object] = {}
        self._ycb_z: dict[str, float] = {}
        self._ycb_db = _json.load(open(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json"))
        layout = self._active_layout()
        for oid, ycb_id in YCB_IDS.items():
            if oid not in layout:
                continue
            b = get_ycb_builder(self.scene, id=ycb_id)
            z0 = -self._ycb_db[ycb_id]["bbox"]["min"][2] * self._ycb_db[ycb_id].get("scales", [1.0])[0]
            self._ycb_z[oid] = z0 + 0.002
            b.set_initial_pose(sapien.Pose(p=[*layout[oid], self._ycb_z[oid]]))
            self.objects[oid] = b.build(name=oid)
        for bin_id, (bx, by) in BIN_LAYOUT.items():
            self.objects[bin_id] = self._build_bin(
                bin_id, COLOR_RGBA[OBJECT_META[bin_id]["color"]], (bx, by))

    def _apply_floor(self):
        """铺居家木地板地面（盖住默认灰格子，抬高 1mm 防 z-fighting）。"""
        from mani_skill.utils.building.ground import build_ground
        from lingxi.simulation.textures import ground_texture
        h = self.table_scene.table_height
        build_ground(self.scene, floor_width=30, altitude=-h + 0.001,
                     name="lingxi_floor", texture_file=ground_texture("wood_floor"),
                     texture_square_len=2, add_collision=False)

    def _build_bin(self, name: str, color, xy,
                   inner_half: float | None = None,
                   wall_half_h: float | None = None):
        builder = self.scene.create_actor_builder()
        inner = BIN_INNER_HALF if inner_half is None else inner_half
        t, fh = BIN_WALL_HALF_T, BIN_FLOOR_HALF_H
        wh = BIN_WALL_HALF_H if wall_half_h is None else wall_half_h
        mat = sapien.render.RenderMaterial(base_color=color)
        parts = [([inner + 2 * t, inner + 2 * t, fh], [0, 0, fh])]
        wall_z = 2 * fh + wh
        parts += [
            ([t, inner + 2 * t, wh], [inner + t, 0, wall_z]),
            ([t, inner + 2 * t, wh], [-(inner + t), 0, wall_z]),
            ([inner, t, wh], [0, inner + t, wall_z]),
            ([inner, t, wh], [0, -(inner + t), wall_z]),
        ]
        for half_size, pos in parts:
            builder.add_box_collision(sapien.Pose(p=pos), half_size=half_size)
            builder.add_box_visual(sapien.Pose(p=pos), half_size=half_size, material=mat)
        builder.set_initial_pose(sapien.Pose(p=[xy[0], xy[1], 0]))
        return builder.build_static(name=name)

    def _sample_object_pose(self, obj_id: str, rng: np.random.Generator,
                            yaw: float | None = None):
        if yaw is None:
            yaw = float(rng.uniform(0, 2 * np.pi))
        q_yaw = _yaw_quat(yaw)
        lift = 0.008
        z0 = float(self._ycb_z[obj_id])
        if obj_id == "banana_01" and rng.random() < 0.20:
            tip = np.array([0.7071068, 0, 0.7071068, 0], dtype=np.float64)
            return 0.025 + lift, _quat_mul_wxyz(q_yaw, tip)
        if obj_id == "rubiks_01" and rng.random() < 0.4:
            face = np.array([0.7071068, 0.7071068, 0, 0], dtype=np.float64)
            return z0 + lift, _quat_mul_wxyz(q_yaw, face)
        return z0 + lift, q_yaw

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            layout = self._active_layout()
            obj_ids = list(layout.keys())

            if self.random_layout:
                rng = np.random.default_rng()
                half_ext = [
                    ycb_xy_half_extents(
                        self._ycb_db[YCB_IDS[oid]]["bbox"],
                        self._ycb_db[YCB_IDS[oid]].get("scales", [1.0])[0],
                    )
                    for oid in obj_ids
                ]
                xys_batch, yaws_batch = [], []
                for _ in range(b):
                    xy, yaws = sample_non_overlapping_xy(
                        len(obj_ids), rng, SPAWN_XY_RANGE, half_ext,
                        min_sep=SPAWN_MIN_SEP,
                    )
                    xys_batch.append(xy)
                    yaws_batch.append(yaws)
                for oi, obj_id in enumerate(obj_ids):
                    xyz = torch.zeros((b, 3), device=self.device)
                    quat = torch.zeros((b, 4), device=self.device)
                    for bi in range(b):
                        z, q = self._sample_object_pose(
                            obj_id, rng, yaw=float(yaws_batch[bi][oi]))
                        xyz[bi, 0] = float(xys_batch[bi][oi, 0])
                        xyz[bi, 1] = float(xys_batch[bi][oi, 1])
                        xyz[bi, 2] = z
                        quat[bi] = torch.tensor(q, dtype=torch.float32,
                                                device=self.device)
                    self.objects[obj_id].set_pose(Pose.create_from_pq(xyz, quat))
                return

            for obj_id, (x, y) in layout.items():
                xyz = torch.zeros((b, 3))
                xyz[:, 0], xyz[:, 1] = x, y
                if self.spawn_noise > 0:
                    xyz[:, :2] += (torch.rand((b, 2)) * 2 - 1) * self.spawn_noise
                xyz[:, 2] = self._ycb_z[obj_id]
                q = torch.tensor([[1.0, 0, 0, 0]]).repeat(b, 1)
                self.objects[obj_id].set_pose(Pose.create_from_pq(xyz, q))

    def evaluate(self):
        return dict(success=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))

    def _get_obs_extra(self, info: dict):
        return dict()
