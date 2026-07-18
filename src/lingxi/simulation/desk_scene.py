"""DeskCollaboration-v1：灵犀主演示场景。

桌面上有 3 个可抓取物体（红方块、红圆柱、蓝方块）和左右两个容器，
一个固定前置相机。对象 ID 稳定，供场景图 / 技能 / LLM 全链路引用。

坐标约定：桌面 z=0；机械臂基座在 (-0.615, 0, 0)；
前置相机从 +x 方向看向工作区，因此**图像左侧 = -y，图像右侧 = +y**。
"""

from __future__ import annotations

import numpy as np
import sapien
import torch

from mani_skill.agents.robots import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose

# 物体几何常量（技能层与 verify 也要用）
CUBE_HALF = 0.02
CYL_RADIUS = 0.02
CYL_HALF_LEN = 0.03
CUP_RADIUS = 0.024       # 玻璃杯（立置圆柱体，属性系统演示对象）
CUP_HALF_LEN = 0.035
BIN_INNER_HALF = 0.065   # 容器内腔半宽
BIN_WALL_HALF_T = 0.005  # 壁厚的一半
BIN_FLOOR_HALF_H = 0.005
BIN_WALL_HALF_H = 0.02   # 壁高的一半（总壁高 4cm，浅容器方便放置）

# 固定布局（x, y）；"left"/"right" 以前置相机画面为准（左=-y）
OBJECT_LAYOUT = {
    "red_cube_01": (0.00, -0.10),
    "red_cylinder_01": (0.06, 0.00),
    "blue_cube_01": (-0.06, 0.10),
    "cup_01": (0.13, 0.10),
    "banana_01": (0.15, -0.16),
    "soup_can_01": (0.06, 0.16),
    "marker_01": (-0.14, -0.14),
}

# YCB 真实扫描物品（感知 v2：防纯色几何体误导训练结论）
YCB_IDS = {
    "cup_01": "065-b_cups",          # 真实绿色杯（替换几何杯，易碎属性沿用）
    "banana_01": "011_banana",
    "soup_can_01": "005_tomato_soup_can",
    "marker_01": "040_large_marker",  # 挑战件：细小低矮
}
BIN_LAYOUT = {
    "left_bin_01": (-0.02, -0.28),
    "right_bin_01": (-0.02, 0.28),
}

# 语义属性统一放 lingxi/scene/catalog.py（全场景对象目录）
from lingxi.scene.catalog import DESK_OBJECTS as OBJECT_META  # noqa: E402

COLOR_RGBA = {
    "red": [1.0, 0.1, 0.1, 1.0],
    "blue": [0.1, 0.2, 1.0, 1.0],
    "gray": [0.5, 0.5, 0.55, 1.0],
    "yellow": [0.95, 0.8, 0.1, 1.0],
    "green": [0.1, 0.75, 0.25, 1.0],
}


@register_env("DeskCollaboration-v1", max_episode_steps=1_000_000)
class DeskCollaborationEnv(BaseEnv):
    """长会话交互场景：不依赖 episode 边界，reset 仅用于一键重置演示。"""

    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ("none", "sparse")
    agent: Panda

    def __init__(self, *args, robot_uids="panda", spawn_noise: float = 0.0, **kwargs):
        # spawn_noise: 物体初始位置的均匀扰动幅度（米），演示时为 0 保证确定性
        self.spawn_noise = spawn_noise
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ---------------- 相机 ----------------
    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[0.45, 0.0, 0.55], target=[-0.05, 0.0, 0.05])
        return [CameraConfig("front_camera", pose, 640, 480, np.pi / 2.5, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        # 全局第三人称：机械臂全身 + RGBD 相机覆盖区域整体入画
        pose = sapien_utils.look_at(eye=[0.95, -0.65, 0.85], target=[-0.15, 0.0, 0.1])
        return CameraConfig("render_camera", pose, 640, 480, np.pi / 2.5, 0.01, 100)

    # ---------------- 场景构建 ----------------
    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self)
        self.table_scene.build()

        self.objects: dict[str, object] = {}

        self.objects["red_cube_01"] = actors.build_cube(
            self.scene, half_size=CUBE_HALF, color=COLOR_RGBA["red"],
            name="red_cube_01",
            initial_pose=sapien.Pose(p=[*OBJECT_LAYOUT["red_cube_01"], CUBE_HALF]),
        )
        # SAPIEN 圆柱默认轴向为 x，绕 y 转 90° 让它立在桌上
        standing_q = [0.7071068, 0, 0.7071068, 0]
        self.objects["red_cylinder_01"] = actors.build_cylinder(
            self.scene, radius=CYL_RADIUS, half_length=CYL_HALF_LEN,
            color=COLOR_RGBA["red"], name="red_cylinder_01",
            initial_pose=sapien.Pose(
                p=[*OBJECT_LAYOUT["red_cylinder_01"], CYL_HALF_LEN], q=standing_q),
        )
        self.objects["blue_cube_01"] = actors.build_cube(
            self.scene, half_size=CUBE_HALF, color=COLOR_RGBA["blue"],
            name="blue_cube_01",
            initial_pose=sapien.Pose(p=[*OBJECT_LAYOUT["blue_cube_01"], CUBE_HALF]),
        )
        # YCB 真实物品（含 cup_01 替换）：模型原点在包围盒中心附近，
        # 落桌高度 = -bbox_min_z（初始化时统一计算）
        from mani_skill.utils.building.actors.ycb import get_ycb_builder
        self._ycb_z: dict[str, float] = {}
        import json as _json
        from mani_skill import ASSET_DIR
        db = _json.load(open(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json"))
        for oid, ycb_id in YCB_IDS.items():
            b = get_ycb_builder(self.scene, id=ycb_id)
            z0 = -db[ycb_id]["bbox"]["min"][2] * db[ycb_id].get("scales", [1.0])[0]
            self._ycb_z[oid] = z0 + 0.002
            b.set_initial_pose(sapien.Pose(p=[*OBJECT_LAYOUT[oid], self._ycb_z[oid]]))
            self.objects[oid] = b.build(name=oid)
        for bin_id, (bx, by) in BIN_LAYOUT.items():
            self.objects[bin_id] = self._build_bin(
                bin_id, COLOR_RGBA[OBJECT_META[bin_id]["color"]], (bx, by))

    def _build_bin(self, name: str, color, xy):
        """无盖浅容器：底板 + 四壁，静态刚体。"""
        builder = self.scene.create_actor_builder()
        inner, t, fh, wh = BIN_INNER_HALF, BIN_WALL_HALF_T, BIN_FLOOR_HALF_H, BIN_WALL_HALF_H
        mat = sapien.render.RenderMaterial(base_color=color)
        # 底板（顶面 z = 2*fh）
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

    # ---------------- 回合初始化 ----------------
    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            for obj_id, (x, y) in OBJECT_LAYOUT.items():
                xyz = torch.zeros((b, 3))
                xyz[:, 0], xyz[:, 1] = x, y
                if self.spawn_noise > 0:
                    xyz[:, :2] += (torch.rand((b, 2)) * 2 - 1) * self.spawn_noise
                if obj_id == "red_cylinder_01":
                    xyz[:, 2] = CYL_HALF_LEN
                    q = torch.tensor([[0.7071068, 0, 0.7071068, 0]]).repeat(b, 1)
                elif obj_id in YCB_IDS:
                    xyz[:, 2] = self._ycb_z[obj_id]
                    q = torch.tensor([[1.0, 0, 0, 0]]).repeat(b, 1)
                else:
                    xyz[:, 2] = CUBE_HALF
                    q = torch.tensor([[1.0, 0, 0, 0]]).repeat(b, 1)
                self.objects[obj_id].set_pose(Pose.create_from_pq(xyz, q))

    # ---------------- 评估（交互式会话不使用 episode 成功判定） ----------------
    def evaluate(self):
        return dict(success=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))

    def _get_obs_extra(self, info: dict):
        return dict()
