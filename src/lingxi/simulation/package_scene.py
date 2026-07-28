"""PackageQC-v1：成品包装质检静态场景（两料盒 + 六件成品包装）。

内部标识沿用 package_* 命名（显示口径为「成品包装质检」，见 registry/catalog）。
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

from lingxi.simulation.desk_scene import COLOR_RGBA, DeskCollaborationEnv
from lingxi.video import RENDER_SIZE

OK_BIN_ID = "ok_bin_01"
NG_BIN_ID = "ng_bin_01"
INSPECT_PLATFORM_ID = "inspect_platform_01"
PACKAGE_IDS = tuple(f"package_{i:02d}" for i in range(1, 7))

PACKAGE_CANDIDATES = (
    "004_sugar_box",
    "008_pudding_box",
    "009_gelatin_box",
    "003_cracker_box",
)
DEFAULT_PACKAGE_YCB_ID = "008_pudding_box"

# 新构图（不同于 desk 冻结视角）
FRONT_CAMERA_EYE = (0.62, -0.05, 0.70)
FRONT_CAMERA_TARGET = (0.02, 0.00, 0.05)
FRONT_CAMERA_FOV = float(np.pi / 2.6)
FRONT_CAMERA_SIZE = (640, 480)
RENDER_CAMERA_EYE = (1.02, -0.66, 0.84)
RENDER_CAMERA_TARGET = (0.02, 0.00, 0.06)
RENDER_CAMERA_FOV = 1.19
RENDER_CAMERA_SIZE = RENDER_SIZE

BIN_LAYOUT = {
    OK_BIN_ID: (0.12, -0.34),
    NG_BIN_ID: (0.12, 0.34),
}
INSPECT_PLATFORM_XY = (0.12, 0.0)
# 无边薄平台：全尺寸 0.14m x 0.12m，厚 8mm（半厚 4mm）
INSPECT_PLATFORM_HALF_SIZE = (0.07, 0.06, 0.004)
INSPECT_PLATFORM_TOP_Z = float(2 * INSPECT_PLATFORM_HALF_SIZE[2])
INSPECT_PLATFORM_COLOR_RGBA = (0.20, 0.44, 0.86, 1.0)
# 内腔尺寸（x 向 0.23m，y 向 0.19m）：满足 008_pudding_box 的 2x2 摆放并留规划余量。
BIN_INNER_EXTENTS = {
    OK_BIN_ID: (0.115, 0.115, 0.095, 0.095),
    NG_BIN_ID: (0.115, 0.115, 0.095, 0.095),
}
PACKAGE_LAYOUT = {
    # 6 盒平行整齐摆放：一条近基座直线。y 间距 0.10m（008_pudding_box 短边≈0.074m），
    # 邻盒缝隙约 2.6cm，避免夹取时把一排「夹散」。
    "package_01": (-0.18, -0.25),
    "package_02": (-0.18, -0.15),
    "package_03": (-0.18, -0.05),
    "package_04": (-0.18, 0.05),
    "package_05": (-0.18, 0.15),
    "package_06": (-0.18, 0.25),
}
# 盒内可放置点（用于 reachability 断言）
BIN_DROP_POINTS = {
    OK_BIN_ID: [
        (0.095, -0.390),
        (0.145, -0.390),
        (0.095, -0.290),
        (0.145, -0.290),
    ],
    NG_BIN_ID: [
        (0.095, 0.290),
        (0.145, 0.290),
        (0.095, 0.390),
        (0.145, 0.390),
    ],
}


def ycb_z_from_info(ycb_db: dict, ycb_id: str, z_offset: float = 0.002) -> float:
    entry = ycb_db[ycb_id]
    scale = float(entry.get("scales", [1.0])[0])
    return float(-entry["bbox"]["min"][2] * scale + z_offset)


@register_env("PackageQC-v1", max_episode_steps=1_000_000)
class PackageQCEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ("none", "sparse")
    agent: Panda
    # 成品盒沿 y 排队：合拢方向固定为 x，避免夹爪扫散邻盒（同传送带约定）
    GRASP_CLOSING_DIR = (1.0, 0.0, 0.0)

    def __init__(
        self,
        *args,
        robot_uids="panda",
        wrist_camera: bool = False,
        front_width: int = FRONT_CAMERA_SIZE[0],
        front_height: int = FRONT_CAMERA_SIZE[1],
        review_camera: bool = False,
        package_ycb_id: str = DEFAULT_PACKAGE_YCB_ID,
        **kwargs,
    ):
        if package_ycb_id not in PACKAGE_CANDIDATES:
            raise ValueError(
                f"package_ycb_id={package_ycb_id} 不在候选列表 {PACKAGE_CANDIDATES}"
            )
        self.wrist_camera = wrist_camera
        self.front_width = int(front_width)
        self.front_height = int(front_height)
        self.review_camera = bool(review_camera)
        self.package_ycb_id = package_ycb_id
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=FRONT_CAMERA_EYE, target=FRONT_CAMERA_TARGET)
        cams = [
            CameraConfig(
                "front_camera",
                pose,
                self.front_width,
                self.front_height,
                FRONT_CAMERA_FOV,
                0.01,
                100,
            )
        ]
        if self.wrist_camera:
            hand = self.agent.robot.links_map["panda_hand"]
            cams.append(
                CameraConfig(
                    "hand_camera",
                    sapien.Pose(
                        p=[0.0464982, -0.0200011, 0.0360011],
                        q=[0, 0.70710678, 0, 0.70710678],
                    ),
                    640,
                    480,
                    np.pi / 2.5,
                    0.01,
                    100,
                    mount=hand,
                )
            )
        if self.review_camera:
            review_pose = sapien_utils.look_at(
                eye=RENDER_CAMERA_EYE,
                target=RENDER_CAMERA_TARGET,
            )
            cams.append(
                CameraConfig(
                    "review_camera",
                    review_pose,
                    *RENDER_CAMERA_SIZE,
                    RENDER_CAMERA_FOV,
                    0.01,
                    100,
                )
            )
        return cams

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(eye=RENDER_CAMERA_EYE, target=RENDER_CAMERA_TARGET)
        return CameraConfig(
            "render_camera",
            pose,
            *RENDER_CAMERA_SIZE,
            RENDER_CAMERA_FOV,
            0.01,
            100,
        )

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _apply_floor(self):
        from mani_skill.utils.building.ground import build_ground

        from lingxi.simulation.textures import ground_texture

        h = self.table_scene.table_height
        build_ground(
            self.scene,
            floor_width=30,
            altitude=-h + 0.001,
            name="lingxi_floor",
            texture_file=ground_texture("wood_floor"),
            texture_square_len=2,
            add_collision=False,
        )

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self)
        self.table_scene.build()
        self._apply_floor()
        self.objects: dict[str, object] = {}
        self._ycb_z: dict[str, float] = {}
        self._ycb_db = _json.load(open(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json"))

        for oid in (OK_BIN_ID, NG_BIN_ID):
            color = COLOR_RGBA["green"] if oid == OK_BIN_ID else COLOR_RGBA["gray"]
            self._ycb_z[oid] = 0.0
            self.objects[oid] = DeskCollaborationEnv._build_bin(
                self,
                oid,
                color,
                BIN_LAYOUT[oid],
                extents=BIN_INNER_EXTENTS[oid],
            )

        self._ycb_z[INSPECT_PLATFORM_ID] = 0.0
        self.objects[INSPECT_PLATFORM_ID] = self._build_inspect_platform(
            INSPECT_PLATFORM_ID,
            INSPECT_PLATFORM_XY,
        )

        for oid in PACKAGE_IDS:
            builder = get_ycb_builder(self.scene, id=self.package_ycb_id)
            z0 = ycb_z_from_info(self._ycb_db, self.package_ycb_id)
            self._ycb_z[oid] = z0
            builder.set_initial_pose(sapien.Pose(p=[*PACKAGE_LAYOUT[oid], z0]))
            self.objects[oid] = builder.build(name=oid)

    def _build_inspect_platform(self, name: str, xy: tuple[float, float]):
        builder = self.scene.create_actor_builder()
        hx, hy, hz = INSPECT_PLATFORM_HALF_SIZE
        local_pose = sapien.Pose(p=[0.0, 0.0, hz])
        mat = sapien.render.RenderMaterial(base_color=INSPECT_PLATFORM_COLOR_RGBA)
        builder.add_box_collision(local_pose, half_size=[hx, hy, hz])
        builder.add_box_visual(local_pose, half_size=[hx, hy, hz], material=mat)
        builder.set_initial_pose(sapien.Pose(p=[xy[0], xy[1], 0.0]))
        return builder.build_static(name=name)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            layout = {
                **BIN_LAYOUT,
                INSPECT_PLATFORM_ID: INSPECT_PLATFORM_XY,
                **PACKAGE_LAYOUT,
            }
            for oid, (x, y) in layout.items():
                xyz = torch.zeros((b, 3))
                xyz[:, 0], xyz[:, 1], xyz[:, 2] = x, y, self._ycb_z.get(oid, 0.0)
                q = torch.tensor([[1.0, 0, 0, 0]]).repeat(b, 1)
                self.objects[oid].set_pose(Pose.create_from_pq(xyz, q))

    def evaluate(self):
        return dict(success=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))

    def _get_obs_extra(self, info: dict):
        return dict()
