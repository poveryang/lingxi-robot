"""ConveyorLine-v1：工业流水线分拣场景。

- 传送带沿 x 轴（远端 x=0.55 → 拾取区 x=0.06，朝机械臂方向输送）；
- 零件池预建（3 红 3 蓝），按节拍从驻车区瞬移到带首，皮带以步进回调推进；
- 零件到拾取停止线停住，后车与前车保持间距排队；
- 左侧灰色废料盒（defect_bin_01）、右侧黄色成品盒（good_bin_01），
  与桌面场景同款容器（几何判定复用）。

世界推进约定：本环境的 on_sim_step() 需在每个 env.step 后调用
（由场景注册表挂到 RobotSession.step_listeners）——机械臂空闲时由
编排器监控循环负责空转步进，皮带才会持续运转。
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

from lingxi.scene.catalog import CONVEYOR_OBJECTS as OBJECT_META
from lingxi.simulation.desk_scene import COLOR_RGBA, CUBE_HALF, DeskCollaborationEnv

# 布局常量
BELT_Y_HALF = 0.07          # 皮带半宽
BELT_X_RANGE = (0.02, 0.60)  # 皮带沿 x 覆盖范围
BELT_TOP_Z = 0.01           # 皮带顶面高度
PART_Z = BELT_TOP_Z + CUBE_HALF
SPAWN_X = 0.55              # 入场点
STOP_X = 0.06               # 拾取停止线
QUEUE_GAP = 0.055           # 排队间距
PARK_POS = (1.5, 1.5, CUBE_HALF)  # 驻车区（视野外）

BIN_LAYOUT = {
    "defect_bin_01": (-0.02, -0.28),
    "good_bin_01": (-0.02, 0.28),
}

# 入场顺序（确定性演示节奏：红蓝相间）
SPAWN_ORDER = ["part_red_01", "part_blue_01", "part_red_02",
               "part_blue_02", "part_red_03", "part_blue_03"]


@register_env("ConveyorLine-v1", max_episode_steps=1_000_000)
class ConveyorLineEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ("none", "sparse")
    agent: Panda

    def __init__(self, *args, robot_uids="panda", spawn_every: int = 60,
                 belt_step: float = 0.002, **kwargs):
        self.spawn_every = spawn_every   # 每多少 sim 步入场一个零件
        self.belt_step = belt_step       # 皮带每 sim 步推进距离（米）
        self._tick = 0
        self._spawn_idx = 0
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ---------------- 相机（能看到皮带纵深） ----------------
    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[0.75, -0.45, 0.55], target=[0.05, 0.0, 0.05])
        return [CameraConfig("front_camera", pose, 640, 480, np.pi / 2.5, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(eye=[0.85, -0.5, 0.65], target=[0.05, 0.0, 0.05])
        return CameraConfig("render_camera", pose, 640, 480, np.pi / 2.5, 0.01, 100)

    # ---------------- 场景构建 ----------------
    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self)
        self.table_scene.build()
        self.objects: dict[str, object] = {}

        # 皮带（深灰长条，静态）
        builder = self.scene.create_actor_builder()
        cx = (BELT_X_RANGE[0] + BELT_X_RANGE[1]) / 2
        half_len = (BELT_X_RANGE[1] - BELT_X_RANGE[0]) / 2
        builder.add_box_collision(half_size=[half_len, BELT_Y_HALF, BELT_TOP_Z / 2])
        builder.add_box_visual(
            half_size=[half_len, BELT_Y_HALF, BELT_TOP_Z / 2],
            material=sapien.render.RenderMaterial(base_color=[0.25, 0.25, 0.28, 1.0]))
        builder.set_initial_pose(sapien.Pose(p=[cx, 0, BELT_TOP_Z / 2]))
        self._belt = builder.build_static(name="belt")

        # 零件池（先全部驻车）
        for pid, meta in OBJECT_META.items():
            if "pickable" not in meta["affordances"]:
                continue
            self.objects[pid] = actors.build_cube(
                self.scene, half_size=CUBE_HALF, color=COLOR_RGBA[meta["color"]],
                name=pid, initial_pose=sapien.Pose(p=list(PARK_POS)))

        # 分拣盒（复用桌面场景的容器构建）
        for bin_id, xy in BIN_LAYOUT.items():
            self.objects[bin_id] = DeskCollaborationEnv._build_bin(
                self, bin_id, COLOR_RGBA[OBJECT_META[bin_id]["color"]], xy)

    # ---------------- 回合初始化 ----------------
    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._tick = 0
            self._spawn_idx = 0
            for pid, meta in OBJECT_META.items():
                if "pickable" not in meta["affordances"]:
                    continue
                xyz = torch.tensor([list(PARK_POS)]).repeat(b, 1)
                q = torch.tensor([[1.0, 0, 0, 0]]).repeat(b, 1)
                self.objects[pid].set_pose(Pose.create_from_pq(xyz, q))

    # ---------------- 皮带推进（每 sim 步调用） ----------------
    def on_sim_step(self):
        self._tick += 1
        if self._tick % self.spawn_every == 0 and self._spawn_idx < len(SPAWN_ORDER):
            pid = SPAWN_ORDER[self._spawn_idx]
            self.objects[pid].set_pose(sapien.Pose(p=[SPAWN_X, 0.0, PART_Z]))
            self._spawn_idx += 1

        # 收集在带零件（按 x 升序 = 队首在前）
        on_belt = []
        for pid in SPAWN_ORDER[:self._spawn_idx]:
            p = self.objects[pid].pose.sp.p
            if (BELT_X_RANGE[0] - 0.02 <= p[0] <= BELT_X_RANGE[1] + 0.02
                    and abs(p[1]) <= BELT_Y_HALF + 0.02 and p[2] <= BELT_TOP_Z + 0.06):
                on_belt.append((p[0], pid, p))
        on_belt.sort()

        front_x = None
        for x, pid, p in on_belt:
            stop = STOP_X if front_x is None else max(STOP_X, front_x + QUEUE_GAP)
            new_x = max(stop, x - self.belt_step)
            if new_x != x:
                self.objects[pid].set_pose(sapien.Pose(p=[new_x, p[1], p[2]]))
            front_x = new_x

    def parts_spawned(self) -> int:
        return self._spawn_idx

    # ---------------- 评估 ----------------
    def evaluate(self):
        return dict(success=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))

    def _get_obs_extra(self, info: dict):
        return dict()
