"""ConveyorLine-v1：工业流水线分拣场景（循环贯通版）。

产线形态（工位节拍式输送，工业标配）：
- 皮带横贯工作区（沿 y 轴，带宽 0.30、通长 2.4 与桌面纵深一致），零件从 y=-1.15
  入场向 +y 缓速输送，横向（x 向）随机散布更像真实来料；
- 检测工位在 y=0（机械臂正前方）：每个零件到位后**停留 DWELL 步**接受处理；
- 停留期满未被抓走的零件继续前进，从 y=+1.2 出线（"流入下道工序"）；
- 出线零件与在分拣盒中停留超时的零件回收再入队 → **无限循环**；
- 左（-y）灰色废料盒、右（+y）黄色成品盒，放在皮带内侧（x=-0.16）。

世界推进约定：on_sim_step() 需在每个 env.step 后调用（场景注册表挂接）。
"""

from __future__ import annotations

from collections import deque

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

# ---------------- 布局常量 ----------------
# 桌面实测范围 x∈[-0.725, 0.485]、y∈[-1.209, 1.209]（TableSceneBuilder AABB）
BELT_X_CENTER = 0.10        # 带位中心线
BELT_X_HALF = 0.15          # 皮带半宽
BELT_Y_RANGE = (-1.2, 1.2)  # 通长：与桌面纵深一致
BELT_TOP_Z = 0.01
PART_Z = BELT_TOP_Z + CUBE_HALF
SPAWN_Y = -1.15             # 入场点
STATION_Y = 0.0             # 检测工位（机械臂正前方）
EXIT_Y = 1.2                # 出线点
QUEUE_GAP = 0.12            # 排队间距（大于夹爪单侧外展，防下爪碰邻件）
# 零件横向散布：入场时在带宽内随机偏移（皮带输送保持 x 不变，更像真实产线）
# 上限受可达性约束：|x|max=0.15 → 距底座 0.765m < pick 预检 0.82m
LATERAL_SCATTER = 0.05
PARK_POS = (1.5, 1.5, CUBE_HALF)

BIN_LAYOUT = {
    "defect_bin_01": (-0.16, -0.35),
    "good_bin_01": (-0.16, 0.35),
}

SPAWN_ORDER = ["part_red_01", "part_blue_01", "part_red_02",
               "part_blue_02", "part_red_03", "part_blue_03"]


@register_env("ConveyorLine-v1", max_episode_steps=1_000_000)
class ConveyorLineEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ("none", "sparse")
    agent: Panda
    # 抓取合拢方向：横跨皮带（x 向）。零件沿 y 排队，若手指沿 y 张开
    # 会撞到 7cm 外的邻件（外展跨度约 10cm）——实测踩过
    GRASP_CLOSING_DIR = (1.0, 0.0, 0.0)

    def __init__(self, *args, robot_uids="panda", spawn_every: int = 140,
                 belt_step: float = 0.0015, dwell_steps: int = 1600,
                 recycle_steps: int = 2000, **kwargs):
        self.spawn_every = spawn_every       # 入场节拍（sim 步）
        self.belt_step = belt_step           # 皮带速度（米/sim 步）
        # 工位保持（station hold）：dwell_steps 只是无人处理时的兜底放行时长；
        # 监控系统对不匹配零件调用 release_station() 显式放行（工业 PLC 语义）
        self.dwell_steps = dwell_steps
        self.recycle_steps = recycle_steps   # 入盒零件回收（"转运"）时长
        self._tick = 0
        self._spawn_queue: deque[str] = deque(SPAWN_ORDER)
        self._states: dict[str, dict] = {}   # pid -> {phase, dwell_left, bin_since}
        # 入料事件：(sim_tick, part_id)，供感知层按入料顺序绑定 track（PLC 语义，非位置作弊）
        self._spawn_events: deque[tuple[int, str]] = deque(maxlen=64)
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ---------------- 相机 ----------------
    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[1.15, -1.2, 0.95], target=[0.0, 0.0, 0.05])
        return [CameraConfig("front_camera", pose, 640, 480, np.pi / 2.5, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        # 全局第三人称：机械臂全身 + 整条产线入画
        pose = sapien_utils.look_at(eye=[1.55, -1.5, 1.3], target=[-0.05, 0.0, 0.05])
        return CameraConfig("render_camera", pose, 640, 480, np.pi / 2.5, 0.01, 100)

    # ---------------- 场景构建 ----------------
    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self)
        self.table_scene.build()
        self.objects: dict[str, object] = {}

        builder = self.scene.create_actor_builder()
        cy = (BELT_Y_RANGE[0] + BELT_Y_RANGE[1]) / 2
        half_len = (BELT_Y_RANGE[1] - BELT_Y_RANGE[0]) / 2
        builder.add_box_collision(half_size=[BELT_X_HALF, half_len, BELT_TOP_Z / 2])
        builder.add_box_visual(
            half_size=[BELT_X_HALF, half_len, BELT_TOP_Z / 2],
            material=sapien.render.RenderMaterial(base_color=[0.25, 0.25, 0.28, 1.0]))
        builder.set_initial_pose(sapien.Pose(p=[BELT_X_CENTER, cy, BELT_TOP_Z / 2]))
        self._belt = builder.build_static(name="belt")

        # 两侧护栏（纯视觉细节；高 2cm，距中心线 ±0.15，夹爪下爪区不受影响）
        rail_mat = sapien.render.RenderMaterial(base_color=[0.55, 0.56, 0.60, 1.0])
        for side in (-1.0, 1.0):
            rb = self.scene.create_actor_builder()
            rb.add_box_visual(half_size=[0.008, half_len, 0.014], material=rail_mat)
            rb.set_initial_pose(sapien.Pose(
                p=[BELT_X_CENTER + side * BELT_X_HALF, cy, BELT_TOP_Z + 0.014]))
            rb.build_static(name=f"belt_rail_{'l' if side < 0 else 'r'}")

        for pid, meta in OBJECT_META.items():
            if "pickable" not in meta["affordances"]:
                continue
            self.objects[pid] = actors.build_cube(
                self.scene, half_size=CUBE_HALF, color=COLOR_RGBA[meta["color"]],
                name=pid, initial_pose=sapien.Pose(p=list(PARK_POS)))

        for bin_id, xy in BIN_LAYOUT.items():
            self.objects[bin_id] = DeskCollaborationEnv._build_bin(
                self, bin_id, COLOR_RGBA[OBJECT_META[bin_id]["color"]], xy)

    # ---------------- 回合初始化 ----------------
    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._tick = 0
            self._spawn_queue = deque(SPAWN_ORDER)
            self._states = {}
            self._spawn_events.clear()
            for pid, meta in OBJECT_META.items():
                if "pickable" not in meta["affordances"]:
                    continue
                xyz = torch.tensor([list(PARK_POS)]).repeat(b, 1)
                q = torch.tensor([[1.0, 0, 0, 0]]).repeat(b, 1)
                self.objects[pid].set_pose(Pose.create_from_pq(xyz, q))

    # ---------------- 世界推进（每 sim 步调用） ----------------
    def on_sim_step(self):
        self._tick += 1
        self._maybe_spawn()

        # 收集在带零件（领头在前）；被抓走/掉落/入盒的自动脱离带控
        on_belt = []
        for pid, st in self._states.items():
            if st["phase"] not in ("approach", "dwell", "pass"):
                continue
            p = self.objects[pid].pose.sp.p
            if not (abs(p[0] - BELT_X_CENTER) <= BELT_X_HALF + 0.03
                    and p[2] <= BELT_TOP_Z + 0.06):
                st["phase"] = "off_belt"   # 被机械臂拿走或掉落
                continue
            on_belt.append((p[1], pid, p, st))
        on_belt.sort(reverse=True)  # y 大者在前

        prev_y = None  # 前车位置（仅对未通过工位的车流限位）
        for y, pid, p, st in on_belt:
            if st["phase"] == "pass":
                new_y = y + self.belt_step
                if new_y > EXIT_Y:  # 出线 → 回收再入队（无限循环）
                    self._park(pid)
                    st["phase"] = "recycled"
                    continue
            elif st["phase"] == "dwell":
                st["dwell_left"] -= 1
                if st["dwell_left"] <= 0:
                    st["phase"] = "pass"
                new_y = y
            else:  # approach：向工位推进，前车限位
                stop = STATION_Y if prev_y is None else min(STATION_Y, prev_y - QUEUE_GAP)
                new_y = min(y + self.belt_step, stop)
                if abs(new_y - STATION_Y) < 1e-9:
                    st["phase"] = "dwell"
                    st["dwell_left"] = self.dwell_steps
            if new_y != y:
                self.objects[pid].set_pose(sapien.Pose(p=[p[0], new_y, p[2]]))
            if st["phase"] in ("approach", "dwell"):
                prev_y = new_y

        self._recycle_binned()

    def _maybe_spawn(self):
        if self._tick % self.spawn_every != 0 or not self._spawn_queue:
            return
        # 入场点被占时顺延（防重叠）
        for pid, st in self._states.items():
            if st["phase"] in ("approach", "dwell", "pass"):
                p = self.objects[pid].pose.sp.p
                if abs(p[1] - SPAWN_Y) < QUEUE_GAP:
                    return
        pid = self._spawn_queue.popleft()
        x = BELT_X_CENTER + float(
            self._episode_rng.uniform(-LATERAL_SCATTER, LATERAL_SCATTER))
        self.objects[pid].set_pose(sapien.Pose(p=[x, SPAWN_Y, PART_Z]))
        self._states[pid] = {"phase": "approach", "dwell_left": 0, "bin_since": None}
        self._spawn_events.append((self._tick, pid))

    def _recycle_binned(self):
        """入盒零件停留一段时间后"转运"回料仓（供无限循环）。"""
        for pid, st in self._states.items():
            if st["phase"] not in ("off_belt",):
                continue
            p = self.objects[pid].pose.sp.p
            in_bin = any(abs(p[0] - bx) < 0.09 and abs(p[1] - by) < 0.09 and p[2] < 0.12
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
        self.objects[pid].set_pose(sapien.Pose(p=list(PARK_POS)))
        self._spawn_queue.append(pid)
        self._states[pid]["bin_since"] = None

    def release_station(self, pid: str) -> bool:
        """显式放行工位上的零件（监控系统判定不匹配规则时调用）。
        仅对正在工位停留的零件生效——排队中的零件不受影响。"""
        st = self._states.get(pid)
        if st and st["phase"] == "dwell":
            st["phase"] = "pass"
            return True
        return False

    def parts_spawned(self) -> int:
        return len(self._states)

    def spawn_events(self) -> list[tuple[int, str]]:
        """只读：最近入场的 (sim_tick, part_id) 列表（上游 PLC 入料信号语义）。"""
        return list(self._spawn_events)

    def recycled_parts(self) -> set[str]:
        """phase=recycled 的零件（已出线/入盒回收，感知应解绑其 track）。"""
        return {pid for pid, st in self._states.items() if st.get("phase") == "recycled"}

    # ---------------- 评估 ----------------
    def evaluate(self):
        return dict(success=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))

    def _get_obs_extra(self, info: dict):
        return dict()
