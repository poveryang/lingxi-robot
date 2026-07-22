"""DeskCollaboration-v1：灵犀主演示场景（desk_v4 视觉域）。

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

from lingxi.video import RENDER_SIZE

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
# UI-SEM-01-R4：相对内侧边固定，仅扩指定平面方向；开口延伸量 = 原 BIN_INNER_HALF ×2。
# 元组 (x_neg, x_pos, y_neg, y_pos)；z/墙高/底高不变。
# 左：x负/y正；右：x正/y正；内腔中心 x=home TCP 投影、y 镜像。
BIN_INNER_EXTENTS: dict[str, tuple[float, float, float, float]] = {
    # 左盒：仅 -x / +y
    "left_bin_01": (
        BIN_INNER_HALF * 2, BIN_INNER_HALF, BIN_INNER_HALF, BIN_INNER_HALF * 2),
    # 右盒：仅 +x / +y
    "right_bin_01": (
        BIN_INNER_HALF, BIN_INNER_HALF * 2, BIN_INNER_HALF, BIN_INNER_HALF * 2),
}

# 机械臂 reset/home 末端 TCP 桌面投影（seed=42 实测）；料盒开口内腔中心对齐此 x，
# 并在 y 向以该投影点镜像。仅调平面锚点，不改相机/OBJECT_LAYOUT。
HOME_TCP_XY = (0.012009174562990665, 0.014067091979086399)
# 开口内腔中心相对 home 的 |Δy|（保持与旧 ±0.45 锚点同量级间距）
BIN_CAVITY_Y_HALF_GAP = 0.45


def _bin_layout_aligned_to_home() -> dict[str, tuple[float, float]]:
    """由异极 extents + home TCP 推导锚点，使内腔中心 x 对齐、y 镜像。"""
    hx, hy = HOME_TCP_XY
    g = BIN_CAVITY_Y_HALF_GAP
    out: dict[str, tuple[float, float]] = {}
    for bid, (xn, xp, yn, yp) in BIN_INNER_EXTENTS.items():
        off_x = 0.5 * (xp - xn)
        off_y = 0.5 * (yp - yn)
        cy = hy - g if bid.startswith("left") else hy + g
        out[bid] = (hx - off_x, cy - off_y)
    return out


BIN_LAYOUT = _bin_layout_aligned_to_home()

# 固定布局（x, y）；不含客座（客座由 guest_object 另摆）
OBJECT_LAYOUT = {
    "plate_01": (0.05, 0.0),
    "safe_can_01": (-0.13, -0.19),
    "gelatin_box_01": (0.16, -0.18),
    "banana_01": (0.16, 0.18),
    "apple_01": (-0.16, 0.18),
}
# OVD-01-A：离线枚举选定（闭集误检最低且 YOLOE raw rank≤2）；不改相机/主布局。
# 证据：artifacts/logs/ovd-01-a/{enum_summary.json,repeat5.json}；演示 seed=33。
GUEST_LAYOUT = {"rubiks_01": (-0.02, 0.18)}
GUEST_DEMO_SEED = 33

YCB_IDS = {
    # 003 饼干盒体积过大抓取不稳；009 果冻盒同属食品包装且可稳定抓取
    "gelatin_box_01": "009_gelatin_box",
    "banana_01": "011_banana",
    "apple_01": "013_apple",
    "rubiks_01": "077_rubiks_cube",
    "safe_can_01": "010_potted_meat_can",
    "plate_01": "029_plate",
}

# DESK-SAFE-01 冻结相机；同时作为生产配置与采集域的单一事实来源。
FRONT_CAMERA_EYE = (0.55, 0.0, 0.72)
FRONT_CAMERA_TARGET = (-0.05, 0.0, 0.05)
FRONT_CAMERA_FOV = float(np.pi / 2.5)
FRONT_CAMERA_SIZE = (640, 480)
RENDER_CAMERA_EYE = (0.95, -0.70, 0.78)
RENDER_CAMERA_TARGET = (-0.05, 0.0, 0.06)
RENDER_CAMERA_FOV = 1.2083
RENDER_CAMERA_SIZE = RENDER_SIZE

SPAWN_XY_RANGE = ((-0.18, 0.20), (-0.20, 0.20))
SPAWN_MIN_SEP = 0.0   # 五件闭集+旋转 OBB 下 0.08 无可行解；0 仍禁止 OBB 交叠

from lingxi.scene.catalog import DESK_OBJECTS as OBJECT_META  # noqa: E402


def _read_actor_physics(actor) -> dict:
    """只读 actor 与底层 PhysX 质量/惯量；严禁在此修改物理参数。"""
    actor_mass = None
    try:
        actor_mass = float(np.asarray(actor.mass).reshape(-1)[0])
    except (AttributeError, TypeError, ValueError):
        pass
    component_mass = None
    inertia = None
    for entity in list(getattr(actor, "_objs", ())):
        for component in list(getattr(entity, "components", ())):
            if not hasattr(component, "mass"):
                continue
            component_mass = float(component.mass)
            if hasattr(component, "inertia"):
                inertia = np.asarray(component.inertia, dtype=float).reshape(-1).tolist()
            break
        if component_mass is not None:
            break
    return {
        "actor_mass_kg": actor_mass,
        "physx_component_mass_kg": component_mass,
        "physx_inertia_kg_m2": inertia,
    }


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
    obb_corners_xy,
    ycb_xy_half_extents,
)


COLOR_RGBA = {
    "red": [1.0, 0.1, 0.1, 1.0],
    "blue": [0.1, 0.2, 1.0, 1.0],
    "gray": [0.5, 0.5, 0.55, 1.0],
    "yellow": [0.95, 0.8, 0.1, 1.0],
    "green": [0.1, 0.75, 0.25, 1.0],
}


def _sat_separated(a: np.ndarray, b: np.ndarray, min_gap: float = 0.003) -> bool:
    """正确 SAT：存在一条分离轴且间隙达标即不交叠（desk 专用，不改 conveyor）。"""
    for corners in (a, b):
        for i in range(4):
            edge = corners[(i + 1) % 4] - corners[i]
            axis = np.array([-edge[1], edge[0]], dtype=np.float64)
            norm = float(np.linalg.norm(axis))
            if norm < 1e-9:
                continue
            axis /= norm
            pa, pb = a @ axis, b @ axis
            gap = max(float(pb.min() - pa.max()), float(pa.min() - pb.max()))
            if gap >= min_gap:
                return True
    return False


def _sample_desk_layout(obj_ids, half_ext, rng, jitter: float = 0.025):
    """围绕冻结可达布局抖动并随机 yaw；整组通过 SAT 后才接纳。"""
    for _ in range(2000):
        xys = np.asarray([OBJECT_LAYOUT[oid] for oid in obj_ids], dtype=np.float64)
        xys += rng.uniform(-jitter, jitter, size=xys.shape)
        yaws = rng.uniform(0.0, 2.0 * np.pi, size=len(obj_ids))
        corners = [
            obb_corners_xy(xys[i], half_ext[i][0], half_ext[i][1], yaws[i])
            for i in range(len(obj_ids))
        ]
        if all(_sat_separated(corners[i], corners[j])
               for i in range(len(corners)) for j in range(i + 1, len(corners))):
            return xys, yaws
    raise RuntimeError("desk_v4 冻结布局邻域无法采到无 OBB 交叠布局")


@register_env("DeskCollaboration-v1", max_episode_steps=1_000_000)
class DeskCollaborationEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ("none", "sparse")
    agent: Panda

    def __init__(self, *args, robot_uids="panda", spawn_noise: float = 0.0,
                 wrist_camera: bool = False, random_layout: bool = False,
                 guest_object: bool = False, front_width: int = FRONT_CAMERA_SIZE[0],
                 front_height: int = FRONT_CAMERA_SIZE[1], review_camera: bool = False,
                 **kwargs):
        self.spawn_noise = spawn_noise
        self.wrist_camera = wrist_camera
        self.random_layout = random_layout
        self.guest_object = guest_object
        self.front_width = int(front_width)
        self.front_height = int(front_height)
        self.review_camera = bool(review_camera)
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    def _active_layout(self) -> dict[str, tuple]:
        lay = dict(OBJECT_LAYOUT)
        if self.guest_object:
            lay.update(GUEST_LAYOUT)
        return lay

    @property
    def _default_sensor_configs(self):
        # VIS-01 desk_B_spread_max_reachable 冻结部署域；采集后不得再改。
        pose = sapien_utils.look_at(eye=FRONT_CAMERA_EYE, target=FRONT_CAMERA_TARGET)
        cams = [CameraConfig(
            "front_camera", pose, self.front_width, self.front_height,
            FRONT_CAMERA_FOV, 0.01, 100)]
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
        if self.review_camera:
            review_pose = sapien_utils.look_at(
                eye=RENDER_CAMERA_EYE, target=RENDER_CAMERA_TARGET)
            cams.append(CameraConfig(
                "review_camera", review_pose, *RENDER_CAMERA_SIZE,
                RENDER_CAMERA_FOV, 0.01, 100))
        return cams

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(eye=RENDER_CAMERA_EYE, target=RENDER_CAMERA_TARGET)
        return CameraConfig(
            "render_camera", pose, *RENDER_CAMERA_SIZE, RENDER_CAMERA_FOV, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self)
        self.table_scene.build()
        self._apply_floor()
        self.objects: dict[str, object] = {}
        self.runtime_physics: dict[str, dict] = {}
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
            expected_mass = OBJECT_META[oid].get("mass_kg")
            if expected_mass is not None:
                physics = _read_actor_physics(self.objects[oid])
                self.runtime_physics[oid] = physics
                for key in ("actor_mass_kg", "physx_component_mass_kg"):
                    actual = physics[key]
                    if actual is None or not np.isclose(
                            actual, float(expected_mass), rtol=0.0, atol=1e-6):
                        raise RuntimeError(
                            f"{oid} {key}={actual} 与 catalog mass_kg={expected_mass} 不一致")
        for bin_id, (bx, by) in BIN_LAYOUT.items():
            self.objects[bin_id] = self._build_bin(
                bin_id, COLOR_RGBA[OBJECT_META[bin_id]["color"]], (bx, by),
                extents=BIN_INNER_EXTENTS[bin_id])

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
                   wall_half_h: float | None = None,
                   extents: tuple[float, float, float, float] | None = None):
        """构建料盒。extents=(x_neg,x_pos,y_neg,y_pos) 为相对锚点的内侧开口；
        未传时退回对称 inner_half（流水线复用）。碰撞与视觉同尺寸，禁止仅缩放视觉。"""
        builder = self.scene.create_actor_builder()
        if extents is None:
            inner = BIN_INNER_HALF if inner_half is None else inner_half
            xn = xp = yn = yp = float(inner)
        else:
            xn, xp, yn, yp = (float(v) for v in extents)
        t, fh = BIN_WALL_HALF_T, BIN_FLOOR_HALF_H
        wh = BIN_WALL_HALF_H if wall_half_h is None else wall_half_h
        mat = sapien.render.RenderMaterial(base_color=color)
        # 底面覆盖四墙外沿；墙/底 z 半高保持常量
        outer_xmin, outer_xmax = -(xn + 2 * t), xp + 2 * t
        outer_ymin, outer_ymax = -(yn + 2 * t), yp + 2 * t
        floor_cx = 0.5 * (outer_xmin + outer_xmax)
        floor_cy = 0.5 * (outer_ymin + outer_ymax)
        floor_hx = 0.5 * (outer_xmax - outer_xmin)
        floor_hy = 0.5 * (outer_ymax - outer_ymin)
        wall_z = 2 * fh + wh
        y_span_half = 0.5 * (yn + yp) + 2 * t
        y_span_cy = 0.5 * (yp - yn)
        x_span_half = 0.5 * (xn + xp)
        x_span_cx = 0.5 * (xp - xn)
        parts = [
            ([floor_hx, floor_hy, fh], [floor_cx, floor_cy, fh]),
            ([t, y_span_half, wh], [xp + t, y_span_cy, wall_z]),
            ([t, y_span_half, wh], [-(xn + t), y_span_cy, wall_z]),
            ([x_span_half, t, wh], [x_span_cx, yp + t, wall_z]),
            ([x_span_half, t, wh], [x_span_cx, -(yn + t), wall_z]),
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
                # reset(seed=...) 必须决定布局；holdout 才能审计 120 个独特布局。
                rng = self._episode_rng
                half_ext = [
                    ycb_xy_half_extents(
                        self._ycb_db[YCB_IDS[oid]]["bbox"],
                        self._ycb_db[YCB_IDS[oid]].get("scales", [1.0])[0],
                    )
                    for oid in obj_ids
                ]
                xys_batch, yaws_batch = [], []
                for _ in range(b):
                    xy, yaws = _sample_desk_layout(obj_ids, half_ext, rng)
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
