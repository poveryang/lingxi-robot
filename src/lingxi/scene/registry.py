"""场景注册表：预置场景的元数据与统一构建入口。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SceneSpec:
    key: str
    env_id: str
    cn_name: str
    description: str          # 注入 LLM 上下文的场景说明
    ui_hint: str              # UI 页头提示
    continuous: bool = False  # 动态场景（需要空闲步进推动世界）
    # 播报风格：detailed=逐步骤播报（桌面演示），concise=每件一句结果（流水线，防刷屏）
    narration: str = "detailed"
    # 感知来源：groundtruth=纯真值；rgbd=HSV+深度；rgbd_model=YOLO-seg+深度（桌面）。
    # 环境变量 LINGXI_PERCEPTION 可整体覆盖（演示降级开关）
    perception: str = "groundtruth"
    # 常驻规则的拾取区（检测工位 + 排队位；零件停稳才处理）
    pickup_zone: dict | None = None
    env_kwargs: dict = field(default_factory=dict)


SCENES: dict[str, SceneSpec] = {
    "desk": SceneSpec(
        key="desk",
        env_id="DeskCollaboration-v1",
        cn_name="桌面协作",
        description="桌面场景：红色方块、红色圆柱体、蓝色方块，左边灰色盒子和右边黄色盒子。",
        ui_hint="试试：把红色的东西放进左边盒子；被追问时可以选一个，也可以说\"都移\"。",
        perception="rgbd_model",
    ),
    "conveyor": SceneSpec(
        key="conveyor",
        env_id="ConveyorLine-v1",
        cn_name="工业流水线",
        description=(
            "工业流水线场景：传送带持续送来红色零件（缺陷件）和蓝色零件（合格件），"
            "左边是灰色废料盒，右边是黄色成品盒。用户下达持续分拣规则"
            "（如'把红色零件都放进废料盒'）时应视为常驻任务（standing=true）。"),
        ui_hint="试试：把流水线上的红色零件都挑到废料盒里（下达后自动持续分拣，可随时说停止）。",
        continuous=True,
        narration="concise",
        perception="rgbd",
        # 检测工位（y=0）+ 其后两个排队位；与 conveyor_scene 布局对应
        # 只认领检测工位附近（多规则模式下不匹配零件即时放行，无堵线，无需覆盖排队位）
        # x 覆盖整个带宽（零件横向散布）
        pickup_zone={"x_min": -0.05, "x_max": 0.25, "y_min": -0.08, "y_max": 0.08},
    ),
}


def build_scene(key: str, seed: int = 42, **extra_env_kwargs):
    """构建场景：env + RobotSession（含世界推进回调挂接）。"""
    import gymnasium as gym

    import lingxi.simulation.conveyor_scene  # noqa: F401 - 注册环境
    import lingxi.simulation.desk_scene  # noqa: F401
    from lingxi.execution.session import RobotSession

    spec = SCENES[key]
    env = gym.make(
        spec.env_id,
        obs_mode="none",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        reward_mode="none",
        sim_backend="physx_cpu",
        **{**spec.env_kwargs, **extra_env_kwargs},
    )
    env.reset(seed=seed)
    session = RobotSession(env)
    base = env.unwrapped
    if hasattr(base, "on_sim_step"):
        session.step_listeners.append(base.on_sim_step)
    import os
    perception = os.environ.get("LINGXI_PERCEPTION", spec.perception)
    if perception in ("rgbd", "rgbd_model"):
        from lingxi.perception.world import PerceivedWorldModel
        backend = "model" if perception == "rgbd_model" else "hsv"
        session.world = PerceivedWorldModel(
            env, backend=backend, classify_shape=(spec.key == "desk"),
            scene_key=spec.key)
    return spec, env, session
