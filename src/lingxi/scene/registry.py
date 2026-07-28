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
    # 播报风格：detailed=逐步骤播报；concise=只保留关键结果。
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
        description=(
            "桌面场景：果冻盒、香蕉、苹果、午餐肉罐头和不可抓取的盘子，"
            "左边灰色盒子和右边黄色盒子；另有未学会的客座魔方（需 OVD 确认后才能操作，"
            "演示绑定预加载 rubiks_01，非通用新物体关联）。"),
        ui_hint="试试：把香蕉放进左边盒子；或说「把魔方/彩色方块放进右边盒子」触发 OVD 确认。",
        narration="concise",
        perception="rgbd_model",
        # guest + 腕部相机：ENROLL-CAP 环拍需要 hand_camera；不改 front/灯光域
        env_kwargs={"guest_object": True, "wrist_camera": True},
    ),
    "conveyor": SceneSpec(
        key="conveyor",
        env_id="ConveyorLine-v1",
        cn_name="工业流水线",
        description=(
            "工业流水线场景：传送带持续送来挂锁（缺陷件）和夹钳/泡棉等合格件，"
            "左边是灰色物料盒，右边是黄色物料盒。用户下达持续分拣规则"
            "（如'把挂锁都放进左边物料盒'）时应视为常驻任务（standing=true）；"
            "说'别再抓挂锁改把夹钳放进右边物料盒'时应原子替换规则（standing_mode=replace）。"),
        ui_hint="试试：把流水线上的挂锁都挑到左边物料盒里（下达后自动持续分拣，可随时说停止）。",
        continuous=True,
        narration="concise",
        # conveyor_hw_v2：VIS-01 r4 冻结前视角采集、独立 holdout 过闸门。
        perception="rgbd_model",
        pickup_zone={"x_min": -0.12, "x_max": 0.28, "y_min": -0.08, "y_max": 0.08},
        env_kwargs={"layout": "v2"},
    ),
    "package": SceneSpec(
        key="package",
        env_id="PackageQC-v1",
        cn_name="成品包装质检",
        description=(
            "成品包装质检场景：左右两个料盒（OK 盒、NG 盒），中间摆放 6 件成品包装。"
            "分拣演示仅使用隐藏 ng 标签，不声称视觉直接识别 NG。"
        ),
        ui_hint="试试：把中间的成品盒放到 OK 盒或 NG 盒。",
        continuous=False,
        narration="concise",
        perception="groundtruth",
        env_kwargs={"wrist_camera": True},
    ),
}


def build_scene(key: str, seed: int = 42, **extra_env_kwargs):
    """构建场景：env + RobotSession（含世界推进回调挂接）。"""
    import gymnasium as gym

    import lingxi.simulation.conveyor_scene  # noqa: F401 - 注册环境
    import lingxi.simulation.desk_scene  # noqa: F401
    import lingxi.simulation.package_scene  # noqa: F401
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
        from pathlib import Path

        from lingxi.perception.dataset import CLASS_NAMES, CONVEYOR_V2_CLASS_NAMES
        from lingxi.perception.world import PerceivedWorldModel
        backend = "model" if perception == "rgbd_model" else "hsv"
        root = Path(__file__).resolve().parents[3]   # src/lingxi/scene → 仓库根
        if spec.key == "conveyor":
            model_path = root / "artifacts/models/conveyor_hw_v2/best.pt"
            class_names = list(CONVEYOR_V2_CLASS_NAMES)
        else:
            model_path = root / "artifacts/models/desk_v4/best.pt"
            class_names = list(CLASS_NAMES)
        session.world = PerceivedWorldModel(
            env, backend=backend, classify_shape=False,
            scene_key=spec.key, model_path=model_path,
            class_names=class_names)
    return spec, env, session
