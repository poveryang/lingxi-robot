#!/usr/bin/env python
"""渲染本地全部 YCB 资产缩略图 + 拼图 + index.md，供桌面/流水线点选。"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import gymnasium as gym
import imageio.v2 as iio
import numpy as np
import sapien
import torch

from mani_skill import ASSET_DIR
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building.actors.ycb import get_ycb_builder
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "artifacts" / "images" / "ycb_gallery"
INFO = ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json"

# 粗分类（按 ID 前缀/关键词）
CATEGORY_HINTS = [
    (("banana", "apple", "lemon", "orange", "pear", "plum", "peach", "strawberry"), "食品-水果"),
    (("can", "bottle", "box", "gelatin", "pudding", "cracker", "sugar", "meat", "mustard", "chef", "tuna", "soup"), "食品-包装"),
    (("cup", "mug", "bowl", "pitcher"), "容器"),
    (("marker", "pen"), "文具"),
    (("clamp", "padlock", "screwdriver", "wrench", "hammer", "scissors", "peg"), "工具/工业"),
    (("ball", "softball", "baseball", "tennis", "rubik", "foam", "brick", "toy"), "玩具/杂物"),
]


def categorize(ycb_id: str) -> str:
    low = ycb_id.lower()
    for keys, name in CATEGORY_HINTS:
        if any(k in low for k in keys):
            return name
    return "其他"


def size_cm(meta: dict) -> tuple[float, float, float]:
    s = meta.get("scales", [1.0])[0]
    b = meta["bbox"]
    return tuple((b["max"][i] - b["min"][i]) * s * 100 for i in range(3))


@register_env("YcbGallery-v1", max_episode_steps=100)
class YcbGalleryEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ("none",)

    def __init__(self, *args, robot_uids="panda", **kwargs):
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[0.35, -0.35, 0.40], target=[0.0, 0.0, 0.05])
        return [CameraConfig("front_camera", pose, 320, 240, np.pi / 2.2, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(eye=[0.45, -0.45, 0.45], target=[0.0, 0.0, 0.04])
        return CameraConfig("render_camera", pose, 320, 240, np.pi / 2.2, 0.01, 100)

    def _load_agent(self, options: dict):
        # 机械臂移远，避免挡镜头
        super()._load_agent(options, sapien.Pose(p=[-1.5, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self)
        self.table_scene.build()
        self._actor = None
        self._ycb_z = 0.05

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            self.table_scene.initialize(env_idx)

    def evaluate(self):
        return dict(success=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))

    def _get_obs_extra(self, info: dict):
        return dict()

    def show_ycb(self, ycb_id: str, meta: dict):
        """替换场上展示物并落稳（旧件挪到场外，避免 remove_actor API 差异）。"""
        if self._actor is not None:
            far = torch.tensor([[5.0, 5.0, 1.0]], device=self.device)
            q0 = torch.tensor([[1.0, 0, 0, 0]], device=self.device)
            self._actor.set_pose(Pose.create_from_pq(far, q0))
        s = meta.get("scales", [1.0])[0]
        z0 = -meta["bbox"]["min"][2] * s + 0.002
        self._ycb_z = z0
        b = get_ycb_builder(self.scene, id=ycb_id)
        b.set_initial_pose(sapien.Pose(p=[0.0, 0.0, z0]))
        self._actor = b.build(name=f"gallery_{ycb_id}")
        xyz = torch.tensor([[0.0, 0.0, z0]], device=self.device)
        q = torch.tensor([[1.0, 0, 0, 0]], device=self.device)
        self._actor.set_pose(Pose.create_from_pq(xyz, q))


def _label_thumb(rgb: np.ndarray, title: str, size_line: str) -> np.ndarray:
    img = rgb.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 36), (20, 20, 20), -1)
    cv2.putText(img, title[:28], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, size_line, (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                (200, 220, 255), 1, cv2.LINE_AA)
    return img


def contact_sheet(paths: list[Path], out: Path, cols: int = 8):
    thumbs = [iio.imread(p) for p in paths]
    h, w = thumbs[0].shape[:2]
    rows = (len(thumbs) + cols - 1) // cols
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, t in enumerate(thumbs):
        r, c = divmod(i, cols)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
    iio.imwrite(out, canvas)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    thumbs_dir = OUT / "thumbs"
    thumbs_dir.mkdir(exist_ok=True)
    db = json.loads(INFO.read_text())
    ids = sorted(db.keys())

    env = gym.make(
        "YcbGallery-v1",
        obs_mode="none",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        reward_mode="none",
        sim_backend="physx_cpu",
    )
    base: YcbGalleryEnv = env.unwrapped
    env.reset(seed=0)

    lines = [
        "# YCB 资产目录（ManiSkill info_pick_v0）",
        "",
        f"共 **{len(ids)}** 件。缩略图见 `thumbs/`，拼图见 `contact_sheet.jpg`。",
        "",
        "| # | ID | 分类 | 尺寸 cm (xyz) | max cm |",
        "|---|----|------|---------------|--------|",
    ]
    thumb_paths: list[Path] = []

    for i, ycb_id in enumerate(ids):
        meta = db[ycb_id]
        sx, sy, sz = size_cm(meta)
        cat = categorize(ycb_id)
        base.show_ycb(ycb_id, meta)
        # 空转几步让渲染稳定
        q = base.agent.robot.get_qpos()[0].cpu().numpy()
        for _ in range(4):
            env.step(np.hstack([q[:7], 1.0]))
        base.scene.update_render()
        sensor = base.scene.sensors["front_camera"]
        sensor.capture()
        obs = sensor.get_obs(rgb=True, depth=False, position=False, segmentation=False)
        rgb = np.asarray(obs["rgb"][0].cpu()).astype(np.uint8)
        title = f"{i:02d} {ycb_id}"
        size_line = f"{sx:.1f}x{sy:.1f}x{sz:.1f}  {cat}"
        labeled = _label_thumb(rgb, title, size_line)
        path = thumbs_dir / f"{ycb_id}.png"
        iio.imwrite(path, labeled)
        thumb_paths.append(path)
        lines.append(
            f"| {i} | `{ycb_id}` | {cat} | {sx:.1f}×{sy:.1f}×{sz:.1f} | {max(sx, sy, sz):.1f} |"
        )
        print(f"[{i+1}/{len(ids)}] {ycb_id}  {cat}  max={max(sx,sy,sz):.1f}cm")

    contact_sheet(thumb_paths, OUT / "contact_sheet.jpg", cols=8)
    (OUT / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    env.close()
    print(f"\n完成 → {OUT}")
    print(f"  contact_sheet.jpg  thumbs/×{len(thumb_paths)}  index.md")


if __name__ == "__main__":
    main()
