#!/usr/bin/env python
"""环境自检：确认 headless GPU 服务器满足 ManiSkill 3 运行条件。

用法：uv run python scripts/check_environment.py
每项检查独立执行，全部通过则退出码为 0。
"""

from __future__ import annotations

import shutil
import subprocess
import sys

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str):
    def deco(fn):
        def wrapper():
            try:
                detail = fn() or ""
                RESULTS.append((name, True, detail))
            except Exception as e:  # noqa: BLE001 - 自检脚本需要兜住一切异常
                RESULTS.append((name, False, f"{type(e).__name__}: {e}"))

        return wrapper

    return deco


@check("Python 版本 >= 3.11")
def check_python():
    assert sys.version_info >= (3, 11), sys.version
    return sys.version.split()[0]


@check("NVIDIA 驱动 (nvidia-smi)")
def check_driver():
    assert shutil.which("nvidia-smi"), "nvidia-smi 不在 PATH 中"
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        text=True,
    )
    return out.strip().replace("\n", "; ")


@check("PyTorch CUDA 可用")
def check_torch():
    import torch

    assert torch.cuda.is_available(), "torch.cuda.is_available() 为 False"
    return f"torch {torch.__version__}, {torch.cuda.device_count()} GPUs"


@check("Vulkan ICD (NVIDIA)")
def check_vulkan():
    from pathlib import Path

    icd = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
    assert icd.exists(), f"{icd} 不存在"
    return str(icd)


@check("SAPIEN 离屏渲染（创建场景 + 相机拍照）")
def check_sapien_render():
    import numpy as np
    import sapien

    scene = sapien.Scene()
    scene.add_ground(0)
    cam = scene.add_camera(name="probe", width=64, height=64, fovy=1.0, near=0.01, far=10)
    cam.set_local_pose(sapien.Pose([0, 0, 1]))
    scene.step()
    scene.update_render()
    cam.take_picture()
    rgba = cam.get_picture("Color")
    assert isinstance(rgba, np.ndarray) and rgba.shape == (64, 64, 4), rgba.shape
    return f"sapien {sapien.__version__}, 渲染输出 {rgba.shape}"


@check("ManiSkill 环境创建 (PickCube-v1)")
def check_maniskill():
    import gymnasium as gym
    import mani_skill  # noqa: F401 - 注册环境
    import mani_skill.envs  # noqa: F401

    env = gym.make("PickCube-v1", obs_mode="rgbd", render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    env.close()
    import mani_skill as ms

    return f"mani_skill {ms.__version__}, render frame shape {tuple(frame.shape)}"


def main() -> int:
    for fn in [check_python, check_driver, check_torch, check_vulkan, check_sapien_render, check_maniskill]:
        fn()

    ok = True
    for name, passed, detail in RESULTS:
        mark = "✅" if passed else "❌"
        print(f"{mark} {name}" + (f" — {detail}" if detail else ""))
        ok = ok and passed
    print("\n环境自检" + ("全部通过 ✅" if ok else "存在失败项 ❌"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
