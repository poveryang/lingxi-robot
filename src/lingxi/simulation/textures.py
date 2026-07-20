"""程序化背景纹理（numpy 生成，无外部依赖，缓存到 assets/textures/）。

目的：把两个场景默认的"灰格子虚空地面"换成有生活/工业质感的贴图——
桌面用暖色木地板、流水线用水泥地。可平铺（周期噪声），512×512 足够。

用法：`ground_texture("wood_floor")` 返回 PNG 路径，喂给 SAPIEN
build_ground(texture_file=...) 或 RenderMaterial.base_color_texture。
首次调用生成并落盘，之后命中缓存。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

_TEX_DIR = Path(__file__).resolve().parents[3] / "assets" / "textures"
_SIZE = 512


def _rng(name: str) -> np.random.Generator:
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed)


def _tileable_noise(rng: np.random.Generator, size: int, scale: int) -> np.ndarray:
    """低频可平铺噪声：在 scale×scale 格点采样后周期性放大到 size×size。"""
    lo = rng.random((scale, scale))
    # 周期性双线性上采样（用 wrap 保证四边接缝无痕）
    idx = np.linspace(0, scale, size, endpoint=False)
    i0 = np.floor(idx).astype(int) % scale
    i1 = (i0 + 1) % scale
    f = (idx - np.floor(idx))[:, None]
    rows = lo[i0] * (1 - f) + lo[i1] * f
    j0 = np.floor(idx).astype(int) % scale
    j1 = (j0 + 1) % scale
    g = (idx - np.floor(idx))[None, :]
    return rows[:, j0] * (1 - g) + rows[:, j1] * g


def _fbm(name: str, size: int, octaves=(4, 8, 16, 32), weights=(0.5, 0.25, 0.15, 0.1)):
    rng = _rng(name)
    out = np.zeros((size, size))
    for sc, w in zip(octaves, weights):
        out += w * _tileable_noise(rng, size, sc)
    return (out - out.min()) / (out.ptp() + 1e-9)


def _wood_floor(size: int) -> np.ndarray:
    """暖色横向木地板：板缝 + 木纹条纹 + 噪声。"""
    rng = _rng("wood_floor")
    y = np.linspace(0, 1, size)[:, None] * np.ones((1, size))
    x = np.linspace(0, 1, size)[None, :] * np.ones((size, 1))
    plank_h = 6                                   # 6 块横板
    plank_id = np.floor(y * plank_h)
    # 每块板色调微扰
    tone = _rng("wood_tone").random(plank_h + 1)[plank_id.astype(int)]
    grain = np.sin((x * 26 + tone * 5 + _fbm("wood_grain", size) * 2.2) * np.pi)
    grain = 0.5 + 0.5 * grain
    plank_line = (np.abs((y * plank_h) % 1 - 0.0) < 0.010).astype(float)
    base = np.array([0.62, 0.47, 0.33])           # 浅暖木（比桌面浅，制造对比）
    img = base[None, None] * (0.82 + 0.22 * grain[..., None])
    img *= (0.92 + 0.12 * tone[..., None])
    img *= (1 - 0.5 * plank_line[..., None])       # 板缝压暗
    img += (_fbm("wood_fine", size)[..., None] - 0.5) * 0.04
    return np.clip(img, 0, 1)


def _concrete(size: int) -> np.ndarray:
    """工业水泥地：冷灰 + 斑驳 + 稀疏污渍。"""
    base = np.array([0.42, 0.43, 0.45])
    mottle = _fbm("concrete", size)
    stain = (_fbm("concrete_stain", size) ** 3) * 0.25
    img = base[None, None] * (0.85 + 0.3 * mottle[..., None]) - stain[..., None]
    # 细颗粒
    img += (_rng("concrete_grain").random((size, size, 1)) - 0.5) * 0.03
    return np.clip(img, 0, 1)


def _rubber_belt(size: int) -> np.ndarray:
    """深色橡胶带面：横向棱纹 + 细噪声。"""
    x = np.linspace(0, 1, size)[None, :] * np.ones((size, 1))
    ribs = 0.5 + 0.5 * np.sin(x * 60 * np.pi)
    base = np.array([0.13, 0.13, 0.15])
    img = base[None, None] * (0.8 + 0.5 * ribs[..., None])
    img += (_fbm("rubber", size)[..., None] - 0.5) * 0.02
    return np.clip(img, 0, 1)


def _brushed_metal(size: int) -> np.ndarray:
    """拉丝金属台面：横向细纹 + 冷灰。"""
    streak = _rng("metal").random((1, size)) * np.ones((size, 1))
    base = np.array([0.55, 0.57, 0.60])
    img = base[None, None] * (0.85 + 0.25 * streak[..., None])
    img += (_fbm("metal_fbm", size)[..., None] - 0.5) * 0.02
    return np.clip(img, 0, 1)


_GENERATORS = {
    "wood_floor": _wood_floor,
    "concrete": _concrete,
    "rubber_belt": _rubber_belt,
    "brushed_metal": _brushed_metal,
}


def ground_texture(name: str, size: int = _SIZE) -> str:
    """返回纹理 PNG 路径（首次生成并缓存）。"""
    import imageio.v2 as iio

    _TEX_DIR.mkdir(parents=True, exist_ok=True)
    path = _TEX_DIR / f"{name}.png"
    if not path.exists():
        img = (_GENERATORS[name](size) * 255).astype(np.uint8)
        iio.imwrite(path, img)
    return str(path)
