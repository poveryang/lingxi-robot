"""仓库内运行时基础权重目录（非 cwd 假设）。

根目录散落的 YOLO / MobileCLIP 权重统一放在
``artifacts/runtime-assets/``。业务代码应通过本模块的绝对路径引用；
Ultralytics 内部对 ``mobileclip_blt.ts`` 的相对查找通过一次性 patch
解析到同一目录，避免依赖进程 cwd，也不触发重新下载。
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_ASSETS = REPO_ROOT / "artifacts" / "runtime-assets"

YOLOE_WEIGHTS = RUNTIME_ASSETS / "yoloe-11s-seg.pt"
YOLO11S_SEG_WEIGHTS = RUNTIME_ASSETS / "yolo11s-seg.pt"
YOLO26N_WEIGHTS = RUNTIME_ASSETS / "yolo26n.pt"
MOBILECLIP_TS = RUNTIME_ASSETS / "mobileclip_blt.ts"

_ASSET_NAMES = frozenset(
    {
        YOLOE_WEIGHTS.name,
        YOLO11S_SEG_WEIGHTS.name,
        YOLO26N_WEIGHTS.name,
        MOBILECLIP_TS.name,
    }
)

_patched = False


def resolve_runtime_asset(name_or_path: str | Path) -> Path:
    """把相对文件名解析到 runtime-assets；已是绝对/存在路径则原样返回。"""
    path = Path(name_or_path)
    if path.is_file():
        return path.resolve()
    candidate = RUNTIME_ASSETS / path.name
    if candidate.is_file():
        return candidate.resolve()
    return path


def ensure_ultralytics_runtime_assets() -> None:
    """让 Ultralytics ``attempt_download_asset`` 优先命中 runtime-assets。

    不修改用户全局 settings.json，不下载新权重。
    """
    global _patched
    if _patched:
        return
    from ultralytics.utils import downloads as _downloads

    original = _downloads.attempt_download_asset

    def _attempt(file, *args, **kwargs):  # noqa: ANN001
        path = Path(str(file))
        if path.name in _ASSET_NAMES:
            local = RUNTIME_ASSETS / path.name
            if local.is_file():
                return str(local.resolve())
        if path.is_file():
            return str(path)
        return original(file, *args, **kwargs)

    _downloads.attempt_download_asset = _attempt  # type: ignore[assignment]
    _patched = True
