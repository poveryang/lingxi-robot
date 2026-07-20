"""pytest 钩子：非 stage_g 测试用 groundtruth 感知，并在用例间释放 GPU。"""

from __future__ import annotations

import gc
import os

import pytest


@pytest.fixture(autouse=True)
def _test_env_and_gpu_cleanup(request):
    """避免 rgbd_model 在 slow 套件中反复加载 YOLO 导致后续 SAPIEN 渲染初始化失败。"""
    nodeid = request.node.nodeid
    need_model = "test_stage_g" in nodeid
    old_perc = os.environ.get("LINGXI_PERCEPTION")
    if not need_model:
        os.environ["LINGXI_PERCEPTION"] = "groundtruth"
    yield
    if not need_model:
        if old_perc is None:
            os.environ.pop("LINGXI_PERCEPTION", None)
        else:
            os.environ["LINGXI_PERCEPTION"] = old_perc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass
