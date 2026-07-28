"""PACKAGE-03：右侧状态面板在 package 场景的展示。"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from lingxi.scene.catalog import PACKAGE_IDS, is_ng
from lingxi.ui.app import LingxiApp


def test_status_panel_desk_path_keeps_existing_output_semantics():
    snapshot = [
        {
            "id": "safe_can_01",
            "attributes": {"weight": "heavy", "mass_kg": 0.4085},
            "state": {"grasped": False, "inside": None},
        },
        {
            "id": "plate_01",
            "attributes": {"fragile": True, "mass_kg": 0.5680},
            "state": {"grasped": False, "inside": None},
        },
    ]
    orch = SimpleNamespace(snapshot=lambda: snapshot)

    text = LingxiApp._status_from_orch(object(), orch)

    assert "- 罐头：⚠重" in text
    assert "- 盘子：⚠易碎" in text
    assert "质检统计" not in text
    assert "本地语音识别就绪" not in text
    assert "本地语言模型就绪" not in text


def test_status_panel_package_includes_counts_trace_id_and_ng():
    ng_oid = next(oid for oid in PACKAGE_IDS if is_ng(oid))
    ok_oid = next(oid for oid in PACKAGE_IDS if not is_ng(oid))
    ng_trace_id = f"PKG-{int(ng_oid.split('_')[-1]):03d}"
    ok_trace_id = f"PKG-{int(ok_oid.split('_')[-1]):03d}"
    app = SimpleNamespace(spec=SimpleNamespace(key="package"), llm=None)
    orch = SimpleNamespace(
        snapshot=lambda: [],
        trace_records=[
            {
                "object_id": ok_oid,
                "routed_bin": "ok_bin_01",
                "photo_path": "/tmp/not-exists-package-01.png",
            },
            {
                "object_id": ng_oid,
                "routed_bin": "ng_bin_01",
                "photo_path": None,
            },
        ],
    )

    text = LingxiApp._status_from_orch(app, orch)

    assert "- OK：1" in text
    assert "- NG：1" in text
    assert f"{ok_trace_id}" in text and "OK" in text
    assert f"{ng_trace_id}" in text and "NG" in text
    assert "**逐件追溯**" in text
    assert "系统分配编号" not in text
    assert "实时预览" not in text
    assert "本地语音识别就绪" not in text
    assert "本地语言模型就绪" not in text
    assert "场景对象" not in text
    assert "在线学习" not in text
    assert "<table" in text


def test_status_panel_package_without_trace_data_shows_placeholder():
    app = SimpleNamespace(spec=SimpleNamespace(key="package"), llm=None, asr=None)
    orch = SimpleNamespace(snapshot=lambda: [])

    text = LingxiApp._status_from_orch(app, orch)

    assert "- OK：0" in text
    assert "- NG：0" in text
    assert "暂无已处理成品盒" in text
    assert "暂无实时预览" not in text
    assert "本地语音识别就绪" not in text
    assert "本地语言模型就绪" not in text


def test_status_panel_package_reads_bounded_deque_records():
    ng_oid = next(oid for oid in PACKAGE_IDS if is_ng(oid))
    app = SimpleNamespace(spec=SimpleNamespace(key="package"), llm=None)
    orch = SimpleNamespace(
        snapshot=lambda: [],
        package_trace_records=deque(
            [
                {
                    "object_id": ng_oid,
                    "routed_bin": "ng_bin_01",
                    "photo_path": None,
                }
            ],
            maxlen=64,
        ),
    )
    text = LingxiApp._status_from_orch(app, orch)
    assert "- NG：1" in text
    assert "PKG-" in text


def test_status_panel_visibility_and_titles_per_scene():
    desk_app = SimpleNamespace(spec=SimpleNamespace(key="desk"))
    package_app = SimpleNamespace(spec=SimpleNamespace(key="package"))
    conveyor_app = SimpleNamespace(spec=SimpleNamespace(key="conveyor"))
    assert LingxiApp._status_panel_visibility(desk_app) == (True, True)
    # Gradio："hidden" 不占布局；conveyor/package 均隐藏在线学习
    assert LingxiApp._status_panel_visibility(package_app) == (True, "hidden")
    assert LingxiApp._status_panel_visibility(conveyor_app) == (True, "hidden")
    assert LingxiApp._status_panel_title(desk_app) == "### 场景对象"
    assert LingxiApp._status_panel_title(package_app) == "### 质检追溯"
    assert LingxiApp._status_panel_title(conveyor_app) == "### 分拣料盒"


def test_status_panel_conveyor_shows_bin_counts_by_type():
    asr = SimpleNamespace(ui_status=lambda: "本地语音识别就绪")
    app = SimpleNamespace(spec=SimpleNamespace(key="conveyor"), llm=None, asr=asr)
    orch = SimpleNamespace(
        snapshot=lambda: [
            {"id": "part_padlock_01", "state": {"inside": "defect_bin_01"}},
            {"id": "part_padlock_02", "state": {"inside": "defect_bin_01"}},
            {"id": "part_clamp_01", "state": {"inside": "good_bin_01"}},
            {"id": "part_clamp_02", "state": {"inside": None}},
            {"id": "defect_bin_01", "state": {}},
            {"id": "good_bin_01", "state": {}},
        ]
    )
    text = LingxiApp._status_from_orch(app, orch)
    assert "**物料盒（左）** · 2 件" in text
    assert "- 挂锁 ×2" in text
    assert "**物料盒（右）** · 1 件" in text
    assert "- 夹钳" in text
    assert "本地语音识别就绪" not in text
    assert "本地语言模型就绪" not in text
    assert "废料盒" not in text and "成品盒" not in text
    assert "场景对象" not in text
    assert "质检统计" not in text


def test_status_panel_conveyor_empty_bins_placeholder():
    app = SimpleNamespace(spec=SimpleNamespace(key="conveyor"), llm=None, asr=None)
    orch = SimpleNamespace(snapshot=lambda: [])
    text = LingxiApp._status_from_orch(app, orch)
    assert "**物料盒（左）** · 0 件" in text
    assert "**物料盒（右）** · 0 件" in text
    assert "（空）" in text


def test_event_should_not_speak_grasp_missed():
    from lingxi.execution.orchestrator import ExecEvent

    assert LingxiApp._event_should_speak(
        ExecEvent("retry", "第一次抓取没有成功，我会调整接近位置并重试一次.")
    ) is False
    assert LingxiApp._event_should_speak(
        ExecEvent(
            "plan_failed",
            "第 2 次抓取挂锁未成功。需要你的协助。",
            {"error_code": "grasp_missed"},
        )
    ) is False
    assert LingxiApp._event_should_speak(
        ExecEvent("plan_failed", "运动规划失败。需要你的协助。")
    ) is True


def test_status_panel_package_includes_inspect_only_in_stats_and_preview(tmp_path):
    """纯 inspect 写入 routed_bin=inspect_only，也应进质检统计与逐件追溯图。"""
    ok_oid = next(oid for oid in PACKAGE_IDS if not is_ng(oid))
    ng_oid = next(oid for oid in PACKAGE_IDS if is_ng(oid))
    photo = tmp_path / "inspect.png"
    photo.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    app = SimpleNamespace(spec=SimpleNamespace(key="package"), llm=None, asr=None)
    orch = SimpleNamespace(
        snapshot=lambda: [],
        trace_records=[
            {
                "object_id": ok_oid,
                "routed_bin": "inspect_only",
                "photo_path": str(photo),
            },
            {
                "object_id": ng_oid,
                "routed_bin": "inspect_only",
                "photo_path": None,
            },
        ],
    )

    text = LingxiApp._status_from_orch(app, orch)

    assert "- OK：1" in text
    assert "- NG：1" in text
    assert "PKG-" in text
    assert "**逐件追溯**" in text
    assert "实时预览" not in text
    assert "系统分配编号" not in text
    assert "<table" in text
    assert "inspect_only" not in text or "OK" in text  # 展示用 OK/NG，不暴露内部 bin 名
    assert f"/gradio_api/file={photo.as_posix()}" in text


def test_package_aux_preview_falls_back_to_front_raw_when_no_viz_frame():
    app = LingxiApp.__new__(LingxiApp)
    app.spec = SimpleNamespace(key="package")
    app._status_from_orch = MagicMock(return_value="ok")  # type: ignore[method-assign]
    app._read_still_current = MagicMock(return_value=True)  # type: ignore[method-assign]

    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    front_preview = np.full((48, 32, 3), 9, dtype=np.uint8)
    session = SimpleNamespace(
        get_frame_view=lambda: (frame, 5),
        get_front_rgbd_preview_view=lambda: (front_preview, 5),
        world=SimpleNamespace(),
    )
    orch = SimpleNamespace()
    app._capture_read_refs = MagicMock(  # type: ignore[method-assign]
        return_value=("ok", 5, session, orch, None)
    )

    out_frame, out_status, out_percep = app._read_view_bundle()
    assert out_status == "ok"
    assert out_frame is frame
    assert out_percep is front_preview
