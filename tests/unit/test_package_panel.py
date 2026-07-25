"""PACKAGE-03：右侧状态面板在 package 场景的展示。"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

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
    assert f"{ok_trace_id}：OK" in text
    assert f"{ng_trace_id}：NG" in text
    assert "逐件追溯（系统分配编号）" in text
    assert "腕拍照片（2列×3行）" in text
    assert "<table" in text


def test_status_panel_package_without_trace_data_shows_placeholder():
    app = SimpleNamespace(spec=SimpleNamespace(key="package"), llm=None)
    orch = SimpleNamespace(snapshot=lambda: [])

    text = LingxiApp._status_from_orch(app, orch)

    assert "- OK：0" in text
    assert "- NG：0" in text
    assert "暂无已处理成品盒" in text
    assert "暂无腕拍照片" in text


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
