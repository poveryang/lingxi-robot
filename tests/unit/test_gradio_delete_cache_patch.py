"""UI-SAFE-01：Gradio 6.20 delete_files 并发兼容补丁单测。"""
from __future__ import annotations

import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import gradio.route_utils as route_utils
import pytest

# 仓库根：子进程必须在可导入的检出目录里跑，不能写死某台机器的绝对路径。
_REPO = Path(__file__).resolve().parents[2]

# import 不得安装补丁：先捕获真上游，再加载 app
_REAL_UPSTREAM = route_utils.delete_files_created_by_app

from lingxi.ui import app as ui_app  # noqa: E402
from lingxi.ui.app import (  # noqa: E402
    GRADIO_DELETE_PATCH_VERIFIED,
    install_gradio_delete_cache_patch,
    safe_delete_files_created_by_app,
)


def _restore_upstream() -> None:
    route_utils.delete_files_created_by_app = _REAL_UPSTREAM
    ui_app._GRADIO_DELETE_PATCHED = False
    if hasattr(safe_delete_files_created_by_app, "_lingxi_safe_delete"):
        # 保留标记在函数对象上无妨；上游绑定已恢复
        pass


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def _fake_lstat(ctime: float):
    class Stat:
        st_ctime = ctime

    return Stat()


def _comp(*, keep: set | None = None, cache: Path | str | None = None):
    return SimpleNamespace(
        keep_in_cache=keep or set(),
        GRADIO_CACHE=str(cache) if cache is not None else None,
    )


def test_safe_delete_scope_age_and_keep_in_cache(tmp_path: Path):
    """只删本 Blocks 登记且超龄的文件；keep_in_cache 与未登记路径不受影响。"""
    registered_old = _touch(tmp_path / "reg_old.webp")
    registered_new = _touch(tmp_path / "reg_new.webp")
    kept = _touch(tmp_path / "kept.webp")
    unregistered = _touch(tmp_path / "outside" / "video.mp4")

    now = datetime.now().timestamp()
    ctimes = {
        str(registered_old): now - 200,
        str(registered_new): now - 10,
        str(kept): now - 200,
        str(unregistered): now - 200,
    }

    def lstat(self):
        return _fake_lstat(ctimes[str(self)])

    temp_set = {str(registered_old), str(registered_new), str(kept)}
    blocks = SimpleNamespace(
        blocks={"c1": _comp(keep={str(kept)}, cache=tmp_path)},
        temp_file_sets=[temp_set],
    )
    with patch.object(Path, "lstat", lstat):
        safe_delete_files_created_by_app(blocks, age=120)

    assert not registered_old.exists()
    assert registered_new.exists()
    assert kept.exists()
    assert unregistered.exists()
    assert str(registered_old) not in temp_set
    assert str(registered_new) in temp_set
    assert str(kept) in temp_set


def test_safe_delete_age_none_shutdown_clears_registered(tmp_path: Path):
    a = _touch(tmp_path / "a.webp")
    b = _touch(tmp_path / "b.webp")
    temp_set = {str(a), str(b)}
    blocks = SimpleNamespace(
        blocks={"c1": _comp(cache=tmp_path)},
        temp_file_sets=[temp_set],
    )
    safe_delete_files_created_by_app(blocks, age=None)
    assert not a.exists() and not b.exists()
    assert len(temp_set) == 0
    assert tmp_path.exists(), "shutdown 也不得删缓存根"


def test_safe_delete_concurrent_mutation_no_throw(tmp_path: Path):
    """并发向 temp_set add 时遍历不得抛 Set changed size；仅登记文件可被删。"""
    files = [_touch(tmp_path / f"f{i}.webp") for i in range(40)]
    temp_set: set[str] = {str(p) for p in files}
    unregistered = _touch(tmp_path / "nope.mp4")
    blocks = SimpleNamespace(
        blocks={"c1": _comp(cache=tmp_path)},
        temp_file_sets=[temp_set],
    )

    now = datetime.now().timestamp()

    def lstat(self):
        p = str(self)
        if "/live/" in p:
            return _fake_lstat(now)
        return _fake_lstat(now - 200)

    stop = threading.Event()
    errors: list[BaseException] = []

    def mutator():
        i = 0
        while not stop.is_set():
            p = _touch(tmp_path / "live" / f"n{i}.webp")
            temp_set.add(str(p))
            i += 1
            time.sleep(0.0005)

    th = threading.Thread(target=mutator, daemon=True)
    th.start()
    time.sleep(0.01)
    try:
        with patch.object(Path, "lstat", lstat):
            for _ in range(30):
                safe_delete_files_created_by_app(blocks, age=120)
                time.sleep(0.002)
    except Exception as e:  # noqa: BLE001
        errors.append(e)
    finally:
        stop.set()
        th.join(timeout=2)

    assert errors == []
    assert unregistered.exists()
    assert tmp_path.exists()


def test_install_gradio_delete_cache_patch_idempotent_and_module_global():
    _restore_upstream()
    assert route_utils.delete_files_created_by_app is _REAL_UPSTREAM
    first = install_gradio_delete_cache_patch()
    assert first is True
    second = install_gradio_delete_cache_patch()
    assert second is False
    fn = route_utils.delete_files_created_by_app
    assert getattr(fn, "_lingxi_safe_delete", False) is True
    assert fn is safe_delete_files_created_by_app
    assert ui_app._GRADIO_DELETE_PATCHED is True


def test_import_app_does_not_patch_route_utils():
    """纯 import lingxi.ui.app 不得修改 gradio.route_utils（子进程验证）。"""
    code = (
        "import gradio.route_utils as r\n"
        "before = r.delete_files_created_by_app\n"
        "import lingxi.ui.app as app\n"
        "after = r.delete_files_created_by_app\n"
        "assert after is before\n"
        "assert getattr(after, '_lingxi_safe_delete', False) is False\n"
        "assert app._GRADIO_DELETE_PATCHED is False\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout


def test_build_app_installs_patch_explicitly(monkeypatch):
    """build_app 在创建 Blocks 前显式安装。"""
    _restore_upstream()
    calls: list[str] = []
    real_install = ui_app.install_gradio_delete_cache_patch

    def wrap_install():
        calls.append("install")
        return real_install()

    monkeypatch.setattr(ui_app, "install_gradio_delete_cache_patch", wrap_install)

    class FakeBlocks:
        def __init__(self, *a, **k):
            calls.append("blocks")
            self.delete_cache = k.get("delete_cache")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FakeTimer:
        def __init__(self, interval):
            pass

        def tick(self, *a, **kw):
            return MagicMock()

    stub = MagicMock()
    stub.spec = SimpleNamespace(cn_name="桌面协作", ui_hint="h")
    stub.camera_frame.return_value = None
    stub.percep_frame.return_value = None
    stub.aux_frame.return_value = None
    stub.aux_choice.return_value = "RGBD 检测"
    stub.aux_label.return_value = "RGBD 检测相机（上：检测｜下：深度）"
    stub.status_text.return_value = "s"
    stub.training_ui.return_value = (0.0, "训练尚未开始")
    stub.learning_panel_ui.return_value = {
        "phase": "empty", "message": "无可学习对象", "collect": False,
        "cancel": False, "train": False, "cloud": None,
        "coverage": "", "train_percent": 0.0,
        "objects": [], "selected": None,
        "recollect": False,
    }
    stub.chat_log = []
    stub.tick.return_value = ([], None, "s", None, None, stub.aux_label.return_value, "RGBD 检测")
    stub.set_aux_mode.return_value = (None, stub.aux_label.return_value, "RGBD 检测")

    monkeypatch.setattr(ui_app, "LingxiApp", lambda seed=42: stub)
    monkeypatch.setattr(ui_app.gr, "Blocks", FakeBlocks)
    monkeypatch.setattr(ui_app.gr, "Timer", FakeTimer)
    for name in (
        "Markdown", "Dropdown", "Image", "Column", "Row", "Button",
            "Audio", "Textbox", "Accordion", "Chatbot", "HTML", "Slider", "Radio",
    ):
        monkeypatch.setattr(ui_app.gr, name, MagicMock())

    from lingxi.ui.app import build_app

    build_app(seed=0)
    assert calls[0] == "install"
    assert "blocks" in calls
    assert calls.index("install") < calls.index("blocks")
    assert getattr(route_utils.delete_files_created_by_app, "_lingxi_safe_delete", False)


def test_install_ok_on_verified_gradio_6200():
    """已核验的 6.20.0 + 上游形态：正常安装。"""
    import gradio

    _restore_upstream()
    assert gradio.__version__ == GRADIO_DELETE_PATCH_VERIFIED
    assert install_gradio_delete_cache_patch() is True
    assert route_utils.delete_files_created_by_app is safe_delete_files_created_by_app


def test_install_rejects_non_verified_gradio_version(monkeypatch):
    import gradio

    _restore_upstream()
    monkeypatch.setattr(gradio, "__version__", "9.9.9")
    with pytest.raises(RuntimeError, match="compatibility patch was NOT installed"):
        install_gradio_delete_cache_patch()
    assert route_utils.delete_files_created_by_app is _REAL_UPSTREAM
    _restore_upstream()


def test_install_rejects_unexpected_upstream_function():
    def bogus(blocks, age=None):
        return None

    bogus.__module__ = "somewhere.else"
    bogus.__name__ = "delete_files_created_by_app"
    _restore_upstream()
    route_utils.delete_files_created_by_app = bogus
    ui_app._GRADIO_DELETE_PATCHED = False
    try:
        with pytest.raises(RuntimeError, match="compatibility patch was NOT installed"):
            install_gradio_delete_cache_patch()
        assert route_utils.delete_files_created_by_app is bogus
    finally:
        _restore_upstream()


def test_artifacts_videos_not_in_temp_sets_and_not_deleted(tmp_path: Path):
    """录像落在 artifacts/videos：不在 temp_file_sets，safe_delete 不得删。"""
    videos = tmp_path / "artifacts" / "videos"
    clip = _touch(videos / "demo.mp4")
    cache = tmp_path / "gradio_cache"
    reg = _touch(cache / "hash1" / "frame.webp")

    now = datetime.now().timestamp()
    temp_set = {str(reg)}
    assert str(clip) not in temp_set
    blocks = SimpleNamespace(
        blocks={"c1": _comp(cache=cache)},
        temp_file_sets=[temp_set],
    )
    with patch.object(Path, "lstat", lambda self: _fake_lstat(now - 200)):
        safe_delete_files_created_by_app(blocks, age=120)

    assert not reg.exists()
    assert clip.exists(), "artifacts/videos 未登记则不得删除"
    assert videos.exists()


def test_safe_delete_does_not_scan_tmp_gradio_tree(tmp_path: Path, monkeypatch):
    """实现不得 rglob 临时根；只处理登记路径。"""
    walked: list[str] = []
    real_rglob = Path.rglob

    def spy_rglob(self, *a, **k):
        walked.append(str(self))
        return real_rglob(self, *a, **k)

    monkeypatch.setattr(Path, "rglob", spy_rglob)
    f = _touch(tmp_path / "only.webp")
    now = datetime.now().timestamp()
    blocks = SimpleNamespace(
        blocks={"c1": _comp(cache=tmp_path)},
        temp_file_sets=[{str(f)}],
    )
    with patch.object(Path, "lstat", lambda self: _fake_lstat(now - 200)):
        safe_delete_files_created_by_app(blocks, age=120)
    assert walked == []
    assert not f.exists()
    assert tmp_path.exists()


def test_safe_delete_preserves_cache_root_when_file_directly_in_empty_root(tmp_path: Path):
    """登记文件直接位于唯一空缓存根：删文件后 root 必须仍存在（不得 rmdir 根）。"""
    root = tmp_path / "gradio_cache_root"
    root.mkdir()
    alone = _touch(root / "alone.webp")
    assert list(root.iterdir()) == [alone]

    now = datetime.now().timestamp()
    temp_set = {str(alone)}
    blocks = SimpleNamespace(
        blocks={"img": _comp(cache=root)},
        temp_file_sets=[temp_set],
    )
    with patch.object(Path, "lstat", lambda self: _fake_lstat(now - 200)):
        safe_delete_files_created_by_app(blocks, age=120)

    assert not alone.exists()
    assert root.exists(), "缓存根即使变空也不得删除"
    assert root.is_dir()
    assert str(alone) not in temp_set


def test_safe_delete_rmdir_hash_empty_parent_under_cache_root(tmp_path: Path):
    """hash 空 parent 可删；非空/未登记/keep/root 保留；无 GRADIO_CACHE 时不删目录。"""
    root = tmp_path / "gradio_root"
    root.mkdir()
    empty_parent = root / "hash_empty"
    old = _touch(empty_parent / "old.webp")
    nonempty = root / "hash_full"
    sibling = _touch(nonempty / "sibling.webp")
    old_full = _touch(nonempty / "old_full.webp")
    keep_parent = root / "hash_keep"
    kept = _touch(keep_parent / "kept.webp")
    unre_parent = root / "hash_unreg"
    unregistered = _touch(unre_parent / "video.mp4")

    now = datetime.now().timestamp()
    ctimes = {
        str(old): now - 200,
        str(old_full): now - 200,
        str(kept): now - 200,
        str(sibling): now - 200,
        str(unregistered): now - 200,
    }

    def lstat(self):
        return _fake_lstat(ctimes[str(self)])

    temp_set = {str(old), str(old_full), str(kept)}
    blocks = SimpleNamespace(
        blocks={"c1": _comp(keep={str(kept)}, cache=root)},
        temp_file_sets=[temp_set],
    )
    with patch.object(Path, "lstat", lstat):
        safe_delete_files_created_by_app(blocks, age=120)

    assert not old.exists()
    assert not empty_parent.exists(), "空直接 hash parent 应被 rmdir"
    assert root.exists(), "绝不可删缓存根"
    assert not old_full.exists()
    assert sibling.exists() and nonempty.exists(), "非空 parent 保留"
    assert kept.exists() and keep_parent.exists(), "keep 及其 parent 保留"
    assert unregistered.exists() and unre_parent.exists(), "未登记路径保留"
    assert str(kept) in temp_set
    assert str(old) not in temp_set
    assert str(old_full) not in temp_set

    # 无可识别缓存根 → 保守不删目录（即使 parent 空）
    root2 = tmp_path / "no_cache_attr"
    root2.mkdir()
    orphan_parent = root2 / "hash_orphan"
    orphan = _touch(orphan_parent / "x.webp")
    temp2 = {str(orphan)}
    blocks2 = SimpleNamespace(blocks={"c": _comp()}, temp_file_sets=[temp2])
    with patch.object(Path, "lstat", lambda self: _fake_lstat(now - 200)):
        safe_delete_files_created_by_app(blocks2, age=120)
    assert not orphan.exists()
    assert orphan_parent.exists(), "无 GRADIO_CACHE 时不 rmdir"
    assert root2.exists()


def test_safe_delete_file_not_found_only_swallowed(tmp_path: Path):
    """与上游一致：仅吞 FileNotFoundError；其它 OSError 上抛。"""
    missing = tmp_path / "gone" / "x.webp"
    temp_set = {str(missing)}
    blocks = SimpleNamespace(
        blocks={"c1": _comp(cache=tmp_path)},
        temp_file_sets=[temp_set],
    )
    safe_delete_files_created_by_app(blocks, age=None)
    assert str(missing) in temp_set  # 未成功 remove，不从 set 剔除

    bad = _touch(tmp_path / "perm" / "y.webp")
    temp_set2 = {str(bad)}
    blocks2 = SimpleNamespace(
        blocks={"c1": _comp(cache=tmp_path)},
        temp_file_sets=[temp_set2],
    )
    now = datetime.now().timestamp()

    def boom_remove(path):
        raise PermissionError("denied")

    with patch.object(Path, "lstat", lambda self: _fake_lstat(now - 200)):
        with patch("os.remove", boom_remove):
            try:
                safe_delete_files_created_by_app(blocks2, age=120)
                raised = False
            except PermissionError:
                raised = True
    assert raised is True
    assert bad.exists()
