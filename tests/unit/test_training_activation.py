"""TRAIN-LITE UI 激活闸门：只在本次服务训练通过且重置后切换。"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from lingxi.perception.incremental_training import FINAL_CLASS_ORDER
from lingxi.ui.app import LingxiApp


def _bare_app(controller, world):
    app = LingxiApp.__new__(LingxiApp)
    app.training = controller
    app.session = SimpleNamespace(world=world)
    app.spec = SimpleNamespace(key="desk")
    app.logger = MagicMock()
    app._last_reset_model_message = ""
    return app


def test_reset_gate_activates_pending_weights_once(tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    controller = MagicMock()
    controller.pending_activation.return_value = {
        "activatable": True, "weights_path": str(weights), "reason": "ok",
    }
    controller.activated_weights = None
    world = MagicMock()
    app = _bare_app(controller, world)

    app._apply_training_model_owner(allow_pending=True)

    world.replace_model.assert_called_once_with(str(weights), FINAL_CLASS_ORDER)
    world.set_learned_guest_ids.assert_called_once_with({"rubiks_01"})
    controller.mark_activated.assert_called_once_with(str(weights))
    assert "已启用" in app._last_reset_model_message


def test_activation_load_failure_keeps_old_model_and_is_reported(tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    controller = MagicMock()
    controller.pending_activation.return_value = {
        "activatable": True, "weights_path": str(weights), "reason": "ok",
    }
    controller.activated_weights = None
    world = MagicMock()
    world.replace_model.side_effect = RuntimeError("bad weights")
    app = _bare_app(controller, world)

    app._apply_training_model_owner(allow_pending=True)

    controller.mark_activated.assert_not_called()
    controller.mark_activation_failed.assert_called_once_with("bad weights")
    assert "仍使用原模型" in app._last_reset_model_message


def test_training_ui_does_not_expose_stale_disk_result():
    controller = MagicMock()
    controller.snapshot.return_value = {
        "launched_this_session": False,
        "progress": {"state": "passed", "percent": 100},
        "result": {"passed": True},
    }
    app = LingxiApp.__new__(LingxiApp)
    app.training = controller

    percent, text = app.training_ui()

    assert percent == 0
    assert "尚未开始" in text
    assert "desk_v4" in text


def test_training_ui_passed_shows_quality_and_reset_instruction():
    controller = MagicMock()
    controller.snapshot.return_value = {
        "launched_this_session": True,
        "running": False,
        "activated_weights": None,
        "progress": {
            "state": "passed", "percent": 100, "elapsed_s": 221.2,
            "epoch": 30, "epochs": 30,
        },
        "result": {
            "passed": True, "rubiks_detection_rate": 1.0, "old_map50": 0.995,
        },
    }
    controller.epochs = 30
    app = LingxiApp.__new__(LingxiApp)
    app.training = controller

    percent, text = app.training_ui()

    assert percent == 100
    assert "魔方检出率 100%" in text
    assert "旧类 mAP50 0.995" in text
    assert "重置场景" in text


def test_training_ui_failure_only_shows_first_error_line():
    controller = MagicMock()
    controller.snapshot.return_value = {
        "launched_this_session": True,
        "running": False,
        "activated_weights": None,
        "progress": {
            "state": "failed", "percent": 0, "elapsed_s": 1,
            "epoch": 0, "epochs": 30,
            "error": "ValueError: bad device\nTraceback: very long",
        },
        "result": {"passed": False},
    }
    controller.epochs = 30
    app = LingxiApp.__new__(LingxiApp)
    app.training = controller

    percent, text = app.training_ui()

    assert percent == 0
    assert "ValueError: bad device" in text
    assert "Traceback" not in text
