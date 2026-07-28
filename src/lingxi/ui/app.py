"""灵犀 Gradio 演示界面（阶段 E，体验修复版）。

设计要点（对应用户反馈的四个问题）：
- 服务端持有唯一权威对话记录（chat_log + 锁），所有处理器/定时器都返回全量记录，
  杜绝并发事件互相覆盖导致的消息丢失；
- 不设全局单并发：对话处理（含 LLM 延迟）与画面刷新互不排队，只用锁保护对话状态；
- 画面 Timer（默认 0.15s）纯只读 latest-frame / 带锁快照，queue=False，不跨线程调 render；
- 重置走 session.sync_after_reset()：空转数步刷新物理接触缓存，
  消除 env.reset 后 is_grasping 误报（"以为手里抓着东西"）。
- 全链路 JSONL 日志（obs.JsonlLogger）：llm / dialogue / exec / ui 同一文件。
- UI-SAFE-01：每个场景由单一机器人所有者线程独占 env；切场景/重置在 _switching
  窗口内停旧所有者，由新所有者线程 build/sync/publish 后再开放读取。
"""

from __future__ import annotations

import os
import threading
from collections import deque
from pathlib import Path

import gradio as gr
from lingxi.agent.llm_client import LLMClient
from lingxi.agent.parser import IntentParser
from lingxi.agent.planner import PlanError, make_plan
from lingxi.dialogue.manager import CANCEL_ACK, DialogueManager, _looks_like_cancel
from lingxi.execution.orchestrator import Orchestrator, RobotState
from lingxi.perception.incremental_training import (
    FINAL_CLASS_ORDER,
    TrainingJobController,
)
from lingxi.ui.learning_state import aggregate_learning_state
from lingxi.scene.registry import SCENES, build_scene
from lingxi.obs import new_session_logger
from lingxi.video import UI_IMAGE_FORMAT, UI_TIMER_INTERVAL_S

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
PACKAGE_IMAGE_DIR = (REPO_ROOT / "artifacts" / "images" / "package").resolve()

STATE_CN = {"idle": "空闲", "executing": "执行中", "monitoring": "监控中",
            "paused": "已暂停", "cancelling": "取消中"}

# Gradio 临时媒体缓存：(frequency, age) 秒；只清本 Blocks 登记文件，不动 artifacts/videos
DELETE_CACHE = (60, 120)
TIMER_INTERVAL_S = UI_TIMER_INTERVAL_S

# UI-LEARN-01：单辅助预览只在两个真实相机源之间点选；点云移入在线学习卡。
AUX_MODE_RGBD = "rgbd"
AUX_MODE_WRIST = "wrist"
AUX_MODE_KEYS = (AUX_MODE_RGBD, AUX_MODE_WRIST)
AUX_MODE_CHOICES = ("前置相机", "腕部相机")
AUX_MODE_TO_CHOICE = {
    AUX_MODE_RGBD: "前置相机",
    AUX_MODE_WRIST: "腕部相机",
}
AUX_CHOICE_TO_MODE = {v: k for k, v in AUX_MODE_TO_CHOICE.items()}
AUX_LABELS = {
    AUX_MODE_RGBD: "前置相机（上：检测｜下：深度）",
    AUX_MODE_WRIST: "腕部相机（上：彩色｜下：深度）",
}
# 空态：小幅 2:3 浅底，避免 Gradio Image(None) 的大灰上传占位
_AUX_EMPTY_FRAME = None


def aux_label_for(mode: str) -> str:
    return AUX_LABELS.get(mode, AUX_LABELS[AUX_MODE_RGBD])


def aux_empty_frame():
    """最小清晰空态（2:3 浅底细边），非 Gradio 大灰上传块。"""
    global _AUX_EMPTY_FRAME
    if _AUX_EMPTY_FRAME is None:
        import numpy as np
        h, w = 96, 64
        img = np.full((h, w, 3), 245, dtype=np.uint8)
        img[0, :] = img[-1, :] = img[:, 0] = img[:, -1] = 190
        # 中部淡灰条，提示「无画面」而非上传控件
        img[h // 2 - 1: h // 2 + 2, w // 4: 3 * w // 4] = 210
        _AUX_EMPTY_FRAME = img
    return _AUX_EMPTY_FRAME


def training_progress_html(percent: float) -> str:
    """纯展示进度条；百分比来自训练进程落盘状态，不做平滑或美化。"""
    value = max(0.0, min(100.0, float(percent)))
    return (
        '<div class="training-bar" role="progressbar" '
        f'aria-valuenow="{value:.1f}" aria-valuemin="0" aria-valuemax="100">'
        f'<div class="training-bar-fill" style="width:{value:.1f}%"></div>'
        f'<span>{value:.0f}%</span></div>'
    )


def learning_coverage_html(progress: dict) -> str:
    """采集覆盖辅助条：只展示真实计数，不按时间伪造覆盖。"""
    if not progress:
        return ""
    views_done = int(progress.get("views_done") or 0)
    views_total = int(progress.get("views_total") or 0)
    valid = int(progress.get("valid_frames") or 0)
    faces_value = progress.get("faces_seen") or []
    faces = len(set(faces_value)) if isinstance(faces_value, (list, tuple)) else 0
    ratio = max(0.0, min(1.0, float(progress.get("coverage_ratio") or 0.0)))
    return (
        '<div class="coverage-strip">'
        f'<span>空间覆盖 {ratio:.0%}</span>'
        f'<span>有效视点 {views_done}/{views_total or "—"}</span>'
        f'<span>有效帧 {valid}</span><span>已见面 {faces}</span>'
        '</div>'
    )


# ---------------------------------------------------------------------------
# Gradio 6.20.0 缺陷兼容（UI-SAFE-01 / diag75_20260720_200823）：
# route_utils.delete_files_created_by_app 注释称对 temp_set 做 copy，实际却
# `for file in temp_set` 直接遍历 live set；25Hz 并发请求同时 temp_files.add
# 时抛 RuntimeError("Set changed size during iteration")，定时清理整轮中止。
# 项目侧提供同语义安全实现；仅在 build_app 创建 Blocks 前显式安装（import 无副作用）。
# 版本/上游函数形态不匹配时拒绝安装并 raise，禁止静默继续。
# 不引入大锁、不碰 env 锁；只动本 Blocks 已登记路径；不碰 artifacts/videos。
# ---------------------------------------------------------------------------
GRADIO_DELETE_PATCH_VERIFIED = "6.20.0"
_GRADIO_DELETE_PATCHED = False
# 6.20.0 上游缺陷形态指纹（含 live `for file in temp_set:`）
_UPSTREAM_DELETE_MARKERS = (
    "for file in temp_set:",
    "dont_delete",
    "keep_in_cache",
    "temp_file_sets",
    "os.remove(file)",
    "except FileNotFoundError",
)


def _gradio_cache_roots(blocks) -> set[Path]:
    """从 blocks 各组件 GRADIO_CACHE 收集已知缓存根（resolve 规范化）。"""
    roots: set[Path] = set()
    for component in getattr(blocks, "blocks", {}).values():
        cache = getattr(component, "GRADIO_CACHE", None)
        if not cache:
            continue
        try:
            roots.add(Path(cache).resolve())
        except OSError:
            roots.add(Path(os.path.abspath(str(cache))))
    return roots


def _parent_rmdir_allowed(parent: Path, roots: set[Path]) -> bool:
    """只允许 rmdir：位于已知缓存根之下且 parent 本身不是该根。无根则保守拒绝。"""
    if not roots:
        return False
    try:
        parent_r = parent.resolve()
    except OSError:
        parent_r = Path(os.path.abspath(str(parent)))
    for root in roots:
        if parent_r == root:
            return False
        try:
            parent_r.relative_to(root)
        except ValueError:
            continue
        return True
    return False


def safe_delete_files_created_by_app(blocks, age: int | None) -> None:
    """与 Gradio delete_files_created_by_app 同语义，但对每个 temp_set 先 set.copy。

    - 只删除 blocks.temp_file_sets 中登记、且超过 age 的文件（age=None=全部，shutdown）
    - 尊重各组件 keep_in_cache
    - 异常语义与上游一致：仅吞 FileNotFoundError，其它 OSError 上抛
    - 每删一个登记文件后，仅在已知 GRADIO_CACHE 根之下且 parent!=root 时尝试
      rmdir 直接空 parent（失败忽略）；无识别根则不删目录；不递归、不扫 root
    - 绝不扫描 /tmp/gradio 全树，不碰 artifacts/videos，不删非空/未登记目录
    """
    from datetime import datetime

    dont_delete: set = set()
    for component in getattr(blocks, "blocks", {}).values():
        dont_delete.update(getattr(component, "keep_in_cache", set()) or set())

    cache_roots = _gradio_cache_roots(blocks)

    for temp_set in getattr(blocks, "temp_file_sets", []) or []:
        # 快照：并发 add 不得令遍历抛 "Set changed size during iteration"
        try:
            snapshot = set(temp_set) if not isinstance(temp_set, set) else temp_set.copy()
        except TypeError:
            snapshot = set(temp_set)
        to_remove: set = set()
        for file in snapshot:
            if file in dont_delete:
                continue
            try:
                file_path = Path(file)
                modified_time = datetime.fromtimestamp(file_path.lstat().st_ctime)
                if age is None or (datetime.now() - modified_time).total_seconds() > age:
                    os.remove(file)
                    to_remove.add(file)
                    # 仅收直接空 parent（hash 子目录）；绝不 rmdir 缓存根本身
                    parent = file_path.parent
                    if _parent_rmdir_allowed(parent, cache_roots):
                        try:
                            if parent.is_dir():
                                os.rmdir(parent)
                        except OSError:
                            pass
            except FileNotFoundError:
                continue
        try:
            temp_set -= to_remove
        except TypeError:
            for f in to_remove:
                temp_set.discard(f) if hasattr(temp_set, "discard") else None


def _reject_patch(reason: str) -> None:
    raise RuntimeError(
        "Lingxi Gradio "
        f"{GRADIO_DELETE_PATCH_VERIFIED} compatibility patch was NOT installed: {reason}. "
        "Re-verify delete_files_created_by_app against the installed Gradio before launch; "
        "refusing to continue silently."
    )


def _assert_upstream_delete_shape(fn) -> None:
    """确认待替换函数仍是已核验的 gradio.route_utils.delete_files_created_by_app 形态。"""
    import inspect

    if getattr(fn, "__module__", None) != "gradio.route_utils":
        _reject_patch(
            f"unexpected function module {getattr(fn, '__module__', None)!r} "
            "(expected 'gradio.route_utils')"
        )
    if getattr(fn, "__name__", None) != "delete_files_created_by_app":
        _reject_patch(
            f"unexpected function name {getattr(fn, '__name__', None)!r}"
        )
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError) as e:
        _reject_patch(f"cannot inspect upstream source ({e})")
    missing = [m for m in _UPSTREAM_DELETE_MARKERS if m not in src]
    if missing:
        _reject_patch(
            "upstream delete_files_created_by_app shape mismatch; "
            f"missing markers={missing}"
        )


def install_gradio_delete_cache_patch() -> bool:
    """显式替换 gradio.route_utils.delete_files_created_by_app 为安全实现。

    必须在创建/launch Blocks 之前调用。import lingxi.ui.app 本身不安装。
    仅当识别到本项目已安装函数时幂等返回 False；版本或上游形态不匹配则 raise。
    """
    global _GRADIO_DELETE_PATCHED
    import gradio
    import gradio.route_utils as route_utils

    current = route_utils.delete_files_created_by_app
    if current is safe_delete_files_created_by_app or getattr(
        current, "_lingxi_safe_delete", False
    ):
        _GRADIO_DELETE_PATCHED = True
        return False

    ver = getattr(gradio, "__version__", None)
    if ver != GRADIO_DELETE_PATCH_VERIFIED:
        _reject_patch(
            f"gradio.__version__={ver!r} != verified {GRADIO_DELETE_PATCH_VERIFIED!r}"
        )

    _assert_upstream_delete_shape(current)

    safe_delete_files_created_by_app._lingxi_safe_delete = True  # type: ignore[attr-defined]
    route_utils.delete_files_created_by_app = safe_delete_files_created_by_app
    _GRADIO_DELETE_PATCHED = True
    return True


class LingxiApp:
    def __init__(self, seed: int = 42, scene_key: str = "desk"):
        self.seed = seed
        self.logger = new_session_logger("ui")
        self._switching = False   # 场景重建窗口内 tick 不得触碰 env（已 close，agent 为 None）
        self._switch_lock = threading.Lock()
        self._owner_thread: threading.Thread | None = None
        self._last_reply = ""     # 最近一句机器人回复（供语音播报）
        from lingxi.voice.asr import WhisperASR
        from lingxi.voice.tts import create_tts
        self.asr = WhisperASR(logger=self.logger)   # 模型懒加载，启动不阻塞
        threading.Thread(
            target=self.asr.warm_start, daemon=True, name="asr-warm"
        ).start()
        self.tts = create_tts(logger=self.logger)   # 默认 Piper 本地；edge 可回退
        # 流式麦克风 VAD 状态（点一次开启，停顿自动截句发送）
        self._vad_lock = threading.Lock()
        self._vad_reset()
        # 听/说解耦：截句音频入队，独立线程做 ASR→对话→TTS——麦克风永不中断，
        # 播报中也能继续说话（语音打断"暂停/取消"因此可用；回声靠浏览器 AEC 消除）
        import queue
        self._utt_queue: queue.Queue = queue.Queue()
        self._tts_out: deque = deque()   # 待送往前端的播报音频（tick 取走）
        # INTERRUPT-01：TTS 代际 + 停播信号；取消度量（单调时钟，不含 prompt/key）
        self._interrupt_lock = threading.Lock()
        self._tts_gen = 0
        self._tts_stop_token = 0
        self._tts_stop_token_sent = 0
        self._last_cancel_metrics: dict = {}
        self._vad_speech_armed = True  # 静音后重新武装，避免同句重复 cancel
        threading.Thread(target=self._voice_worker, daemon=True).start()
        # 内存看门狗：泄漏曾致 128GB OOM 打崩整机（见 memguard 模块），
        # 演示期间超阈值即写日志并在对话里播报，早于整机受影响
        from lingxi.memguard import MemoryGuard
        self.memguard = MemoryGuard(
            logger=self.logger,
            on_alert=lambda m: self._append("assistant", f"（{m}）"),
        ).start()
        # 服务端权威对话记录 / 对话锁在首建场景前就绪（owner 线程也会 _append）
        self._chat_lock = threading.Lock()
        self.chat_log: list[dict] = []
        self._chat_version = 0
        self._chat_tick_version = -1
        self._dm_lock = threading.Lock()
        self._events: deque = deque()
        self._scene_gen = 0
        self._scene_failed = False  # teardown 后直至重建成功：只读返回失败占位
        # TRAIN-LITE：训练进程不持有 env；磁盘遗留结果不会在服务重启后自动激活。
        self.training = TrainingJobController(
            repo_root=REPO_ROOT,
            out_dir=REPO_ROOT / "artifacts" / "models" / "desk_v4_rubiks",
            work_dir=REPO_ROOT / "artifacts" / "incremental",
            log_path=REPO_ROOT / "artifacts" / "logs" / "train-lite-01" / "ui_train.log",
            epochs=20,
            device=os.environ.get("LINGXI_TRAIN_GPU", "1"),
        )
        self._last_reset_model_message = ""
        # UI-LEARN-01：双相机只读缓存；进入学习/采集时默认切腕部相机。
        self._aux_mode = AUX_MODE_RGBD
        self._aux_manual = False
        self._learning_was_active = False
        self._selected_learning_slug: str | None = None
        # LOCAL-LLM-02：进程级本地 worker（后台预热）；场景切换复用同一客户端
        self.llm = LLMClient(logger=self.logger)
        self._run_on_owner(self._build_owner, scene_key, name=f"lingxi-boot-{scene_key}")

    def _vad_reset(self):
        self._vbuf: list = []          # 累积的 int16 音频块
        self._v_sr: int = 16000
        self._v_speech_sec = 0.0       # 已累计的有效语音时长
        self._v_silence_sec = 0.0      # 语音之后的连续静音时长
        self._vad_speech_armed = True

    # ---- INTERRUPT-01：统一取消（TTS 停播 + orchestrator.cancel）----
    def _stop_tts_playback(self, *, source: str) -> dict:
        """清除待播队列并递增停播 token（前端 MutationObserver 立即 pause/reset）。"""
        import time as _time
        with self._interrupt_lock:
            self._tts_gen += 1
            self._tts_out.clear()
            self._tts_stop_token += 1
            token = self._tts_stop_token
        mono = _time.monotonic()
        info = {
            "interrupt_source": source,
            "tts_stop_dispatched": mono,
            "tts_stop_token": token,
        }
        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.log("ui", "tts_stop_dispatched", **info)
        return {
            "source": source,
            "tts_stop_dispatched": mono,
            "tts_stop_token": token,
        }

    def _tts_stop_payload(self) -> tuple[object, object, bool]:
        """返回 (reply_audio_update, stop_sig_html, did_stop)。无新停播信号则 skip。"""
        with self._interrupt_lock:
            token = self._tts_stop_token
            if token <= self._tts_stop_token_sent:
                return gr.skip(), gr.skip(), False
            self._tts_stop_token_sent = token
            self._tts_out.clear()
        # value=None 清空 Gradio Audio；HTML token 触发前端立即 pause
        return None, (
            f'<span id="lingxi-tts-stop" data-token="{token}" '
            f'data-ack="1"></span>'
        ), True

    def _request_plan_cancel(self, *, source: str, clear_ovd: bool = True) -> dict:
        """只经 orchestrator 控制接口取消；UI 不触碰 env。

        clear_ovd=False：语音插话仅为下一句让路时用——勿清 OVD 确认态，
        否则「是的」会被当成新任务再问一遍。
        """
        import time as _time
        out = {
            "interrupt_source": source,
            "plan_cancel_requested": None,
            "accepted": False,
        }
        ok, gen, orch, dm, _snap = self._try_begin_control()
        if not ok:
            return {"source": source, "plan_cancel_requested": None, "accepted": False}
        if clear_ovd and dm is not None and hasattr(dm, "clear_ovd"):
            try:
                dm.clear_ovd()
            except Exception:  # noqa: BLE001
                pass
        committed, payload = self._try_commit_control(gen, lambda o: o.cancel())
        if committed and payload:
            out["accepted"] = True
            out["plan_cancel_requested"] = _time.monotonic()
        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.log("ui", "plan_cancel_requested", **{
                k: v for k, v in out.items() if v is not None
            })
        return {
            "source": source,
            "plan_cancel_requested": out["plan_cancel_requested"],
            "accepted": out["accepted"],
        }

    def request_interrupt(self, *, source: str, publish_ack: bool = True,
                          cancel_plan: bool = True, clear_ovd: bool = True) -> dict:
        """统一打断入口：度量时间戳 + 停 TTS +（可选）取消计划。幂等可重入。

        cancel_plan=False：仅停播（VAD 起说时用），等 ASR 确认有文本再取消计划，
        避免噪声误触发把正在执行的抓取「安全放回原处」。
        clear_ovd=False：保留对话 OVD/学习确认态（语音插话非取消口令时）。
        """
        import time as _time
        metrics = {
            "interrupt_source": source,
            "cancel_received": _time.monotonic(),
            "tts_stop_dispatched": None,
            "plan_cancel_requested": None,
            "plan_cancelled": None,
            "ui_ack_published": None,
            "cancel_plan": bool(cancel_plan),
            "clear_ovd": bool(clear_ovd),
        }
        tts_info = self._stop_tts_playback(source=source)
        metrics["tts_stop_dispatched"] = tts_info["tts_stop_dispatched"]
        metrics["tts_stop_token"] = tts_info["tts_stop_token"]
        if cancel_plan:
            plan_info = self._request_plan_cancel(
                source=source, clear_ovd=clear_ovd)
            metrics["plan_cancel_requested"] = plan_info.get("plan_cancel_requested")
            metrics["plan_cancel_accepted"] = plan_info.get("accepted", False)
        else:
            metrics["plan_cancel_accepted"] = False
        if publish_ack:
            self._append("assistant", CANCEL_ACK)
            metrics["ui_ack_published"] = _time.monotonic()
        cr = metrics["cancel_received"]
        if metrics.get("ui_ack_published") is not None:
            metrics["cancel_to_ui_ack_ms"] = int(
                (metrics["ui_ack_published"] - cr) * 1000)
        if metrics.get("tts_stop_dispatched") is not None:
            metrics["cancel_to_tts_stop_ms"] = int(
                (metrics["tts_stop_dispatched"] - cr) * 1000)
        if metrics.get("plan_cancel_requested") is not None:
            metrics["cancel_to_plan_req_ms"] = int(
                (metrics["plan_cancel_requested"] - cr) * 1000)
        self._last_cancel_metrics = dict(metrics)
        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.log("ui", "interrupt", **metrics)
        return metrics

    def _wait_plan_idle(self, timeout_s: float = 8.0) -> None:
        """语音新指令提交前，等到取消收尾（避免 CANCELLING 时入队又被清空）。"""
        import time as _time
        deadline = _time.monotonic() + timeout_s
        while _time.monotonic() < deadline:
            orch = getattr(self, "orch", None)
            if orch is None:
                return
            st = getattr(getattr(orch, "state", None), "value", None)
            if st in (None, "idle", "monitoring"):
                return
            _time.sleep(0.05)

    def _note_plan_cancelled_metric(self):
        """tick 看到 plan_cancelled 事件时回填最近一次打断度量。"""
        import time as _time
        m = getattr(self, "_last_cancel_metrics", None)
        if not isinstance(m, dict) or m.get("plan_cancelled") is not None:
            return
        m["plan_cancelled"] = _time.monotonic()
        cr = m.get("cancel_received")
        if cr is not None:
            m["cancel_to_plan_cancelled_ms"] = int(
                (m["plan_cancelled"] - cr) * 1000)
        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.log(
                "ui", "plan_cancelled_observed",
                cancel_to_plan_cancelled_ms=m.get("cancel_to_plan_cancelled_ms"),
                interrupt_source=m.get("interrupt_source"),
            )

    # ---- lifecycle gate：控制路径 nonblocking；Timer 永不 acquire ----
    def _invalidate_scene(self):
        """teardown 后作废发布权：递增 generation，清引用，标记失败。"""
        self._scene_failed = True
        self._scene_gen += 1
        self.orch = None
        self.session = None
        self.env = None
        self.dm = None

    def _try_begin_control(self) -> tuple[bool, int, object, object, list]:
        """短临界区采样 generation + orch/dm/snapshot；不持锁等 LLM/env。

        返回 (ok, gen, orch, dm, snap)。失败时其余为占位。
        """
        if not self._switch_lock.acquire(blocking=False):
            return False, -1, None, None, []
        try:
            if self._switching or self._scene_failed:
                return False, -1, None, None, []
            orch, dm = self.orch, self.dm
            if orch is None or dm is None:
                return False, -1, None, None, []
            gen = self._scene_gen
            snap = orch.snapshot()
            return True, gen, orch, dm, snap
        finally:
            self._switch_lock.release()

    def _try_commit_control(self, gen: int, fn) -> tuple[bool, object]:
        """generation 未变时在短临界区执行 fn(orch)；变则丢弃，绝不提交旧计划。"""
        if not self._switch_lock.acquire(blocking=False):
            return False, "场景正在切换，请稍后再试。"
        try:
            if self._switching or self._scene_failed or gen != self._scene_gen:
                return False, "场景已切换，刚才的指令未执行，请重说。"
            orch = self.orch
            if orch is None:
                return False, "场景不可用，请重新切换。"
            return True, fn(orch)
        finally:
            self._switch_lock.release()

    def _capture_read_refs(self) -> tuple[str, int, object, object, object]:
        """非阻塞采样只读引用。返回 (mode, gen, session, orch, events)。

        mode: 'ok' | 'switching' | 'failed'。绝不触碰 env.step/render。
        """
        if not self._switch_lock.acquire(blocking=False):
            # 生命周期临界区忙碌：对外等同切换中，避免读到半拆除引用
            return "switching", -1, None, None, None
        try:
            if self._switching:
                return "switching", self._scene_gen, None, None, None
            if self._scene_failed:
                return "failed", self._scene_gen, None, None, None
            session, orch = self.session, self.orch
            if session is None or orch is None:
                return "failed", self._scene_gen, None, None, None
            return "ok", self._scene_gen, session, orch, self._events
        finally:
            self._switch_lock.release()

    def _read_still_current(self, gen: int, session, orch) -> bool:
        """返回前二次确认：generation 与引用仍指向当前场景。"""
        return (
            not self._switching
            and not self._scene_failed
            and gen == self._scene_gen
            and session is self.session
            and orch is self.orch
            and session is not None
            and orch is not None
        )

    def _run_on_owner(self, fn, *args, name: str = "lingxi-owner", timeout: float = 180.0):
        """在机器人所有者线程执行 fn；UI 线程只 join。失败抛出原异常。"""
        box: list = []

        def _target():
            try:
                box.append(("ok", fn(*args)))
            except Exception as e:  # noqa: BLE001 - 传回调用方
                box.append(("err", e))

        t = threading.Thread(target=_target, name=name, daemon=True)
        self._owner_thread = t
        t.start()
        t.join(timeout=timeout)
        if t.is_alive():
            raise TimeoutError(f"所有者线程超时：{name}")
        if not box:
            raise RuntimeError(f"所有者线程无结果：{name}")
        kind, val = box[0]
        if kind == "err":
            raise val
        return val

    def _cleanup_partial_build(self):
        """_build_owner 中途失败：停掉已创建的新 orch/env，防 GPU 泄漏。"""
        orch = getattr(self, "orch", None)
        if orch is not None:
            try:
                orch.cancel()
                orch.wait(30)
                orch.close()
            except Exception:  # noqa: BLE001
                pass
            self.orch = None
        env = getattr(self, "env", None)
        if env is not None:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
            self.env = None
        self.session = None
        self.dm = None

    def _build_owner(self, scene_key: str):
        """仅所有者线程：创建场景、编排器，并 publish 首帧/快照。"""
        self.spec, self.env, self.session = build_scene(scene_key, seed=self.seed)
        try:
            if hasattr(self.session.world, "logger"):
                self.session.world.logger = self.logger
            # 同一服务会话中已启用的模型在切换/重建场景后继续生效；新服务必为空。
            self._apply_training_model_owner(allow_pending=False)
            self._scene_gen += 1
            with self.session._frame_lock:
                self.session.scene_generation = self._scene_gen
                self.session.last_frame = None
            self._events = deque()
            self.orch = Orchestrator(
                self.session,
                on_event=self._events.append,
                video_dir=REPO_ROOT / "artifacts" / "videos",
                logger=self.logger,
                continuous=self.spec.continuous,
                narration=self.spec.narration,
                auto_start=False,
            )
            self.dm = DialogueManager(
                parser=IntentParser(self.llm), logger=self.logger,
                scene=self.spec)
            self.orch.start()  # publish_view；continuous 则启动唯一 monitor
            self._scene_failed = False
        except Exception:
            self._cleanup_partial_build()
            raise

    def _stop_owner(self, wait_s: float = 90.0):
        """停旧执行/监控/任务线程并关闭 env。"""
        orch = getattr(self, "orch", None)
        if orch is not None:
            task = getattr(orch, "_thread", None)
            mon = getattr(orch, "_monitor_thread", None)
            orch.cancel()
            orch.wait(wait_s)
            orch.close()
            if task is not None and task.is_alive():
                task.join(5)
            if mon is not None and mon.is_alive():
                mon.join(5)
        env = getattr(self, "env", None)
        if env is not None:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass

    def switch_scene(self, scene_cn: str):
        key = next((k for k, sp in SCENES.items() if sp.cn_name == scene_cn), "desk")
        # 切场景清 OVD（不动作）
        dm = getattr(self, "dm", None)
        if dm is not None and hasattr(dm, "clear_ovd"):
            dm.clear_ovd()
        orch = getattr(self, "orch", None)
        if orch is not None and hasattr(orch, "clear_ovd_runtime"):
            orch.clear_ovd_runtime()
        self.logger.log("ui", "switch_scene", scene=key)
        self._aux_mode = AUX_MODE_RGBD
        self._aux_manual = False
        self._learning_was_active = False
        self._selected_learning_slug = None
        with self._switch_lock:
            self._switching = True
            try:
                self._stop_owner(90)
                self._invalidate_scene()
                with self._chat_lock:
                    self.chat_log = []
                    self._events = deque()
                from lingxi.scene.catalog import clear_taught_attributes
                clear_taught_attributes()
                self._run_on_owner(self._build_owner, key, name=f"lingxi-switch-{key}")
            except Exception as e:  # noqa: BLE001
                import traceback
                self.logger.log("ui", "switch_failed", error=repr(e),
                                traceback=traceback.format_exc())
                # _build_owner 已 cleanup 部分产物；此处确保失败态不可发布
                self._cleanup_partial_build()
                self._invalidate_scene()
                self._append("assistant", f"场景切换失败：{e}")
                return (self.history(), None,
                        "场景不可用，请重新切换。")
            finally:
                self._switching = False
        self._append("assistant", f"已切换到{self.spec.cn_name}场景。{self.spec.ui_hint}")
        frame, status, _percep = self._read_view_bundle()
        return self.history(), frame, status

    # ---------------- 对话记录（唯一权威） ----------------
    def _append(self, role: str, content: str):
        with self._chat_lock:
            self.chat_log = self.chat_log + [{"role": role, "content": content}]
            self._chat_version = getattr(self, "_chat_version", 0) + 1
        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.log("ui", "chat_message", role=role, content=content)
        if role == "assistant":
            self._last_reply = content

    def history(self) -> list[dict]:
        with self._chat_lock:
            return newest_turns_first(list(self.chat_log))

    def _history_for_tick(self):
        """定时器仅在消息变化时更新 Chatbot，避免反复重绘抢夺滚动条。"""
        with self._chat_lock:
            version = getattr(self, "_chat_version", 0)
            if getattr(self, "_chat_tick_version", -1) == version:
                return gr.skip()
            self._chat_tick_version = version
            return newest_turns_first(list(self.chat_log))

    def _status_panel_visibility(self) -> tuple[bool, bool | str]:
        """右栏标题/在线学习可见性。

        desk：标题 + 在线学习；conveyor/package：标题 + 状态占满（学习区 hidden 不占布局）。
        Gradio 语义：visible=False 仍占 flex；visible=\"hidden\" 不占布局。
        """
        scene_key = getattr(getattr(self, "spec", None), "key", "desk")
        if scene_key in ("package", "conveyor"):
            return (True, "hidden")
        return (True, True)

    def _status_panel_title(self) -> str:
        """三场景右栏标题：desk 对象列表 / conveyor 料盒 / package 质检。"""
        scene_key = getattr(getattr(self, "spec", None), "key", "desk")
        if scene_key == "package":
            return "### 质检追溯"
        if scene_key == "conveyor":
            return "### 分拣料盒"
        return "### 场景对象"

    @staticmethod
    def _format_bin_type_counts(object_ids: list[str]) -> list[str]:
        """按展示短名聚合：挂锁 ×2 / 夹钳。"""
        from collections import Counter

        from lingxi.scene.catalog import display_base_name

        if not object_ids:
            return ["- （空）"]
        counts = Counter(display_base_name(oid) for oid in object_ids)
        lines = []
        for name, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"- {name} ×{n}" if n > 1 else f"- {name}")
        return lines

    @staticmethod
    def _status_conveyor_bins(snap: list) -> str:
        """流水线右栏：物料盒（左/右）各有什么、各几个。"""
        defect_id, good_id = "defect_bin_01", "good_bin_01"
        by_bin: dict[str, list[str]] = {defect_id: [], good_id: []}
        for e in snap:
            oid = e.get("id")
            if not isinstance(oid, str) or oid in by_bin:
                continue
            inside = (e.get("state") or {}).get("inside")
            if inside in by_bin:
                by_bin[inside].append(oid)

        sections = []
        for bin_id, label in (
            (defect_id, "物料盒（左）"),
            (good_id, "物料盒（右）"),
        ):
            oids = by_bin[bin_id]
            sections.append(
                f"**{label}** · {len(oids)} 件\n"
                + "\n".join(LingxiApp._format_bin_type_counts(oids))
            )
        return "\n\n".join(sections)

    # ---------------- 画面与状态（纯只读，同代原子） ----------------
    def _status_from_orch(self, orch) -> str:
        """右栏按场景分化；机器人状态、持续任务、OVD 技术态不在 UI 展示。"""
        from lingxi.scene.catalog import (
            UI_STATUS_HIDDEN_IDS,
            display_names_for_ids,
            is_ng,
            object_display_tags,
        )
        from lingxi.scene.package_trace import (
            PACKAGE_TRACE_ID_BY_OBJECT,
            build_trace_row,
            summarize_trace_rows,
        )
        snap = orch.snapshot()
        scene_key = getattr(getattr(self, "spec", None), "key", "desk")
        if scene_key == "conveyor":
            # 流水线右栏只展示料盒计数，不挂本地语音/LLM 就绪文字
            return LingxiApp._status_conveyor_bins(snap)
        if scene_key == "package":
            trace_ids = set(PACKAGE_TRACE_ID_BY_OBJECT)
            package_rows_by_oid: dict[str, dict] = {}
            package_bins = {"ok_bin_01", "ng_bin_01", "inspect_only"}

            def _as_records(payload):
                if callable(payload):
                    try:
                        payload = payload()
                    except Exception:  # noqa: BLE001 - 状态栏必须容错
                        return []
                if isinstance(payload, (list, tuple, deque)):
                    return payload
                return []

            def _accept_qc_record(oid, routed_bin, photo_path) -> bool:
                """入盒记录与纯 inspect（inspect_only / 有腕拍）均纳入统计与追溯。"""
                if oid not in trace_ids:
                    return False
                if routed_bin in package_bins:
                    return True
                return isinstance(photo_path, str) and bool(photo_path)

            for attr in (
                "trace_records",
                "package_trace_records",
                "trace_rows",
                "package_trace_rows",
            ):
                records = _as_records(getattr(orch, attr, None))
                if not records:
                    continue
                for rec in records:
                    if not isinstance(rec, dict):
                        continue
                    oid = rec.get("object_id")
                    routed_bin = rec.get("routed_bin")
                    photo_path = rec.get("photo_path")
                    if not isinstance(photo_path, str):
                        photo_path = None
                    if not _accept_qc_record(oid, routed_bin, photo_path):
                        continue
                    package_rows_by_oid[oid] = build_trace_row(
                        object_id=oid,
                        is_ng=is_ng(oid),
                        routed_bin=routed_bin if isinstance(routed_bin, str) else "inspect_only",
                        photo_path=photo_path,
                    )
                if package_rows_by_oid:
                    break

            if not package_rows_by_oid:
                for e in snap:
                    oid = e.get("id")
                    if oid not in trace_ids:
                        continue
                    state = e.get("state") or {}
                    routed_bin = state.get("inside")
                    attrs = e.get("attributes") or {}
                    photo_path = attrs.get("photo_path")
                    if not isinstance(photo_path, str):
                        photo_path = state.get("photo_path")
                    if not isinstance(photo_path, str):
                        photo_path = None
                    if not _accept_qc_record(oid, routed_bin, photo_path):
                        continue
                    package_rows_by_oid[oid] = build_trace_row(
                        object_id=oid,
                        is_ng=is_ng(oid),
                        routed_bin=routed_bin if isinstance(routed_bin, str) else "inspect_only",
                        photo_path=photo_path,
                    )

            package_rows = sorted(
                package_rows_by_oid.values(), key=lambda row: row.get("id", "")
            )
            summary = summarize_trace_rows(package_rows)

            # 逐件追溯 = 预览网格（图上已带编号/结果）；不再单开「实时预览」
            trace_cells: list[str] = []
            for row in package_rows[:6]:
                caption = f"<strong>{row['id']}</strong>｜{row['result']}"
                photo_path = row.get("photo_path")
                if isinstance(photo_path, str):
                    photo_file = Path(photo_path).expanduser()
                    if photo_file.is_file():
                        photo_url = f"/gradio_api/file={photo_file.as_posix()}"
                        trace_cells.append(
                            f"<div>{caption}<br>"
                            f"<img src=\"{photo_url}\" alt=\"{row['id']}\" "
                            "style=\"width:100%;max-height:120px;object-fit:cover;"
                            "border-radius:6px;\"/></div>"
                        )
                        continue
                trace_cells.append(
                    f"<div style=\"color:#666;\">{caption}<br>暂无照片</div>"
                )

            if trace_cells:
                if len(trace_cells) % 2:
                    trace_cells.append('<div style="color:#666;"></div>')
                gallery_rows = [
                    "<table style=\"width:100%;table-layout:fixed;border-collapse:separate;"
                    "border-spacing:6px 4px;\">"
                ]
                for idx in range(0, len(trace_cells), 2):
                    gallery_rows.append("<tr>")
                    gallery_rows.append(
                        f"<td style=\"width:50%;vertical-align:top;\">{trace_cells[idx]}</td>"
                    )
                    gallery_rows.append(
                        f"<td style=\"width:50%;vertical-align:top;\">"
                        f"{trace_cells[idx + 1]}</td>"
                    )
                    gallery_rows.append("</tr>")
                gallery_rows.append("</table>")
                trace_body = "\n".join(gallery_rows)
            else:
                trace_body = "- 暂无已处理成品盒（开始分拣后会显示追溯明细）。"

            return (
                "**质检统计**\n"
                f"- OK：{summary['ok_count']}\n"
                f"- NG：{summary['ng_count']}\n\n"
                "**逐件追溯**\n"
                f"{trace_body}"
            )
        # desk：编号仅按面板可见对象；料盒不进列表；不展示位置/inside/grasped
        visible = [e for e in snap if e["id"] not in UI_STATUS_HIDDEN_IDS]
        name_by_oid = display_names_for_ids([e["id"] for e in visible])
        obj_lines = []
        for e in visible:
            tags = object_display_tags(e["id"], e.get("attributes") or {})
            name = name_by_oid.get(e["id"], e["id"])
            if tags:
                obj_lines.append(f"- {name}：{'｜'.join(tags)}")
            else:
                obj_lines.append(f"- {name}")
        # 桌面右栏只展示对象列表，不挂本地语音/LLM 就绪文字
        return "\n".join(obj_lines) if obj_lines else "当前没有可显示的场景对象。"

    def _read_view_bundle(self) -> tuple[object, str, object]:
        """同代读取 (frame, status, percep)。混代或切换中返回占位。"""
        mode, gen, session, orch, _events = self._capture_read_refs()
        if mode == "switching":
            return None, "场景切换中……", None
        if mode != "ok":
            return None, "场景不可用，请重新切换。", None
        frame, fgen = session.get_frame_view()
        if fgen != gen:
            return None, "场景切换中……", None
        status = self._status_from_orch(orch)
        viz = getattr(session.world, "viz_frame", None)
        # viz_frame 已在锁内 copy；此处仅做展示层横→纵重组，不触发感知/渲染
        viz_frame = viz() if callable(viz) else None
        percep = compose_rgbd_vertical(viz_frame)
        # package 场景默认 groundtruth，无 viz_frame；回退到所有者线程缓存的前置原始 RGB-D。
        if percep is None and getattr(getattr(self, "spec", None), "key", "") == "package":
            front_getter = getattr(session, "get_front_rgbd_preview_view", None)
            if callable(front_getter):
                front_preview, pgen = front_getter()
                if pgen == gen:
                    percep = front_preview
        if not self._read_still_current(gen, session, orch):
            return None, "场景切换中……", None
        return frame, status, percep

    def camera_frame(self):
        """只读 latest-frame；任何状态都不触发 env.render。"""
        frame, _status, _percep = self._read_view_bundle()
        return frame

    def status_text(self) -> str:
        """只读编排器状态与带锁快照；不触发 world.snapshot / RGBD。"""
        _frame, status, _percep = self._read_view_bundle()
        return status

    def percep_frame(self):
        """RGBD 感知面板：带锁可视化缓存的展示副本（纵向堆叠）。"""
        _frame, _status, percep = self._read_view_bundle()
        return percep

    def _enrollment_active(self) -> bool:
        """采集进行中（running/cancelling）。"""
        mode, gen, session, orch, _ = self._capture_read_refs()
        if mode != "ok" or orch is None:
            return False
        ep_fn = getattr(orch, "enrollment_progress", None)
        if not callable(ep_fn):
            return False
        ep = ep_fn() or {}
        active = ep.get("state") in ("running", "cancelling")
        if not self._read_still_current(gen, session, orch):
            return False
        return active

    def _learning_active(self) -> bool:
        dm = getattr(self, "dm", None)
        requested = bool(dm is not None and getattr(dm, "learning_requested", False))
        return requested or self._enrollment_active()

    def _sync_aux_mode_for_learning(self) -> None:
        """学习意图首次成立或采集开始时，自动切换到腕部相机。"""
        active = self._learning_active()
        if active and not self._learning_was_active:
            self._aux_manual = False
            self._aux_mode = AUX_MODE_WRIST
        self._learning_was_active = active

    def effective_aux_mode(self) -> str:
        self._sync_aux_mode_for_learning()
        return self._aux_mode if self._aux_mode in AUX_MODE_KEYS else AUX_MODE_RGBD

    def set_aux_mode(self, choice: str):
        """辅助列切换：只读已有缓存，不触发 render/RGBD/step。"""
        key = AUX_CHOICE_TO_MODE.get(choice or "", AUX_MODE_RGBD)
        self._aux_manual = True
        self._aux_mode = key
        return self.aux_frame(), aux_label_for(key), AUX_MODE_TO_CHOICE[key]

    def aux_frame(self):
        """单辅助预览：只在前置感知缓存与腕部原始 RGB 缓存间切换。"""
        mode = self.effective_aux_mode()
        if mode == AUX_MODE_RGBD:
            frame = self.percep_frame()
        else:
            frame = self.wrist_frame()
        return frame if frame is not None else aux_empty_frame()

    def wrist_frame(self):
        """只读腕部 RGB-D 缓存；普通预览绝不触发传感器读取。"""
        mode, gen, session, orch, _ = self._capture_read_refs()
        if mode != "ok" or session is None:
            return None
        getter = getattr(session, "get_wrist_frame_view", None)
        if callable(getter):
            frame, fgen = getter()
            if fgen != gen or not self._read_still_current(gen, session, orch):
                return None
            return frame
        # 后台卡接入前/采集期间的兼容路径：仍是所有者线程已发布的真实腕部帧。
        wrist, _cloud = self.enroll_panels()
        return wrist

    def aux_choice(self) -> str:
        return AUX_MODE_TO_CHOICE[self.effective_aux_mode()]

    def aux_label(self) -> str:
        return aux_label_for(self.effective_aux_mode())

    # ---------------- 对话 ----------------
    def user_message(self, text: str):
        try:
            return self._user_message(text)
        except Exception as e:  # noqa: BLE001 - UI 事件绝不允许裸抛（否则前端静默失败）
            import traceback

            self.logger.log("ui", "handler_crash", error=repr(e),
                            traceback=traceback.format_exc())
            self._append("assistant", "（系统内部出错，已记录日志，请重试或重置场景）")
            audio, sig, _ = self._tts_stop_payload()
            return "", self.history(), audio, sig

    def _user_message(self, text: str):
        import time as _time
        text = (text or "").strip()
        if not text:
            return "", self.history(), gr.skip(), gr.skip()
        self._append("user", text)
        early_cancel = _looks_like_cancel(text)
        cancel_metrics = None
        if early_cancel:
            # 文本取消：在 LLM/对话之前立刻停播（不经 Timer）
            cancel_metrics = {
                "interrupt_source": "text",
                "cancel_received": _time.monotonic(),
            }
            tts_info = self._stop_tts_playback(source="text")
            cancel_metrics["tts_stop_dispatched"] = tts_info["tts_stop_dispatched"]
            cancel_metrics["tts_stop_token"] = tts_info["tts_stop_token"]
        ok, gen, orch, dm, snap = self._try_begin_control()
        if not ok:
            self._append("assistant", "场景正在切换或不可用，请稍后再试。")
            if early_cancel:
                audio, sig, _ = self._tts_stop_payload()
                return "", self.history(), audio, sig
            return "", self.history(), gr.skip(), gr.skip()
        # LLM / 规划在锁外；提交前必须 generation recheck
        with self._dm_lock:
            dm.standing_desc = [r.description for r in orch.standing_rules]
            dm.robot_busy = orch.state.value in ("executing", "paused")
            turn = dm.handle(text, snap)
            replies = [turn.reply]
            control = turn.control
            patch_tid = turn.patch_target_id
            rule_q = turn.rule_query
            standing_rules = list(turn.standing_rules)
            standing_replace = bool(getattr(turn, "standing_replace", False))
            goals = list(turn.goals)
            turn_state = turn.state
            need_ovd = bool(getattr(turn, "need_ovd", False))

            # OVD：所有者线程事件触发一次已预热 YOLOE，再喂回对话状态机
            if need_ovd:
                cands_box: list = []

                def _ovd_owner():
                    cands_box.extend(orch.run_ovd_once())

                try:
                    self._run_on_owner(_ovd_owner, name="lingxi-ovd", timeout=60.0)
                except Exception as e:  # noqa: BLE001
                    self.logger.log("ui", "ovd_failed", error=repr(e))
                    dm.clear_ovd()
                    replies = ["开放词汇检测失败，已清除候选，未执行抓取。"]
                    need_ovd = False
                if need_ovd:
                    turn = dm.ingest_ovd_candidates(cands_box, snap)
                    replies = [turn.reply]
                    dm.amend_last_reply(turn.reply)
                    goals = list(turn.goals)
                    turn_state = turn.state
                    if dm.confirmed_guest_id:
                        orch.set_confirmed_guest(dm.confirmed_guest_id)

            def _apply(o):
                local_replies = []
                if control:
                    cok = {
                        "pause": o.pause,
                        "resume": o.resume,
                        "cancel": o.cancel,
                        "modify": (lambda: o.patch_target(patch_tid)
                                   if patch_tid else False),
                        "stop_rule": (lambda: o.stop_rule(rule_q) is not None),
                    }[control]()
                    if (control == "cancel" and cancel_metrics is not None
                            and cok):
                        cancel_metrics["plan_cancel_requested"] = _time.monotonic()
                    # cancel 即使无执行中任务也要停播；ack 已足够，不追加「没有任务」
                    if not cok and control in ("pause", "resume"):
                        local_replies.append("（当前没有正在执行的任务）")
                    if not cok and control == "stop_rule":
                        local_replies.append("（没有找到这一类的持续任务）")
                    if not cok and control == "modify":
                        local_replies.append(
                            "现在没有执行中的任务可以调整——"
                            "直接告诉我你想让我做什么就行。")
                if standing_rules:
                    if standing_replace:
                        if not o.replace_standing(standing_rules):
                            local_replies.append("无法切换持续规则，请稍后重试。")
                    else:
                        for rule in standing_rules:
                            if not o.start_standing(rule):
                                local_replies.append(
                                    "我正在忙，请先说'取消'再下达持续任务。")
                                break
                # 同步 OVD 确认态（抓取几何仍由技能读 actor 真值位姿）
                o.set_confirmed_guest(dm.confirmed_guest_id)
                if goals:
                    if turn_state.value in ("waiting_ovd_confirm", "waiting_learn_confirm"):
                        return ("extend", local_replies)
                    plan_snap = list(snap)
                    gid = dm.confirmed_guest_id
                    if gid and not any(e["id"] == gid for e in plan_snap):
                        pos = dm.confirmed_guest_position or [0.0, 0.0, 0.03]
                        plan_snap.append({
                            "id": gid,
                            "category": "cube",
                            "attributes": {
                                "color": None, "shape": "rubiks",
                                "ovd": True, "learned": False,
                                "ui_label": "OVD/未学会",
                            },
                            "affordances": ["pickable"],
                            "state": {
                                "visible": True, "grasped": False,
                                "position": list(pos),
                                "inside": None,
                            },
                        })
                    errs, nok = [], 0
                    for goal in goals:
                        try:
                            plan = make_plan(goal, plan_snap)
                            o.submit(plan)
                            nok += 1
                        except PlanError as e:
                            errs.append(str(e))
                    if errs and nok == 0:
                        return ("replace", errs)
                    local_replies.extend(errs)
                    if turn_state.value == "ready_to_execute":
                        from lingxi.dialogue.manager import DialogueState
                        dm._queue = []
                        dm.state = DialogueState.IDLE
                        dm._last_question = ""
                return ("extend", local_replies)

            committed, payload = self._try_commit_control(gen, _apply)
            if not committed:
                replies = [payload]
            else:
                kind, extra = payload
                if kind == "replace":
                    replies = extra
                else:
                    replies.extend(extra)
        # 非关键词路径但 LLM 判为 cancel：补停播
        if control == "cancel" and not early_cancel:
            tts_info = self._stop_tts_playback(source="text_llm")
            cancel_metrics = {
                "interrupt_source": "text_llm",
                "cancel_received": _time.monotonic(),
                "tts_stop_dispatched": tts_info["tts_stop_dispatched"],
                "tts_stop_token": tts_info["tts_stop_token"],
            }
        final = "\n".join(r for r in replies if r)
        self._append("assistant", final)
        if cancel_metrics is not None and control == "cancel":
            cancel_metrics["ui_ack_published"] = _time.monotonic()
            cr = cancel_metrics["cancel_received"]
            cancel_metrics["cancel_to_ui_ack_ms"] = int(
                (cancel_metrics["ui_ack_published"] - cr) * 1000)
            if cancel_metrics.get("tts_stop_dispatched") is not None:
                cancel_metrics["cancel_to_tts_stop_ms"] = int(
                    (cancel_metrics["tts_stop_dispatched"] - cr) * 1000)
            if cancel_metrics.get("plan_cancel_requested") is not None:
                cancel_metrics["cancel_to_plan_req_ms"] = int(
                    (cancel_metrics["plan_cancel_requested"] - cr) * 1000)
            # JsonlLogger.log 的首参已是 source，字段改名避免冲突
            if "source" in cancel_metrics:
                cancel_metrics["interrupt_source"] = cancel_metrics.pop("source")
            self._last_cancel_metrics = dict(cancel_metrics)
            self.logger.log("ui", "interrupt", **cancel_metrics)
        if committed and final != turn.reply:
            # 仅同代场景才改写对话历史
            if gen == self._scene_gen and self.dm is not None:
                self.dm.amend_last_reply(final)
        audio, sig, _ = (
            self._tts_stop_payload() if control == "cancel"
            else (gr.skip(), gr.skip(), False)
        )
        return "", self.history(), audio, sig

    def _ingest_spoken_text(self, text: str, *, source: str = "spoken_text") -> bool:
        """语音等价入口：打断在途任务 → 对话。返回 True 表示应对回复做 TTS。"""
        text = (text or "").strip()
        if not text:
            return False
        was_cancel = _looks_like_cancel(text)
        # 有有效文本后再取消在途计划，并等到 idle 再提交，避免排队被 cancel 清空。
        # 非取消口令勿 clear_ovd：否则 OVD「是的」前会把确认态清成 idle，再问一遍。
        self.request_interrupt(
            source=source, publish_ack=False, cancel_plan=True,
            clear_ovd=was_cancel)
        self._wait_plan_idle(8.0)
        self._user_message(text)
        if was_cancel or self._last_reply == CANCEL_ACK:
            return False
        return bool((self._last_reply or "").strip())

    def _synthesize_last_reply(self, *, enqueue: bool = True) -> str | None:
        """合成最近助手回复；若合成期间被打断则丢弃。

        enqueue=True：交给 tick 的 ``_tts_out``（麦克风 Whisper 路径）。
        enqueue=False：仅返回路径供 Gradio 事件直接写入 reply_audio（browser_asr）。
        """
        import time as _t
        reply = (self._last_reply or "").strip()
        if not reply:
            return None
        gen = self._tts_gen
        path = self.tts.synthesize(reply)
        if gen != self._tts_gen or not path:
            return None
        self._last_spoken = reply
        if enqueue:
            with self._interrupt_lock:
                if gen != self._tts_gen:
                    return None
                self._tts_out.append(path)
        elif gen != self._tts_gen:
            return None
        self._last_tts_at = _t.time()
        return path

    def spoken_text_message(self, text: str):
        """浏览器 ASR 提交：与麦克风 Whisper 同一套对话 + TTS 播报。"""
        try:
            text = (text or "").strip()
            self.logger.log("ui", "spoken_text", text=text[:120], n=len(text))
            if not text:
                return "", self.history(), gr.skip(), gr.skip()
            should_speak = self._ingest_spoken_text(text)
            hist = self.history()
            if not should_speak:
                audio, sig, _ = self._tts_stop_payload()
                return "", hist, audio, sig
            path = self._synthesize_last_reply(enqueue=False)
            if path:
                return "", hist, path, gr.skip()
            return "", hist, gr.skip(), gr.skip()
        except Exception as e:  # noqa: BLE001
            import traceback
            self.logger.log(
                "ui", "spoken_text_crash", error=repr(e),
                traceback=traceback.format_exc())
            self._append("assistant", "（语音入口出错，已记录日志，请重试）")
            audio, sig, _ = self._tts_stop_payload()
            return "", self.history(), audio, sig

    # ---------------- 语音输入（点按开麦 → 累积 → 再点停麦整段 ASR → 对话 → TTS） ----------------
    # 交互：点一次进语音模式并保持录音；再点一次才停录、识别并发送。不因静音自动截句/回灰。
    VAD_RMS_THRESHOLD = int(__import__("os").environ.get("LINGXI_VAD_RMS", 280))
    # ↑ int16 均方根；略降以适配笔记本麦/浏览器增益偏低（仍只用于起说停 TTS）
    VAD_MIN_SPEECH_SEC = 0.25
    VAD_MIN_COMMIT_SEC = 0.30  # 停麦时缓冲总时长下限（不依赖能量门限）
    VAD_MAX_BUF_SEC = 90.0  # 单次语音模式最长缓冲，防无限增长

    def voice_stream(self, chunk):
        """流式回调只累积音频（毫秒级返回）；输出 RMS 供声波条跟嘴型跳动。"""
        rms = 0.0
        try:
            rms = float(self._voice_stream(chunk) or 0.0)
        except Exception as e:  # noqa: BLE001 - UI 事件绝不裸抛
            import traceback
            self.logger.log("ui", "voice_crash", error=repr(e),
                            traceback=traceback.format_exc())
        import time as _t
        return (
            f'<span id="lingxi-voice-rms" data-rms="{rms:.0f}" '
            f'data-ts="{int(_t.time() * 1000)}"></span>'
        )

    def _voice_stream(self, chunk) -> float:
        import numpy as np
        if chunk is None or self._switching or self._scene_failed:
            return 0.0
        sr, data = chunk
        if data.ndim > 1:
            data = data.mean(axis=1)
        if np.issubdtype(data.dtype, np.floating):
            data = (np.clip(data, -1, 1) * 32767).astype(np.int16)
        else:
            data = data.astype(np.int16)
        dur = len(data) / sr
        rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2)))
        speech_started = False
        with self._vad_lock:
            self._v_sr = sr
            self._vbuf.append(data)
            if rms >= self.VAD_RMS_THRESHOLD:
                prev = self._v_speech_sec
                self._v_speech_sec += dur
                self._v_silence_sec = 0.0
                # 有效语音刚达到阈值：只停 TTS，不截句发送
                if (getattr(self, "_vad_speech_armed", True)
                        and prev < self.VAD_MIN_SPEECH_SEC
                        <= self._v_speech_sec):
                    speech_started = True
                    self._vad_speech_armed = False
            else:
                self._v_silence_sec += dur
                if self._v_speech_sec < self.VAD_MIN_SPEECH_SEC:
                    # 还没开口：只保留最近 1 秒的前导缓冲，防无限增长
                    while sum(len(b) for b in self._vbuf) > sr:
                        self._vbuf.pop(0)
            # 已开口：整段留到 stop_recording → voice_commit；超长则丢最旧块
            max_samples = int(sr * self.VAD_MAX_BUF_SEC)
            total = sum(len(b) for b in self._vbuf)
            while total > max_samples and self._vbuf:
                dropped = self._vbuf.pop(0)
                total -= len(dropped)
        if speech_started:
            # 起说只停 TTS；不立刻 cancel 计划——空 ASR/噪声曾误取消并把持物「放回原处」。
            self.request_interrupt(
                source="vad_speech_start", publish_ack=False, cancel_plan=False)
        return rms

    def voice_commit(self):
        """停麦：整段缓冲入队 ASR。幂等——已清空的缓冲再次调用为 no-op。"""
        import numpy as np
        audio = None
        sr = 16000
        speech_sec = 0.0
        total_sec = 0.0
        try:
            with self._vad_lock:
                sr = int(self._v_sr or 16000)
                speech_sec = float(self._v_speech_sec)
                n_samples = int(sum(len(b) for b in self._vbuf))
                total_sec = float(n_samples) / float(max(sr, 1))
                # 用户已明确停麦：按总时长提交，不因能量门限把整段扔掉
                if self._vbuf and total_sec >= self.VAD_MIN_COMMIT_SEC:
                    audio = np.concatenate(self._vbuf)
                self._vad_reset()
            if audio is not None:
                self._utt_queue.put((audio, sr))
                self.logger.log(
                    "ui", "voice_commit", samples=int(len(audio)),
                    sr=sr, speech_sec=speech_sec, total_sec=total_sec)
            else:
                self.logger.log(
                    "ui", "voice_commit_empty",
                    speech_sec=speech_sec, total_sec=total_sec)
                if total_sec > 0 or speech_sec > 0:
                    self._append(
                        "assistant", "没有录到足够语音，请按空格再说一次。")
        except Exception as e:  # noqa: BLE001 - UI 事件绝不裸抛
            import traceback
            self.logger.log("ui", "voice_commit_crash", error=repr(e),
                            traceback=traceback.format_exc())
        return None

    def _voice_worker(self):
        """语音工作线程：顺序消费截句 → ASR → 对话 → TTS 入 deque（tick 送前端）。"""
        import tempfile
        import wave as wavmod
        while True:
            audio, sr = self._utt_queue.get()
            try:
                path = tempfile.mktemp(suffix=".wav")
                with wavmod.open(path, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(sr)
                    w.writeframes(audio.tobytes())
                text = self.asr.transcribe(path)
                if not text:
                    self.logger.log("ui", "asr_empty", samples=int(len(audio)), sr=sr)
                    self._append("assistant", "没听清，请靠近麦克风按空格再说一次。")
                    continue
                # 回声防御：播报后短窗口内，识别结果若是最近播报的子串
                # （外放被麦克风收回，如「继续」⊂「收到，继续执行」）→ 丢弃。
                # 用户实测踩过：回声「继续」触发了多余的控制指令
                import re as _re
                import time as _t
                def clean(x):
                    return _re.sub(r"[^\w]", "", x or "")

                spoken = clean(self._last_reply) + clean(getattr(self, "_last_spoken", ""))
                if (_t.time() - getattr(self, "_last_tts_at", 0) < 12
                        and len(clean(text)) >= 2
                        and clean(text) in spoken):
                    self.logger.log("ui", "echo_dropped", text=text)
                    self._append("assistant", "刚才像是扬声器回声，已忽略；请再说一次。")
                    continue
                # 有有效文本后再取消在途计划，并等到 idle 再提交，避免排队被 cancel 清空。
                # 非取消口令勿 clear_ovd：否则 OVD「是的」前会把确认态清成 idle，再问一遍。
                if not self._ingest_spoken_text(text, source="vad_utterance"):
                    continue  # 取消口令等：不播报 ack
                self._synthesize_last_reply()
            except Exception as e:  # noqa: BLE001 - 工作线程绝不允许死
                import traceback
                self.logger.log("ui", "voice_worker_crash", error=repr(e),
                                traceback=traceback.format_exc())

    # ---------------- 按钮 ----------------
    def btn_pause(self):
        return self._ctl(lambda o: o.pause(), "暂停")

    def btn_resume(self):
        return self._ctl(lambda o: o.resume(), "继续")

    def btn_cancel(self):
        # 采集进行中仍走 enrollment 取消；否则统一 interrupt
        orch = getattr(self, "orch", None)
        if orch is not None:
            ep = getattr(orch, "enrollment_progress", lambda: {})()
            if ep.get("state") in ("running", "cancelling"):
                return self._ctl(lambda o: o.cancel_enrollment(), "取消采集")
        self.request_interrupt(source="button", publish_ack=True)
        return self.history()

    def btn_enroll_start(self):
        """学习待采集后启动腕部环拍；UI 不直接 render。"""
        ok, gen, orch, dm, _snap = self._try_begin_control()
        if not ok:
            self._append("assistant", "场景不可用，无法开始采集。")
            return self.history()
        if dm is None or not getattr(dm, "learning_requested", False):
            self._append("assistant", "尚未进入待采集状态（请先 OVD 确认并同意学习）。")
            return self.history()
        name = getattr(dm, "enroll_display_name", None) or "魔方"
        try:
            slug = dm.set_enroll_name(name)
        except ValueError as e:
            self._append("assistant", f"采集名称非法：{e}")
            return self.history()
        if getattr(self, "_selected_learning_slug", None) != slug:
            self._append("assistant", "请先在在线学习列表中单选一个待学习对象。")
            return self.history()

        def _start(o):
            return o.start_enrollment(slug, name)

        committed, payload = self._try_commit_control(gen, _start)
        if not committed:
            self._append("assistant", str(payload))
            return self.history()
        success, msg = payload if isinstance(payload, tuple) else (False, str(payload))
        self._append("assistant", msg if success else f"无法开始采集：{msg}")
        return self.history()

    def btn_enroll_cancel(self):
        return self._ctl(lambda o: o.cancel_enrollment(), "取消采集")

    def btn_train_start(self):
        """启动独立训练进程；仿真继续使用当前模型。"""
        spec = getattr(self, "spec", None)
        if spec is None or getattr(spec, "key", None) != "desk":
            self._append("assistant", "增量训练目前只支持桌面协作场景。")
            return self.history()
        if not getattr(self, "_selected_learning_slug", None):
            self._append("assistant", "请先在在线学习列表中单选要训练的对象。")
            return self.history()
        ok, message = self.training.start()
        self.logger.log("ui", "training_start", accepted=ok, message=message)
        self._append("assistant", message)
        return self.history()

    @staticmethod
    def _format_duration(seconds) -> str:
        if seconds is None:
            return "计算中"
        seconds = max(0, int(round(float(seconds))))
        minutes, sec = divmod(seconds, 60)
        return f"{minutes}分{sec:02d}秒" if minutes else f"{sec}秒"

    def training_ui(self):
        """只读训练 JSON，返回诚实百分比和 UI 文案。"""
        snap = self.training.snapshot()
        if not snap.get("launched_this_session"):
            return 0.0, "**在线训练**：尚未开始｜当前模型：desk_v4（不认识魔方）"
        progress = snap.get("progress") or {}
        result = snap.get("result") or {}
        state = progress.get("state", "idle")
        percent = float(progress.get("percent") or 0.0)
        elapsed = self._format_duration(progress.get("elapsed_s", 0))
        eta = self._format_duration(progress.get("eta_s"))
        epoch = int(progress.get("epoch") or 0)
        epochs = int(progress.get("epochs") or self.training.epochs)
        if snap.get("activated_weights"):
            return 100.0, "**在线训练**：已启用增量模型｜仅本次服务会话有效"
        if state == "preparing":
            text = f"**在线训练**：正在准备数据｜已用 {elapsed}"
        elif state == "training":
            text = f"**在线训练**：第 {epoch}/{epochs} 轮｜已用 {elapsed}｜预计剩余 {eta}"
        elif state == "evaluating":
            text = f"**在线训练**：正在验证质量门｜已用 {elapsed}"
        elif state == "passed" and result.get("passed"):
            metrics = result.get("metrics") or result.get("quality") or result
            rubiks = metrics.get("rubiks_front_detection_rate")
            if rubiks is None:
                rubiks = metrics.get("rubiks_detection_rate")
            old_map = metrics.get("old_map50")
            facts = []
            if rubiks is not None:
                facts.append(f"前置相机魔方检出率 {float(rubiks):.0%}")
            if old_map is not None:
                facts.append(f"旧类 mAP50 {float(old_map):.3f}")
            detail = ("｜" + "｜".join(facts)) if facts else ""
            text = f"**在线训练**：质量门通过{detail}｜点击“重置场景”启用"
        elif state == "failed" or (not snap.get("running") and not result.get("passed")):
            raw_error = progress.get("error") or result.get("error") or "未知错误"
            error = str(raw_error).splitlines()[0]
            text = f"**在线训练**：失败｜仍使用原模型｜{error}"
        else:
            text = f"**在线训练**：{progress.get('message') or state}｜已用 {elapsed}"
        if progress.get("read_warning") or result.get("read_warning"):
            text += "｜⚠️ 状态文件读取异常"
        return percent, text

    def learning_panel_ui(self) -> dict:
        """在线学习卡只读聚合；按钮与覆盖率来自确定性纯状态模块。"""
        mode, gen, session, orch, _ = self._capture_read_refs()
        if mode != "ok" or orch is None:
            return {
                "phase": "empty", "message": "场景切换中，请稍候。",
                "collect": False, "cancel": False, "train": False,
                "cloud": None, "coverage": "", "train_percent": 0.0,
                "objects": [], "selected": None,
                "recollect": False,
            }
        dm = getattr(self, "dm", None)
        ovd_fn = getattr(dm, "ovd_ui_status", None) if dm is not None else None
        ovd = ovd_fn() if callable(ovd_fn) else {}
        ep_fn = getattr(orch, "enrollment_progress", None)
        ep = ep_fn() if callable(ep_fn) else {}
        train_snap = self.training.snapshot()
        learning = aggregate_learning_state(
            ovd=ovd,
            enrollment=ep,
            training=train_snap,
            dataset_root=REPO_ROOT / "artifacts" / "dataset",
        )
        phase = learning.phase
        target_name = learning.target_name or "新物体"
        objects = []
        if learning.slug and phase != "empty":
            phase_label = {
                "target_ready": "待采集",
                "capturing": "采集中",
                "dataset_ready": "数据已就绪",
                "training": "训练中",
                "passed": "训练完成，待重置",
                "failed": "训练失败",
            }.get(phase, "待处理")
            objects.append({
                "slug": learning.slug,
                "name": target_name,
                "label": f"{target_name}｜{phase_label}",
            })
        valid_slugs = {item["slug"] for item in objects}
        selected = getattr(self, "_selected_learning_slug", None)
        if selected not in valid_slugs:
            selected = None
            self._selected_learning_slug = None
        # 仅一个待学习对象时自动选中，采集结束后可直接点训练
        if selected is None and len(objects) == 1 and phase != "capturing":
            selected = objects[0]["slug"]
            self._selected_learning_slug = selected

        if phase == "capturing":
            message = (
                f"**正在采集：{target_name}**  "
                f"\n点云随有效视点逐步生长；{learning.message or '正在环拍'}"
            )
        elif phase == "training":
            _percent, message = self.training_ui()
        elif phase == "passed":
            _percent, message = self.training_ui()
        elif phase == "failed":
            _percent, message = self.training_ui()
        elif phase == "dataset_ready":
            message = f"**{target_name}的数据已就绪**  \n可开始小规模增量训练。"
        elif phase == "target_ready":
            message = f"**待学习：{target_name}**  \n{learning.message}，请采集多视角数据。"
        else:
            message = "场景中没有已确认的可学习对象。请先通过对话指明新物体是什么。"

        _wrist, cloud = self.enroll_panels()
        train_percent, _train_text = self.training_ui()
        if not self._read_still_current(gen, session, orch):
            return {
                "phase": "empty", "message": "场景切换中，请稍候。",
                "collect": False, "cancel": False, "train": False,
                "cloud": None, "coverage": "", "train_percent": 0.0,
                "objects": [], "selected": None,
                "recollect": False,
            }
        return {
            "phase": phase,
            "message": message,
            "collect": learning.collect_visible and selected is not None,
            # 显隐严格绑定阶段，避免定时刷新残留上一阶段按钮。
            "cancel": phase == "capturing",
            "train": (learning.train_visible or phase == "failed")
            and selected is not None,
            "cloud": cloud if phase == "capturing" else None,
            "coverage": learning_coverage_html(learning.to_dict())
            if phase == "capturing" else "",
            "train_percent": train_percent,
            "objects": objects,
            "selected": selected,
            "recollect": phase == "dataset_ready" and selected is not None,
        }

    def select_learning_target(self, slug: str | None):
        """UI 单选待学习对象；当前后端单 guest，结构按多对象列表保留。"""
        state = self.learning_panel_ui()
        valid = {item["slug"] for item in state.get("objects", [])}
        self._selected_learning_slug = slug if slug in valid else None
        return None

    def btn_enroll_recollect(self):
        """归档所选对象的已就绪数据，使其回到可重新采集状态。"""
        slug = getattr(self, "_selected_learning_slug", None)
        if not slug:
            self._append("assistant", "请先单选要重新采集的对象。")
            return self.history()
        snap = self.training.snapshot()
        if snap.get("running"):
            self._append("assistant", "训练正在进行，不能清理当前训练数据。")
            return self.history()
        try:
            from lingxi.perception.enrollment import archive_enroll_dataset
            backup = archive_enroll_dataset(
                REPO_ROOT / "artifacts" / "dataset", slug)
        except (OSError, ValueError) as exc:
            self._append("assistant", f"无法准备重新采集：{exc}")
            return self.history()
        orch = getattr(self, "orch", None)
        if orch is not None and hasattr(orch, "reset_enrollment_progress"):
            orch.reset_enrollment_progress()
        if backup is None:
            self._append("assistant", "当前没有可归档的数据，可以直接重新采集。")
        else:
            self._append("assistant", "旧数据已归档，可以重新采集。")
            self.logger.log(
                "ui", "enrollment_dataset_archived",
                slug=slug, backup=str(backup),
            )
        return self.history()

    def _apply_training_model_owner(self, *, allow_pending: bool) -> None:
        """仅机器人所有者线程调用；加载成功后才替换世界模型。"""
        self._last_reset_model_message = ""
        controller = getattr(self, "training", None)
        session = getattr(self, "session", None)
        spec = getattr(self, "spec", None)
        if controller is None or session is None or getattr(spec, "key", None) != "desk":
            return
        pending = controller.pending_activation() if allow_pending else {}
        weights = pending.get("weights_path") if pending.get("activatable") else None
        is_pending = bool(weights)
        if not weights:
            weights = controller.activated_weights
        if not weights:
            return
        try:
            session.world.replace_model(weights, FINAL_CLASS_ORDER)
            if hasattr(session.world, "set_learned_guest_ids"):
                session.world.set_learned_guest_ids({"rubiks_01"})
        except Exception as exc:  # 新模型失败时 world 保留旧模型
            if is_pending:
                controller.mark_activation_failed(str(exc))
                self._last_reset_model_message = (
                    f"场景已重置，但新模型加载失败，仍使用原模型：{exc}"
                )
            self.logger.log("ui", "training_model_activation_failed", error=repr(exc))
            return
        if is_pending:
            controller.mark_activated(weights)
            self._last_reset_model_message = "场景已重置，已启用刚训练好的魔方模型。"
            self.logger.log("ui", "training_model_activated", weights=str(weights))

    def enroll_panels(self):
        """只读腕相机 / 点云快照；永不 render。"""
        mode, gen, session, orch, _ = self._capture_read_refs()
        if mode != "ok" or orch is None:
            return None, None
        imgs_fn = getattr(orch, "enrollment_images", None)
        if not callable(imgs_fn):
            return None, None
        wrist, cloud = imgs_fn()
        if not self._read_still_current(gen, session, orch):
            return None, None
        return wrist, cloud

    def voice_discard_incomplete(self):
        """PTT 松开：丢弃未完成 VAD 缓冲（不入队、不发送）。已截句入队的不受影响。"""
        with self._vad_lock:
            self._vad_reset()
        return None

    def btn_reset(self):
        self.logger.log("ui", "button", name="reset")
        drained = 0
        with self._switch_lock:
            self._switching = True
            try:
                orch = getattr(self, "orch", None)
                if orch is not None:
                    orch.cancel()
                    orch.wait(60)
                    orch.close()
                    self.orch = None
                self._run_on_owner(self._reset_owner, name="lingxi-reset", timeout=120.0)
                with self._chat_lock:
                    drained = len(self._events)
                    self._events.clear()
            except Exception as e:  # noqa: BLE001
                import traceback
                self.logger.log("ui", "reset_failed", error=repr(e),
                                traceback=traceback.format_exc())
                try:
                    self._cleanup_partial_build()
                    self._stop_owner(30)
                except Exception:  # noqa: BLE001
                    pass
                self._invalidate_scene()
                self._append("assistant", f"重置失败：{e}")
                return self.history()
            finally:
                self._switching = False
        self.logger.log("ui", "reset_done", dropped_events=drained)
        self._aux_mode = AUX_MODE_RGBD
        self._aux_manual = False
        self._learning_was_active = False
        self._selected_learning_slug = None
        self._append("assistant", self._last_reset_model_message or "场景已重置。")
        return self.history()

    def _reset_owner(self):
        """仅所有者线程：reset + sync + 新编排器 start（首帧/快照发布）。"""
        if self.env is None or self.session is None:
            raise RuntimeError("reset 时场景引用已失效")
        self.env.reset(seed=self.seed)
        # reset 是训练结果唯一的首次激活闸门；失败时旧检测器保持不变。
        self._apply_training_model_owner(allow_pending=True)
        self.session.sync_after_reset()
        self._scene_gen += 1
        with self.session._frame_lock:
            self.session.scene_generation = self._scene_gen
            self.session.last_frame = None
        if self.dm is not None:
            self.dm.reset()
            self.dm.clear_history()
        from lingxi.scene.catalog import clear_taught_attributes
        clear_taught_attributes()
        if hasattr(self.session.world, "reset"):
            self.session.world.reset()
        try:
            self.orch = Orchestrator(
                self.session, on_event=self._events.append,
                video_dir=REPO_ROOT / "artifacts" / "videos",
                logger=self.logger, continuous=self.spec.continuous,
                narration=self.spec.narration, auto_start=False)
            self.orch.start()
            self._scene_failed = False
        except Exception:
            # env/session 仍在；清掉半成品 orch，由外层 invalidate 收口
            if getattr(self, "orch", None) is not None:
                try:
                    self.orch.close()
                except Exception:  # noqa: BLE001
                    pass
                self.orch = None
            raise

    def _ctl(self, fn, name):
        ok, gen, orch, dm, snap = self._try_begin_control()
        if not ok:
            self._append("assistant", f"（当前无法{name}：场景正在切换或不可用）")
            return self.history()
        committed, payload = self._try_commit_control(gen, fn)
        accepted = committed and bool(payload)
        self.logger.log("ui", "button", name=name, accepted=accepted)
        if not committed:
            self._append("assistant", payload)
        else:
            self._append(
                "assistant",
                f"（{name}指令已发出）" if payload
                else f"（当前无法{name}：没有正在执行的任务）")
        return self.history()

    # ---------------- 定时刷新（只读 + 事件搬运，不做重活） ----------------
    @staticmethod
    def _event_should_speak(ev) -> bool:
        """执行事件是否语音播报。夹取失败只上屏、不播。"""
        kind = getattr(ev, "kind", "") or ""
        msg = getattr(ev, "message", "") or ""
        data = getattr(ev, "data", None) or {}
        if kind == "retry":
            return False
        err = data.get("error_code")
        if err == "grasp_missed":
            return False
        if "抓取" in msg and ("未成功" in msg or "没有成功" in msg):
            return False
        return kind == "plan_failed" or "协助" in msg

    def _speak(self, text: str):
        """合成一段播报并送往前端（独立线程调用，不阻塞 tick）。"""
        gen = getattr(self, "_tts_gen", 0)
        path = self.tts.synthesize(text)
        if getattr(self, "_tts_gen", 0) != gen:
            return  # 合成期间被打断
        if path:
            import time as _t
            self._last_spoken = text
            with getattr(self, "_interrupt_lock", threading.Lock()):
                if getattr(self, "_tts_gen", 0) == gen:
                    self._tts_out.append(path)
            self._last_tts_at = _t.time()

    def tick(self):
        mode, gen, session, orch, events = self._capture_read_refs()
        if mode == "switching":
            return (self._history_for_tick(), None, "场景切换中……",
                    aux_empty_frame(),
                    gr.skip(), aux_label_for(AUX_MODE_RGBD),
                    AUX_MODE_TO_CHOICE[AUX_MODE_RGBD], gr.skip())
        if mode != "ok":
            return (self._history_for_tick(), None, "场景不可用，请重新切换。",
                    aux_empty_frame(),
                    gr.skip(), aux_label_for(AUX_MODE_RGBD),
                    AUX_MODE_TO_CHOICE[AUX_MODE_RGBD], gr.skip())
        # 事件搬运用捕获的 events 引用；若已换代则跳过
        if events is not None and self._read_still_current(gen, session, orch):
            while events:
                ev = events.popleft()
                if ev.kind == "plan_cancelled":
                    self._note_plan_cancelled_metric()
                    # INTERRUPT-01 已发布「已暂停，等你下一句。」，避免再刷旧取消句
                    if getattr(self, "_last_cancel_metrics", None):
                        continue
                if ev.message and ev.kind != "video_saved":
                    self._append("assistant", ev.message)
                    if LingxiApp._event_should_speak(ev):
                        threading.Thread(target=self._speak, args=(ev.message,),
                                         daemon=True).start()
        self._maybe_ask_low_conf()
        frame, status, _percep = self._read_view_bundle()
        aux = self.aux_frame()
        aux_mode = self.effective_aux_mode()
        stop_audio, stop_sig, did_stop = self._tts_stop_payload()
        if did_stop:
            tts = stop_audio  # None → 清空正在播的 audio
        else:
            tts = self._tts_out.popleft() if self._tts_out else gr.skip()
        return (
            self._history_for_tick(), frame, status, aux, tts,
            aux_label_for(aux_mode), AUX_MODE_TO_CHOICE[aux_mode],
            stop_sig,
        )

    def _maybe_ask_low_conf(self):
        """低置信主动问询已关闭：入盒遮挡等常见误检不应打断演示对话。

        原 O1 行为：空闲时见 last_low_conf 就问「那是什么」（如香蕉入盒后）。
        用户要求不主动发问；仍保留方法与 tick 调用点，便于日后开关恢复。
        """
        return


# ---------------------------------------------------------------------------
# UI-01 布局 / 通讯入口（纯展示层；不改感知数据、线程归属、业务功能）
# ---------------------------------------------------------------------------
APP_TITLE = "灵犀万象"
# 空格切换启停流式麦克风（非按住 PTT）；点按声波按钮同样生效。
PTT_MODE = "space_toggle"
PTT_CAPABLE = False

# 主预览宽视口三列；≤1280 断点后全局独占一行，辅助列+状态同组并排（状态不单独换行）
MAIN_GRID_BREAKPOINT_PX = 1280
GLOBAL_VIEW_MAX_W = 960  # 源图 960×720
GLOBAL_VIEW_ASPECT = "4 / 3"
GLOBAL_VIEW_MAX_H = 720  # 960×720 → 列内预览总高上限
# R4：竖向 RGBD（典型 640×960）宽高比驱动辅助列宽；禁止 400–520 硬带宽
AUX_PREVIEW_ASPECT = "2 / 3"  # width / height；compose_rgbd_vertical 输出
STATUS_COL_MAX_W = 340  # 为对象列表与采集点云留出空间
UI_CONTAINER_MAX_W = 1680  # 为宽预览列+全局余量留空间
COMPOSE_WRAP_BREAKPOINT_PX = 720  # 窄屏通讯行才整体换行
AUX_MODE_CTRL_H = "2.25rem"  # 模式选择固定小高度


def newest_turns_first(messages: list[dict]) -> list[dict]:
    """对话严格按时间倒序：最新一条在最上面。

    机器人答复晚于用户问题到达，因此也会压在对应问题上方。
    （保留函数名以免牵动测试/调用点。）
    """
    return list(reversed(messages))


def compose_rgbd_vertical(panel):
    """展示层：把横向检测|深度并图重组成上下堆叠。

    仅处理已有带锁 viz 缓存的展示副本；不触发 render / RGBD / 推理，不改感知数据源。
    典型输入 1280×480（两幅 640×480 左右拼），输出 640×960。
    """
    import numpy as np

    if panel is None:
        return None
    arr = np.asarray(panel)
    if arr.ndim < 2:
        return arr
    h, w = int(arr.shape[0]), int(arr.shape[1])
    # 横向并图：宽显著大于高（两幅等宽左右拼）
    if w < int(h * 1.5):
        return arr
    mid = w // 2
    top, bot = arr[:, :mid], arr[:, mid: mid + mid]
    if top.shape[1] != bot.shape[1]:
        m = min(top.shape[1], bot.shape[1])
        top, bot = top[:, :m], bot[:, :m]
    return np.concatenate([top, bot], axis=0)


UI_CSS = """
:root {
  --lingxi-compose-h: 40px;
  --lingxi-global-max: 960px;
  --lingxi-global-max-h: 720px;
  --lingxi-aux-aspect: 2 / 3;
  --lingxi-aux-mode-h: 2.25rem;
  --lingxi-status-col-max: 340px;
  --lingxi-card-border: #d0d5dd;
  --lingxi-card-bg: #f7f8fa;
  --lingxi-compose-wrap-bp: 720px;
  --lingxi-preview-fixed-h: 628px;
}
.gradio-container { max-width: 1680px !important; padding-top: 8px !important; }
/* A：顶栏紧凑，左右同行，无巨量留白 */
#app-title {
  margin: 0 !important; padding: 0 !important; min-height: 0 !important;
  /* Gradio 会内联 overflow:auto；紧凑标题行在部分浏览器中会露出滚动条滑块。 */
  overflow: hidden !important;
}
#app-title h1, #app-title h2, #app-title p {
  margin: 0 !important; line-height: 1.15 !important; font-size: 1.35rem !important;
}
.title-row {
  align-items: center !important; gap: 10px !important;
  margin: 0 0 6px !important; min-height: 0 !important;
  flex-wrap: nowrap !important;
  max-height: 48px !important;
  overflow: visible;
}
.title-row > * { min-height: 0 !important; }
.scene-switch {
  display: flex !important; flex-direction: row !important; align-items: center !important;
  gap: 8px !important; flex-wrap: nowrap !important; white-space: nowrap;
  max-width: 390px; margin: 0 !important; padding: 0 !important;
  min-height: 0 !important; flex: 0 0 auto !important;
}
#scene-dropdown {
  margin: 0 !important; min-height: 0 !important; flex: 1 1 auto !important;
  min-width: 140px !important; max-width: 220px;
}
#btn-reset {
  height: 36px !important; min-height: 36px !important;
  min-width: 84px !important; width: 84px !important;
  padding: 4px 10px !important; white-space: nowrap !important;
  flex: 0 0 84px !important;
}
#scene-dropdown input, #scene-dropdown .wrap, #scene-dropdown .wrap-inner {
  min-height: 36px !important; height: 36px !important; margin: 0 !important;
}

/* B：主区 CSS Grid 等高三列。全局 4:3 是唯一的行高来源；辅助列不得反向撑高。 */
#main-preview.lingxi-main-row, .lingxi-main-row {
  display: grid !important;
  grid-template-columns:
    minmax(0, 2fr)
    minmax(280px, 1fr)
    minmax(280px, var(--lingxi-status-col-max));
  align-items: stretch !important;
  gap: 10px !important;
  width: 100% !important;
  min-width: 0 !important;
  overflow-x: hidden;
  margin: 0 0 8px !important;
}
.lingxi-main-row > * { min-width: 0 !important; }
.lingxi-main-row > :nth-child(1) { grid-column: 1; grid-row: 1; }
.lingxi-main-row > :nth-child(2) { grid-column: 2; grid-row: 1; }
.lingxi-main-row > :nth-child(3) { grid-column: 3; grid-row: 1; }

/* 全局：宽=min(列,960)，aspect-ratio 4/3 撑开行高；contain 不裁切关键内容 */
#global-view {
  width: 100%;
  max-width: var(--lingxi-global-max);
  justify-self: start;
  align-self: start !important;
  height: max-content !important;
  margin: 0 !important;
  min-height: 0 !important;
}
#global-view .label-wrap {
  font-size: 12px !important; line-height: 1.2 !important; margin-bottom: 2px !important;
}
#global-view .image-container {
  width: min(100%, var(--lingxi-global-max));
  max-width: var(--lingxi-global-max);
  aspect-ratio: 4 / 3;
  height: auto !important;
  min-height: 0 !important;
  max-height: var(--lingxi-global-max-h) !important;
  background: #111 !important;
  transition: none !important;
  animation: none !important;
}
#global-view img {
  width: 100% !important;
  height: 100% !important;
  max-width: var(--lingxi-global-max);
  max-height: var(--lingxi-global-max-h) !important;
  object-fit: contain !important;
  object-position: center;
  transition: none !important;
  animation: none !important;
}

/* 辅助列：只跟随全局列行高；仅模式选择+单图。 */
#aux-preview-col {
  display: flex !important;
  flex-direction: column !important;
  gap: 4px !important;
  align-self: stretch !important;
  height: 100% !important;
  max-height: none !important;
  aspect-ratio: auto !important;
  width: 100%;
  max-width: none;
  overflow: hidden;
  min-width: 0 !important;
  box-sizing: border-box;
  margin: 0 !important;
  padding: 0 !important;
}
#aux-mode-switch {
  flex: 0 0 var(--lingxi-aux-mode-h) !important;
  height: var(--lingxi-aux-mode-h) !important;
  max-height: var(--lingxi-aux-mode-h) !important;
  min-width: 0 !important;
  margin: 0 !important;
  overflow: visible;
}
#aux-mode-switch .label-wrap,
#aux-mode-switch span[data-testid="block-info"] { display: none !important; }
#aux-mode-switch .wrap,
#aux-mode-switch .container,
#aux-mode-switch .wrap-inner,
#aux-mode-switch .secondary-wrap {
  min-height: 0 !important; margin: 0 !important; padding: 0 !important;
  height: var(--lingxi-aux-mode-h) !important;
}
#aux-mode-switch input {
  font-size: 12px !important; line-height: 1.2 !important;
  min-height: 0 !important;
  height: calc(var(--lingxi-aux-mode-h) - 2px) !important;
  margin: 0 !important;
}
/* 双相机点选：Radio 渲染为紧凑分段按钮，不产生遮挡预览的浮层。 */
#aux-mode-switch .wrap,
#aux-mode-switch [role="radiogroup"] {
  display: grid !important; grid-template-columns: 1fr 1fr !important;
  gap: 4px !important; width: 100% !important;
}
#aux-mode-switch label {
  min-height: 32px !important; height: 32px !important;
  margin: 0 !important; padding: 5px 8px !important;
  border: 1px solid #d0d5dd !important; border-radius: 7px !important;
  justify-content: center !important; white-space: nowrap !important;
  background: #fff !important; font-size: 12px !important;
}
#aux-mode-switch label:has(input:checked) {
  color: #067647 !important; border-color: #12b76a !important;
  background: #ecfdf3 !important; font-weight: 600 !important;
}
#aux-mode-switch label input { display: none !important; }
#aux-mode-switch label span { display: inline !important; }
#aux-preview {
  flex: 1 1 0 !important;
  width: 100%;
  min-width: 0 !important;
  min-height: 0 !important;
  overflow: hidden;
  margin: 0 !important;
}
#aux-preview .image-container {
  width: 100%;
  height: 100% !important;
  min-height: 0 !important;
  max-height: none !important;
  aspect-ratio: unset;
  background: #f4f5f7 !important;
  transition: none !important;
  animation: none !important;
}
#aux-preview img {
  width: 100% !important;
  height: 100% !important;
  max-height: none !important;
  object-fit: contain !important;
  object-position: center top;
  transition: none !important;
  animation: none !important;
}
#aux-preview .label-wrap {
  font-size: 12px !important; line-height: 1.2 !important; margin-bottom: 2px !important;
}
#aux-preview .upload-container,
#aux-preview .upload-container .wrap {
  min-height: 0 !important; height: 100% !important; padding: 0 !important;
  font-size: 12px !important; background: #f4f5f7 !important;
  border: 1px dashed #c5cad3 !important; border-radius: 6px; color: #667085 !important;
}
#aux-preview .upload-container .icon-wrap,
#aux-preview .upload-container svg { display: none !important; }

/* C：状态卡边框/圆角/内边距；与主区等高可滚动。
   默认三行：标题 / 状态(≤36%) / 在线学习(1fr)——desk 用。
   学习区隐藏（package）时改为两行，状态占满剩余高度，避免下半空白。 */
#status-panel.lingxi-info-card,
.lingxi-info-card {
  display: grid !important;
  grid-template-rows: auto minmax(0, 36%) minmax(220px, 1fr) !important;
  border: 1px solid var(--lingxi-card-border) !important;
  border-radius: 10px !important;
  background: var(--lingxi-card-bg) !important;
  padding: 10px 12px !important;
  box-sizing: border-box !important;
  overflow-y: hidden !important;
  overflow-x: hidden !important;
  width: 100%;
  max-width: var(--lingxi-status-col-max);
  height: 100% !important;
  max-height: none;
  align-self: stretch !important;
  min-width: 0 !important;
  margin: 0 !important;
}
/* package：显式 class（比 :has 更稳，不依赖 Gradio hide DOM 形态） */
#status-panel.status-full {
  grid-template-rows: auto minmax(0, 1fr) !important;
}
#status-panel.status-full #status-md {
  max-height: none !important;
  height: 100% !important;
  min-height: 0 !important;
}
#status-panel.status-full #learning-panel {
  display: none !important;
  height: 0 !important;
  min-height: 0 !important;
  flex: 0 0 0 !important;
  overflow: hidden !important;
  margin: 0 !important;
  padding: 0 !important;
  border: none !important;
}
#status-card-title { margin: 0 0 6px !important; }
#status-card-title h3, #status-card-title p {
  margin: 0 !important; font-size: 0.95rem !important;
  font-weight: 600 !important; line-height: 1.3 !important;
}
#status-md {
  font-size: 0.9rem; line-height: 1.45;
  min-height: 0 !important; max-height: none !important;
  overflow-y: auto !important;
}
#status-md strong { font-weight: 600; }
#status-md p { margin: 0.3em 0 !important; }
#status-md ul { margin: 0.25em 0 0.5em 1.1em !important; padding: 0 !important; }
#learning-head {
  display: flex !important; align-items: center !important;
  gap: 5px !important; margin: 10px 0 0 !important; padding-top: 9px !important;
  border-top: 1px solid var(--lingxi-card-border);
  min-height: 34px !important;
}
#learning-panel {
  flex-direction: column !important;
  min-height: 0 !important; height: 100% !important;
  overflow-y: auto !important; overflow-x: hidden !important;
}
/* 可见时才强制 flex；勿用 display:!important 覆盖 Gradio visible=False/"hidden"。 */
#learning-panel:not(.hide):not([style*="display: none"]):not([aria-hidden="true"]) {
  display: flex !important;
}
/* package 用 visible="hidden"：显式清零占位，避免仍吃 status-panel flex。 */
#learning-panel.hide,
#learning-panel[style*="display: none"],
#learning-panel[aria-hidden="true"] {
  display: none !important;
  height: 0 !important;
  min-height: 0 !important;
  flex: 0 0 0 !important;
  overflow: hidden !important;
  margin: 0 !important;
  padding: 0 !important;
  border: none !important;
  visibility: hidden !important;
  opacity: 0 !important;
  pointer-events: none !important;
}
#learning-panel.hide *,
#learning-panel[style*="display: none"] *,
#learning-panel[aria-hidden="true"] * {
  display: none !important;
  visibility: hidden !important;
  height: 0 !important;
  max-height: 0 !important;
  overflow: hidden !important;
}
/* 采集中切成纯点云工作区：仅保留右上角取消按钮。 */
#learning-panel.lingxi-capturing #learning-head,
#learning-panel.lingxi-capturing #learning-targets,
#learning-panel.lingxi-capturing #learning-status,
#learning-panel.lingxi-capturing #learning-coverage,
#learning-panel.lingxi-capturing #training-progress,
#learning-panel.lingxi-capturing #btn-enroll,
#learning-panel.lingxi-capturing #btn-train,
#learning-panel.lingxi-capturing #btn-recollect { display: none !important; }
#learning-panel.lingxi-capturing #learning-object-row {
  flex: 0 0 32px !important; min-height: 32px !important;
  justify-content: flex-end !important; margin: 0 0 4px !important;
}
#learning-panel.lingxi-capturing #learning-actions {
  width: auto !important; margin-left: auto !important;
}
#learning-panel.lingxi-capturing #learning-cloud {
  flex: 1 1 0 !important; width: 100% !important;
  min-height: 0 !important; max-height: none !important; margin: 0 !important;
}
#learning-panel.lingxi-capturing #learning-cloud .image-container {
  height: 100% !important; min-height: 0 !important;
}
#learning-object-row {
  display: flex !important; align-items: flex-start !important;
  gap: 6px !important; margin: 6px 0 2px !important;
  width: 100% !important; min-width: 0 !important;
}
#learning-targets {
  flex: 1 1 auto !important; min-width: 0 !important;
  margin: 0 !important;
}
#learning-targets [role="radiogroup"], #learning-targets .wrap {
  display: flex !important; flex-direction: column !important;
  gap: 4px !important; width: 100% !important;
}
#learning-targets label {
  min-height: 32px !important; margin: 0 !important; padding: 5px 8px !important;
  border: 1px solid #d0d5dd !important; border-radius: 7px !important;
  background: #fff !important; font-size: 12px !important;
}
#learning-targets label:has(input:checked) {
  border-color: #12b76a !important; background: #ecfdf3 !important;
  color: #067647 !important; font-weight: 600 !important;
}
#learning-actions {
  display: flex !important; flex: 0 0 auto !important;
  gap: 4px !important; justify-content: flex-end !important;
  margin: 0 !important; min-width: 0 !important;
}
#learning-title { flex: 1 1 auto !important; min-width: 0 !important; margin: 0 !important; }
#learning-title h3, #learning-title p {
  margin: 0 !important; font-size: 0.95rem !important;
  font-weight: 600 !important; line-height: 1.3 !important;
}
/* Gradio 6 Button 用 class=hidden（display:none 无 !important）。
   不得对 hidden 按钮再写 display:!important，否则取消键假显示、
   JS 误判仍在采集、lingxi-capturing 卡死、列表/训练被藏。 */
#learning-actions button:not(.hidden):not(.hide) {
  min-width: 76px !important; width: 100% !important; height: 30px !important;
  padding: 3px 10px !important; font-size: 12px !important; white-space: nowrap !important;
  display: inline-flex !important; align-items: center !important;
  justify-content: center !important; overflow: hidden !important;
}
#btn-enroll.hidden, #btn-enroll-cancel.hidden, #btn-train.hidden,
#btn-recollect.hidden, #learning-actions button.hidden,
#btn-enroll.hide, #btn-enroll-cancel.hide, #btn-train.hide,
#btn-recollect.hide, #learning-actions button.hide,
#learning-cloud.hidden, #learning-cloud.hide {
  display: none !important;
}
#btn-enroll, #btn-enroll-cancel, #btn-train {
  flex: 0 0 76px !important; width: 76px !important; min-width: 76px !important;
  max-width: 76px !important; margin: 0 !important;
}
#btn-recollect {
  flex: 0 0 32px !important; width: 32px !important; min-width: 32px !important;
  max-width: 32px !important; margin: 0 !important; padding: 2px !important;
  font-size: 18px !important; line-height: 1 !important;
}
#learning-status {
  font-size: 0.82rem !important; line-height: 1.4 !important;
  margin: 6px 0 !important;
}
#learning-status p { margin: 0.2em 0 !important; }
#learning-cloud {
  flex: 1 1 0 !important; min-height: 120px !important;
  max-height: 100% !important;
  margin: 5px 0 !important; background: #101828 !important;
  border-radius: 8px !important; overflow: hidden !important;
}
#learning-cloud .image-container {
  height: 100% !important; min-height: 120px !important; background: #101828 !important;
}
#learning-cloud img {
  width: 100% !important; height: 100% !important; object-fit: contain !important;
  background: #101828 !important;
}
#learning-cloud .label-wrap { font-size: 11px !important; }
#learning-coverage { margin: 5px 0 0 !important; }
.coverage-strip {
  display: grid; grid-template-columns: 1fr 1fr; gap: 4px;
}
.coverage-strip span {
  padding: 4px 6px; border-radius: 6px; background: #eef2f6;
  font-size: 11px; color: #344054; text-align: center;
}
#scene-hint {
  margin-top: 8px !important; padding-top: 8px !important;
  border-top: 1px solid var(--lingxi-card-border);
  font-size: 0.85rem !important; color: #555; line-height: 1.4;
}
#scene-hint p { margin: 0 !important; }
#training-status {
  margin-top: 8px !important; padding-top: 8px !important;
  border-top: 1px solid var(--lingxi-card-border);
  font-size: 0.82rem !important; line-height: 1.35 !important;
}
#training-status p { margin: 0 !important; }
#training-progress { margin: 6px 0 0 !important; min-height: 0 !important; }
#training-progress .training-bar {
  position: relative; height: 16px; border-radius: 8px; overflow: hidden;
  background: #e4e7ec; color: #344054; font-size: 10px; line-height: 16px;
  text-align: center;
}
#training-progress .training-bar-fill {
  position: absolute; inset: 0 auto 0 0; background: #07c160;
  transition: width .2s linear;
}
#training-progress .training-bar span { position: relative; z-index: 1; }

/* 宽屏三列固定同高；不再由 JavaScript 测量或回写布局。 */
@media (min-width: 1281px) {
  #main-preview.lingxi-main-row, .lingxi-main-row {
    grid-template-rows: var(--lingxi-preview-fixed-h) !important;
  }
  #global-view {
    height: var(--lingxi-preview-fixed-h) !important;
    max-height: var(--lingxi-preview-fixed-h) !important;
  }
  #global-view .image-container {
    height: 100% !important;
    max-height: var(--lingxi-preview-fixed-h) !important;
    aspect-ratio: auto !important;
  }
  #aux-preview-col,
  #status-panel.lingxi-info-card,
  .lingxi-info-card {
    height: var(--lingxi-preview-fixed-h) !important;
    max-height: var(--lingxi-preview-fixed-h) !important;
    min-height: 0 !important;
  }
  #status-panel > *, #learning-panel > * { min-height: 0; }
}

/* E：≤1280 纵向重排；全局独占一行，辅助+状态同行 */
@media (max-width: 1280px) {
  #main-preview.lingxi-main-row, .lingxi-main-row {
    grid-template-columns: auto minmax(0, 1fr);
    grid-template-rows: auto auto;
    justify-content: start;
  }
  .lingxi-main-row > :nth-child(1) {
    grid-column: 1 / -1; grid-row: 1;
  }
  .lingxi-main-row > :nth-child(2) {
    grid-column: 1; grid-row: 2;
  }
  .lingxi-main-row > :nth-child(3) {
    grid-column: 2; grid-row: 2;
  }
  #global-view, #global-view .image-container { max-width: min(100%, var(--lingxi-global-max)); }
  #aux-preview-col {
    aspect-ratio: var(--lingxi-aux-aspect);
    width: auto;
    max-width: min(42vw, 320px);
    max-height: 480px;
    min-height: 240px;
    height: auto !important;
    justify-self: start;
  }
  #status-panel.lingxi-info-card,
  .lingxi-info-card {
    max-width: none; max-height: 480px; min-height: 240px;
  }
}

/* D：通讯行 1920 必须同行；对话默认折叠；播报不占大块 */
#compose-row.lingxi-compose, .lingxi-compose {
  display: flex !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  gap: 8px !important;
  width: 100% !important;
  min-width: 0 !important;
  margin: 0 0 4px !important;
}
#compose-input-half {
  display: flex !important; align-items: center !important;
  flex-wrap: nowrap !important;
  gap: 0 !important; flex: 1 1 50% !important;
  width: 50% !important; min-width: 0 !important; margin: 0 !important;
  height: var(--lingxi-compose-h) !important;
  border: 1px solid #d0d5dd !important; border-radius: 9px !important;
  background: #fff !important; overflow: hidden !important;
}
#mic-audio {
  min-width: var(--lingxi-compose-h) !important; width: var(--lingxi-compose-h) !important;
  height: var(--lingxi-compose-h) !important; max-width: var(--lingxi-compose-h) !important;
  padding: 0 !important; margin: 0 !important; border: 0 !important; border-radius: 0 !important;
  border-right: 1px solid #e4e7ec !important; font-size: 0 !important;
  background: #fff !important; overflow: hidden !important;
  line-height: 1 !important; flex: 0 0 auto !important;
  position: relative !important; z-index: 1 !important;
  isolation: isolate !important;
}
/* Gradio 用按钮自身橙红圆形背景画图标，藏 svg 无效；整棵子树视觉透明，点击仍穿透到按钮 */
#mic-audio > *:not(#lingxi-mic-face) {
  opacity: 0 !important;
}
#mic-audio .audio-container, #mic-audio .mic-wrap, #mic-audio .controls,
#mic-audio .record-button, #mic-audio .stop-button, #mic-audio button {
  width: var(--lingxi-compose-h) !important; min-width: var(--lingxi-compose-h) !important;
  height: var(--lingxi-compose-h) !important; min-height: var(--lingxi-compose-h) !important;
  padding: 0 !important; margin: 0 !important; border: 0 !important;
  position: absolute !important; inset: 0 !important;
  background: transparent !important; box-shadow: none !important;
}
/* JS 注入的不透明脸：盖住一切原生橙红；pointer-events:none 保证仍能点到下层按钮 */
#lingxi-mic-face {
  position: absolute !important; inset: 0 !important;
  z-index: 50 !important; pointer-events: none !important;
  display: flex !important; align-items: center !important; justify-content: center !important;
  background: #fff !important; opacity: 1 !important;
  border: 0 !important; margin: 0 !important; padding: 0 !important;
}
#lingxi-mic-face::after {
  content: ""; width: 26px; height: 26px; flex: 0 0 auto;
  background: center / contain no-repeat url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 28 28' fill='none' stroke='%23344054' stroke-width='2.3' stroke-linecap='round'%3E%3Cpath d='M6 11 A4 4 0 0 1 6 17'/%3E%3Cpath d='M10 8 A8 8 0 0 1 10 20'/%3E%3Cpath d='M14 5 A12 12 0 0 1 14 23'/%3E%3C/svg%3E");
}
body.lingxi-voice-mode #mic-audio,
#compose-input-half.lingxi-voice-mode #mic-audio {
  background: #07c160 !important; border-color: #07c160 !important;
}
body.lingxi-voice-mode #lingxi-mic-face,
#compose-input-half.lingxi-voice-mode #lingxi-mic-face {
  background: #07c160 !important;
}
body.lingxi-voice-mode #lingxi-mic-face::after,
#compose-input-half.lingxi-voice-mode #lingxi-mic-face::after {
  width: 14px; height: 14px;
  border-radius: 50%;
  background: #fff !important;
  background-image: none !important;
  animation: lingxi-mic-breathe 1.15s ease-in-out infinite alternate;
}
@keyframes lingxi-mic-breathe {
  from { transform: scale(0.82); opacity: 0.72; }
  to { transform: scale(1.08); opacity: 1; }
}
#compose-box textarea, #compose-box input {
  min-height: var(--lingxi-compose-h) !important; height: var(--lingxi-compose-h) !important;
  max-height: var(--lingxi-compose-h) !important; padding-top: 8px !important;
  padding-bottom: 8px !important; resize: none !important;
  position: relative !important; z-index: 3 !important;
  pointer-events: auto !important; cursor: text !important;
}
/* 与 mic 并排时必须可收缩；否则 flex 换行后被 overflow:hidden 裁掉，点击白区打不中 input。 */
#compose-box {
  flex: 1 1 0 !important; min-width: 0 !important; width: auto !important;
  max-width: 100% !important;
  border: 0 !important; box-shadow: none !important; background: transparent !important;
  position: relative !important; z-index: 2 !important; pointer-events: auto !important;
}
#compose-box > div { border: 0 !important; box-shadow: none !important; background: transparent !important; }
/* pending 遮罩不得截获键鼠；提交中仍允许继续点选输入框。 */
#compose-box [data-testid="status-tracker"] {
  pointer-events: none !important;
}
/* 录音区声波：几何/配色对齐 Gradio 播报 WaveSurfer（barWidth=2, gap=2, 灰条） */
#voice-waveform {
  display: none !important; flex: 1 1 0 !important;
  height: var(--lingxi-compose-h) !important; min-width: 0 !important;
  border: 0; border-radius: 0; background: #f7f8fa;
  align-items: center; justify-content: stretch; gap: 0;
  margin: 0 !important; padding: 4px 8px !important;
  box-sizing: border-box !important;
}
#voice-wave-canvas {
  display: block; width: 100% !important; height: 32px !important;
  max-height: 32px !important; flex: 1 1 auto !important; min-width: 0 !important;
}
#voice-rms {
  display: none !important; width: 0 !important; height: 0 !important;
  overflow: hidden !important; position: absolute !important;
  pointer-events: none !important;
}
/* 录音中：输入框换成声波，条高跟麦克风能量，便于确认「有没有在说话」 */
body.lingxi-voice-mode #compose-box,
#compose-input-half.lingxi-voice-mode #compose-box { display: none !important; }
body.lingxi-voice-mode #compose-input-half,
#compose-input-half.lingxi-voice-mode {
  background: #f7f8fa !important;  /* 与播报半区同底 */
}
body.lingxi-voice-mode #voice-waveform,
#compose-input-half.lingxi-voice-mode #voice-waveform {
  display: flex !important;
}
#reply-audio-half {
  flex: 1 1 50% !important; width: 50% !important; min-width: 0 !important;
  min-height: var(--lingxi-compose-h) !important;
  height: var(--lingxi-compose-h) !important;
  margin: 0 !important; padding: 0 !important; position: relative !important;
  /* 圆角裁剪落在外层，避免内层圆角与外层直角白底错位露空白 */
  overflow: hidden !important;
  border: 1px solid #d0d5dd !important; border-radius: 9px !important;
  background: #f7f8fa !important; box-sizing: border-box !important;
}
#reply-audio {
  width: 100% !important; min-width: 0 !important;
  height: var(--lingxi-compose-h) !important; margin: 0 !important; padding: 0 !important;
  overflow: hidden !important;
}
#reply-audio > [data-testid="block-label"],
#reply-audio > .icon-button-wrapper,
#reply-audio .timestamps,
#reply-audio .control-wrapper,
#reply-audio .settings-wrapper,
#reply-audio .rewind,
#reply-audio .skip,
#reply-audio .label-wrap,
#reply-audio [data-testid="block-info"],
/* 空闲占位文案/残影 */
#reply-audio .empty,
#reply-audio .empty * { display: none !important; }
#reply-audio .component-wrapper {
  position: relative !important; width: 100% !important;
  height: var(--lingxi-compose-h) !important; min-height: var(--lingxi-compose-h) !important;
  padding: 4px 6px 4px 42px !important; margin: 0 !important; box-sizing: border-box !important;
  /* 边框/圆角改由 #reply-audio-half 承担，避免双重圆角四角露白 */
  border: 0 !important; border-radius: 0 !important; background: #f7f8fa !important;
}
#reply-audio .waveform-container {
  width: 100% !important; height: 32px !important; min-height: 32px !important;
  margin: 0 !important; padding: 0 !important; overflow: hidden !important;
}
#reply-audio #waveform { width: 100% !important; height: 32px !important; }
#reply-audio .controls {
  position: absolute !important; left: 5px !important; top: 4px !important;
  display: flex !important; width: 32px !important; height: 32px !important;
  min-height: 32px !important; margin: 0 !important; padding: 0 !important;
  align-items: center !important; justify-content: center !important; background: transparent !important;
}
#reply-audio .play-pause-wrapper,
#reply-audio .play-pause-button {
  display: flex !important; width: 30px !important; height: 30px !important;
  min-width: 30px !important; min-height: 30px !important; margin: 0 !important; padding: 5px !important;
  align-items: center !important; justify-content: center !important;
}
@media (max-width: 720px) {
  #compose-row.lingxi-compose, .lingxi-compose { flex-wrap: wrap !important; }
  #compose-input-half, #reply-audio-half { flex-basis: 100% !important; width: 100% !important; }
}
#tts-stop-sig {
  display: none !important; width: 0 !important; height: 0 !important;
  margin: 0 !important; padding: 0 !important; overflow: hidden !important;
  position: absolute !important; pointer-events: none !important;
}
#chat-accordion { margin: 2px 0 !important; }
/* 对话区：只留一层纵向滚动，避免嵌套 overflow + 滚动条显隐导致左右跳动 */
#chat-log {
  height: 320px !important; max-height: 320px !important;
  overflow: hidden !important;
}
#chat-log .bubble-wrap,
#chat-log [role="log"] {
  height: 100% !important; max-height: 100% !important;
  overflow-x: hidden !important;
  overflow-y: auto !important;
  overscroll-behavior: contain;
  scrollbar-gutter: stable;
}
#chat-log .chatbot {
  height: 100% !important; overflow: hidden !important;
}
#ptt-hint-wrap, #ptt-hint { display: none !important; }
#btn-voice-commit, #btn-browser-asr {
  /* visible="hidden" 仍在 DOM；此处只做视觉隐藏，保留 JS .click() */
  position: absolute !important; width: 1px !important; height: 1px !important;
  margin: 0 !important; padding: 0 !important; overflow: hidden !important;
  clip: rect(0, 0, 0, 0) !important; border: 0 !important;
  opacity: 0 !important; pointer-events: none !important;
}
"""

UI_HEAD = """
<script>
(function () {
  // 演示捷径：?browser_asr=1 或 localStorage.lingxi_browser_asr=1
  // → 用浏览器/Mac 自带语音识别出字，再走同一文本通道；关掉即回服务器 Whisper。
  function browserAsrEnabled() {
    try {
      if (new URLSearchParams(location.search).get("browser_asr") === "1") return true;
      if (localStorage.getItem("lingxi_browser_asr") === "1") return true;
    } catch (e) {}
    return false;
  }
  // 劫持 getUserMedia：用 AnalyserNode 驱动声波（不依赖 Gradio RMS HTML 推送）
  function installMicAnalyserHook() {
    if (window.__lingxiMicHooked) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;
    window.__lingxiMicHooked = true;
    var orig = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = function (constraints) {
      return orig(constraints).then(function (stream) {
        try {
          if (constraints && constraints.audio) attachMicAnalyser(stream);
        } catch (e) {}
        return stream;
      });
    };
  }
  function attachMicAnalyser(stream) {
    if (!stream) return;
    try {
      if (window.__lingxiMicStream === stream && window.__lingxiAnalyser) return;
      if (window.__lingxiAudioCtx) {
        try { window.__lingxiAudioCtx.close(); } catch (e) {}
      }
      var Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      var ctx = new Ctx();
      var src = ctx.createMediaStreamSource(stream);
      var analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      analyser.smoothingTimeConstant = 0.55;
      src.connect(analyser);
      window.__lingxiAudioCtx = ctx;
      window.__lingxiAnalyser = analyser;
      window.__lingxiMicStream = stream;
      window.__lingxiAnalyserBuf = new Uint8Array(analyser.fftSize);
    } catch (e) {}
  }
  function liveMicRms() {
    var an = window.__lingxiAnalyser;
    var buf = window.__lingxiAnalyserBuf;
    if (!an || !buf) return null;
    try {
      if (window.__lingxiAudioCtx && window.__lingxiAudioCtx.state === "suspended") {
        window.__lingxiAudioCtx.resume();
      }
      an.getByteTimeDomainData(buf);
      var sum = 0;
      for (var i = 0; i < buf.length; i++) {
        var v = (buf[i] - 128) / 128;
        sum += v * v;
      }
      // 映射到与服务端 int16 RMS 相近量级，复用同一套条高曲线
      return Math.sqrt(sum / buf.length) * 4500;
    } catch (e) {
      return null;
    }
  }
  installMicAnalyserHook();

  function stopReplyAudio() {
    var root = document.getElementById("reply-audio");
    if (!root) return;
    root.querySelectorAll("audio").forEach(function (a) {
      try {
        a.pause();
        a.currentTime = 0;
        a.removeAttribute("src");
        a.load();
      } catch (e) {}
    });
    // Gradio/WaveSurfer 播放器：尽量停掉可见波形播放
    try {
      var ws = root.querySelector("wave");
      if (ws && ws.parentElement) {
        var media = root.querySelector("audio");
        if (media) { media.pause(); media.currentTime = 0; }
      }
    } catch (e) {}
  }
  window.__lingxiStopReplyAudio = stopReplyAudio;
  function watchTtsStop() {
    var sig = document.getElementById("tts-stop-sig");
    if (!sig) return;
    if (window.__lingxiTtsStopObs) return;
    window.__lingxiTtsStopObs = new MutationObserver(function () {
      stopReplyAudio();
    });
    window.__lingxiTtsStopObs.observe(sig, {
      childList: true, subtree: true, characterData: true, attributes: true
    });
    // 若已有 stop token 也立刻停一次
    if (sig.querySelector("[data-token]")) stopReplyAudio();
  }
  function ensureMicFace() {
    // 不透明遮罩盖住 Gradio 原生橙红圆按钮；保持为最后一个子节点。
    var root = document.getElementById("mic-audio");
    if (!root) return;
    var face = document.getElementById("lingxi-mic-face");
    if (!face) {
      face = document.createElement("div");
      face.id = "lingxi-mic-face";
      face.setAttribute("aria-hidden", "true");
    }
    if (root.lastElementChild !== face) root.appendChild(face);
  }
  function voiceWaveAccent() {
    var v = getComputedStyle(document.documentElement)
      .getPropertyValue("--color-accent").trim();
    return v || "#ff7c00";
  }
  function fillRoundRect(ctx, x, y, w, h, r) {
    var rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
    ctx.fill();
  }
  function applyVoiceBars(rms) {
    // 与播报侧 WaveSurfer 一致：barWidth=2, barGap=2, barRadius=2,
    // waveColor=rgba(128,128,128,0.5)，近端用 accent 作 progress。
    var canvas = document.getElementById("voice-wave-canvas");
    if (!canvas) return;
    var wrap = document.getElementById("voice-waveform");
    var cssW = Math.max(
      40, (wrap && wrap.clientWidth) || canvas.clientWidth || 200);
    var cssH = 32;
    var dpr = window.devicePixelRatio || 1;
    var pw = Math.floor(cssW * dpr), ph = Math.floor(cssH * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    canvas.style.width = cssW + "px";
    canvas.style.height = cssH + "px";
    var ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    var barW = 2, gap = 2, step = barW + gap;
    var n = Math.max(8, Math.floor(cssW / step));
    if (!window.__lingxiWaveLevels) window.__lingxiWaveLevels = [];
    var buf = window.__lingxiWaveLevels;
    if (!window.__lingxiVoiceOn) {
      buf.length = 0;
      return;
    }
    // int16 RMS：安静约 <200，正常说话常 400–3000+
    var level = Math.max(0, Math.min(1, (rms - 80) / 2200));
    buf.push(level);
    while (buf.length > n) buf.shift();
    var mid = cssH / 2;
    var accent = voiceWaveAccent();
    for (var i = 0; i < n; i++) {
      var idx = i - (n - buf.length);
      var v = idx >= 0 ? buf[idx] : 0;
      var h = Math.max(2, 2 + v * (cssH - 6));
      var x = i * step;
      var y = mid - h / 2;
      var live = idx >= 0 && idx >= buf.length - 4 && v > 0.04;
      ctx.fillStyle = live ? accent : "rgba(128, 128, 128, 0.5)";
      fillRoundRect(ctx, x, y, barW, h, 2);
    }
  }
  function syncVoiceBarsFromRms() {
    if (!window.__lingxiVoiceOn) {
      applyVoiceBars(0);
      return;
    }
    var rms = liveMicRms();
    if (rms == null) {
      var el = document.getElementById("lingxi-voice-rms");
      rms = el ? parseFloat(el.getAttribute("data-rms") || "0") : 0;
    }
    if (!isFinite(rms)) rms = 0;
    applyVoiceBars(rms);
  }
  function applyVoiceClass(on) {
    on = !!on;
    window.__lingxiVoiceOn = on;
    document.body.classList.toggle("lingxi-voice-mode", on);
    var compose = document.getElementById("compose-input-half");
    if (compose) compose.classList.toggle("lingxi-voice-mode", on);
    var root = document.getElementById("mic-audio");
    if (root) root.title = on ? "正在听，再按空格结束并发送" : "按空格开始语音";
    ensureMicFace();
    if (!on) window.__lingxiWaveLevels = [];
    syncVoiceBarsFromRms();
  }
  function micHasStop(root) {
    return !!(root && root.querySelector("button.stop-button, .stop-button"));
  }
  function gradioMicToggleButton() {
    var root = document.getElementById("mic-audio");
    if (!root) return null;
    return root.querySelector("button.stop-button")
      || root.querySelector("button.record-button")
      || root.querySelector("button");
  }
  function updateVoiceState() {
    // 图标只跟本地 __lingxiVoiceOn：开着一直绿，再按空格/再点才灰。
    // 绝不根据 .stop-button 自动回灰（流式重绘会短暂弄丢 stop，跟了就闪）。
    ensureMicFace();
    applyVoiceClass(!!window.__lingxiVoiceOn);
  }
  function isTypingTarget(el) {
    if (!el || el === document.body) return false;
    var tag = (el.tagName || "").toLowerCase();
    if (tag === "textarea" || tag === "select") return true;
    if (tag === "input") {
      var type = (el.type || "text").toLowerCase();
      return !type || type === "text" || type === "search" || type === "email"
        || type === "password" || type === "url" || type === "tel"
        || type === "number";
    }
    if (el.isContentEditable) return true;
    return false;
  }
  function clickVoiceCommit() {
    // 保底：stop_recording 事件偶发丢失时，仍提交服务端缓冲
    var host = document.getElementById("btn-voice-commit");
    if (!host) return;
    var b = host.querySelector("button") || host;
    try { b.click(); } catch (e) {}
  }
  function setComponentText(rootOrEl, text) {
    var box = rootOrEl;
    if (box && box.querySelector) {
      box = box.querySelector("textarea") || box.querySelector("input") || box;
    }
    if (!box) return false;
    try {
      var proto = (box.tagName || "").toUpperCase() === "TEXTAREA"
        ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      var desc = Object.getOwnPropertyDescriptor(proto, "value");
      if (desc && desc.set) desc.set.call(box, text);
      else box.value = text;
      box.dispatchEvent(new Event("input", {bubbles: true}));
      box.dispatchEvent(new Event("change", {bubbles: true}));
      return true;
    } catch (e) {
      return false;
    }
  }
  function submitTypedText(text) {
    // 纯文本通道（无 TTS）；browser_asr 请用 submitSpokenText
    text = (text || "").trim();
    if (!text) return false;
    var root = document.getElementById("compose-box");
    if (!setComponentText(root, text)) return false;
    try {
      var box = root.querySelector("textarea") || root.querySelector("input") || root;
      var enter = new KeyboardEvent("keydown", {
        key: "Enter", code: "Enter", keyCode: 13, which: 13, bubbles: true
      });
      box.dispatchEvent(enter);
      var form = box.closest("form");
      if (form && form.requestSubmit) form.requestSubmit();
      return true;
    } catch (e) {
      return false;
    }
  }
  function submitSpokenText(text) {
    // 浏览器 ASR → 填主输入框 → 点隐藏按钮走 spoken_text_message（对话 + TTS）
    // 注意：勿用 visible=False 的独立 Textbox（Gradio 不渲染，设值无效）。
    text = (text || "").trim();
    if (!text) return false;
    var compose = document.getElementById("compose-box");
    if (!setComponentText(compose, text)) return false;
    setTimeout(function () {
      var host = document.getElementById("btn-browser-asr");
      var b = host && (host.querySelector("button") || host);
      if (!b) {
        console.warn("[lingxi] btn-browser-asr missing; fallback typed submit");
        submitTypedText(text);
        return;
      }
      try { b.click(); } catch (e) { submitTypedText(text); }
    }, 120);
    return true;
  }
  function browserSpeechRecognition() {
    return window.SpeechRecognition || window.webkitSpeechRecognition || null;
  }
  // 浏览器/Mac 识别：说完停顿约 1.1s 自动断句提交（仍可再按空格手动结束）
  var BROWSER_ASR_SILENCE_MS = 1100;
  function clearBrowserAsrSilenceTimer() {
    if (window.__lingxiBrowserSilenceTimer) {
      clearTimeout(window.__lingxiBrowserSilenceTimer);
      window.__lingxiBrowserSilenceTimer = null;
    }
  }
  function finishBrowserAsrUtterance() {
    if (!window.__lingxiVoiceOn || !browserAsrEnabled()) return;
    var text = (window.__lingxiBrowserText || "").trim();
    if (!text) return;
    applyVoiceClass(false);
    stopBrowserAsr(true);
  }
  function armBrowserAsrSilenceCommit() {
    clearBrowserAsrSilenceTimer();
    window.__lingxiBrowserSilenceTimer = setTimeout(function () {
      window.__lingxiBrowserSilenceTimer = null;
      finishBrowserAsrUtterance();
    }, BROWSER_ASR_SILENCE_MS);
  }
  function stopBrowserAsr(submit) {
    clearBrowserAsrSilenceTimer();
    var rec = window.__lingxiBrowserRec;
    var text = (window.__lingxiBrowserText || "").trim();
    window.__lingxiBrowserText = "";
    window.__lingxiBrowserHeard = false;
    if (rec) {
      try { rec.onresult = null; rec.onerror = null; rec.onend = null; } catch (e) {}
      try { rec.stop(); } catch (e) {}
      window.__lingxiBrowserRec = null;
    }
    if (submit && text) {
      setTimeout(function () { submitSpokenText(text); }, 40);
    }
    return text;
  }
  function startBrowserAsr() {
    var Ctor = browserSpeechRecognition();
    if (!Ctor) {
      window.__lingxiBrowserText = "";
      return false;
    }
    stopBrowserAsr(false);
    var rec = new Ctor();
    rec.lang = "zh-CN";
    rec.continuous = true;
    rec.interimResults = true;
    window.__lingxiBrowserText = "";
    window.__lingxiBrowserHeard = false;
    rec.onresult = function (ev) {
      var out = "";
      for (var i = 0; i < ev.results.length; i++) {
        out += ev.results[i][0].transcript || "";
      }
      window.__lingxiBrowserText = out;
      if (out.trim()) {
        window.__lingxiBrowserHeard = true;
        // 每次有新字都重置静音计时：停顿 BROWSER_ASR_SILENCE_MS 即断句
        armBrowserAsrSilenceCommit();
      }
    };
    rec.onerror = function () {};
    rec.onend = function () {
      // Chrome/Mac 常在一句话说完后自行 end；有字则直接提交
      if (!window.__lingxiVoiceOn || !browserAsrEnabled()) return;
      if ((window.__lingxiBrowserText || "").trim()) {
        finishBrowserAsrUtterance();
      }
    };
    try {
      rec.start();
      window.__lingxiBrowserRec = rec;
      // 单独拉一条麦流给声波（不点 Gradio 录制，避免与系统识别抢设备）
      if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        navigator.mediaDevices.getUserMedia({audio: true}).then(attachMicAnalyser)
          .catch(function () {});
      }
      return true;
    } catch (e) {
      return false;
    }
  }
  function tryClickStop(root) {
    var stop = root && root.querySelector("button.stop-button, .stop-button");
    if (!stop) return false;
    try { stop.click(); } catch (e) { return false; }
    return true;
  }
  function tryClickRecord(root) {
    if (micHasStop(root)) return false; // 已在录，勿再点 record
    var rec = root && (root.querySelector("button.record-button, .record-button")
      || root.querySelector("button"));
    if (!rec) return false;
    try { rec.click(); } catch (e) { return false; }
    return true;
  }
  function toggleMicFromUser() {
    var root = document.getElementById("mic-audio");
    if (!root) return;
    // 以本地态为准，不跟 DOM stop（流式重绘会短暂弄丢，导致「再按空格变开录」）
    var ending = !!window.__lingxiVoiceOn;
    if (browserAsrEnabled()) {
      if (ending) {
        applyVoiceClass(false);
        stopBrowserAsr(true);
      } else {
        applyVoiceClass(true);
        if (!startBrowserAsr()) {
          applyVoiceClass(false);
          alert("当前浏览器不支持语音识别。请用 Chrome/Edge，或改回服务器 Whisper（去掉 ?browser_asr=1）。");
        }
      }
      return;
    }
    if (ending) {
      applyVoiceClass(false);
      if (!tryClickStop(root)) {
        // stop 按钮尚未挂上：多拍重试 + 保底 commit
        [60, 160, 320, 600, 1000].forEach(function (ms) {
          setTimeout(function () {
            if (!tryClickStop(root)) clickVoiceCommit();
          }, ms);
        });
      } else {
        setTimeout(clickVoiceCommit, 150);
      }
      return;
    }
    applyVoiceClass(true);
    if (!tryClickRecord(root)) {
      [80, 200, 450].forEach(function (ms) {
        setTimeout(function () { tryClickRecord(root); }, ms);
      });
    }
  }
  function bindMicClickSync() {
    var root = document.getElementById("mic-audio");
    if (!root || root.__lingxiMicClickBound) return;
    root.__lingxiMicClickBound = true;
    root.addEventListener("click", function (ev) {
      if (browserAsrEnabled()) {
        // 浏览器 ASR 模式：完全接管，阻止 Gradio 原生麦
        ev.preventDefault();
        ev.stopPropagation();
        toggleMicFromUser();
        return;
      }
      // 与空格同一套本地态切换（点击穿透到原生按钮前先更新 UI）
      var ending = !!window.__lingxiVoiceOn;
      applyVoiceClass(!ending);
      if (ending) setTimeout(clickVoiceCommit, 150);
    }, true);
  }
  function bindSpaceToggle() {
    if (window.__lingxiSpaceBound) return;
    window.__lingxiSpaceBound = true;
    document.addEventListener("keydown", function (e) {
      if (e.code !== "Space" && e.key !== " ") return;
      if (e.repeat || e.altKey || e.ctrlKey || e.metaKey) return;
      // 录音中：空格一律结束（即使焦点在输入框，否则第二次空格会「没反应」）
      // 未录音：输入框内空格仍用于打字/输入法选词
      if (!window.__lingxiVoiceOn && isTypingTarget(e.target)) return;
      e.preventDefault();
      toggleMicFromUser();
    }, true);
  }
  // lingxi-capturing 由后端 learning_timer 写 elem_classes，勿再猜取消按钮可见性
  // （Gradio 重绘瞬间会误判，导致点云视图与列表训练来回闪）。
  function chatScrollNode(root) {
    return root.querySelector('[role="log"]')
      || root.querySelector('.bubble-wrap')
      || root;
  }
  function scrollChatTop(root) {
    var el = chatScrollNode(root);
    if (el) el.scrollTop = 0;
  }
  function ensureChatObserver() {
    // 最新消息置顶：仅在对话正文变化时滚回顶部。
    // 勿对任意 DOM 抖动强制 scrollTop，否则与 Gradio 重绘互抢导致滚动条狂跳。
    var root = document.getElementById("chat-log");
    if (!root) return;
    if (window.__lingxiChatRoot === root && window.__lingxiChatObs) return;
    if (window.__lingxiChatObs) {
      try { window.__lingxiChatObs.disconnect(); } catch (e) {}
    }
    window.__lingxiChatRoot = root;
    window.__lingxiChatSig = "";
    var pending = false;
    var observer = new MutationObserver(function () {
      if (pending) return;
      pending = true;
      requestAnimationFrame(function () {
        pending = false;
        var sig = root.innerText || "";
        if (sig === window.__lingxiChatSig) return;
        window.__lingxiChatSig = sig;
        scrollChatTop(root);
      });
    });
    window.__lingxiChatObs = observer;
    observer.observe(root, {childList: true, subtree: true});
    window.__lingxiChatSig = root.innerText || "";
    scrollChatTop(root);
  }
  function bindMicFaceObserver() {
    var root = document.getElementById("mic-audio");
    if (!root || window.__lingxiMicFaceObs) return;
    ensureMicFace();
    bindMicClickSync();
    window.__lingxiMicFaceObs = new MutationObserver(function () {
      ensureMicFace();
      updateVoiceState();
    });
    window.__lingxiMicFaceObs.observe(root, {childList: true, subtree: true});
  }
  function bind() {
    ensureMicFace();
    bindMicClickSync();
    bindSpaceToggle();
    updateVoiceState();
    ensureChatObserver();
    watchTtsStop();
    bindMicFaceObserver();
  }
  if (document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", bind);
  else bind();
  // 仅同步语音态 class，不轮询强制 unlock 输入框。
  setInterval(function () {
    ensureMicFace();
    bindMicClickSync();
    bindSpaceToggle();
    updateVoiceState();
    ensureChatObserver();
    watchTtsStop();
    bindMicFaceObserver();
  }, 500);
  // 声波跟浏览器 Analyser（优先）/ 服务端 RMS；比 500ms 态同步更密
  setInterval(syncVoiceBarsFromRms, 50);
})();
</script>
"""


def build_app(seed: int = 42) -> gr.Blocks:
    # Blocks 创建前显式安装；import 本模块不会改 gradio.route_utils
    install_gradio_delete_cache_patch()
    app = LingxiApp(seed=seed)

    def _panel_visibility() -> tuple[bool, bool | str]:
        fn = getattr(app, "_status_panel_visibility", None)
        if callable(fn):
            try:
                value = fn()
            except Exception:  # noqa: BLE001 - UI 构建与定时器刷新都需要稳健兜底
                value = None
            if isinstance(value, (tuple, list)) and len(value) == 2:
                title_vis = bool(value[0])
                learning_vis = value[1]
                if learning_vis == "hidden":
                    return title_vis, "hidden"
                return title_vis, bool(learning_vis)
        return True, True

    with gr.Blocks(
        title=APP_TITLE,
        delete_cache=DELETE_CACHE,
    ) as demo:
        with gr.Row(elem_classes=["title-row"], equal_height=True):
            gr.Markdown(f"# {APP_TITLE}", elem_id="app-title", scale=1)
            with gr.Row(elem_classes=["scene-switch"], equal_height=True):
                scene_dd = gr.Dropdown(
                    choices=[sp.cn_name for sp in SCENES.values()],
                    value=app.spec.cn_name,
                    label="场景",
                    show_label=False,
                    elem_id="scene-dropdown",
                    container=False,
                    scale=0,
                    min_width=160,
                )
                b_reset = gr.Button(
                    "重置场景", scale=0, min_width=84, elem_id="btn-reset")
        # 主预览 Grid：全局 | 单辅助预览（等高+2/3 定宽） | 状态卡
        with gr.Row(equal_height=True, elem_classes=["lingxi-main-row"],
                    elem_id="main-preview"):
            camera = gr.Image(
                value=app.camera_frame(), label="全局视角",
                format=UI_IMAGE_FORMAT, interactive=False, scale=6,
                elem_id="global-view",
            )
            with gr.Column(scale=0, elem_id="aux-preview-col",
                           elem_classes=["lingxi-aux-col"]):
                aux_mode = gr.Radio(
                    choices=list(AUX_MODE_CHOICES),
                    value=app.aux_choice(),
                    label="辅助预览",
                    show_label=False,
                    elem_id="aux-mode-switch",
                    container=False,
                    scale=0,
                )
                aux_img = gr.Image(
                    value=app.aux_frame(), format=UI_IMAGE_FORMAT,
                    interactive=False, scale=1, min_width=0,
                    label=app.aux_label(),
                    elem_id="aux-preview",
                    buttons=[],
                )
            show_status_title, show_learning_panel = _panel_visibility()
            _status_classes = ["lingxi-info-card"]
            if show_learning_panel == "hidden" or show_learning_panel is False:
                _status_classes.append("status-full")
            with gr.Column(scale=2, elem_id="status-panel",
                           elem_classes=_status_classes) as status_panel:
                status_title = gr.Markdown(
                    app._status_panel_title(),
                    elem_id="status-card-title",
                    visible=show_status_title,
                )
                status = gr.Markdown(app.status_text(), elem_id="status-md")
                initial_learning = app.learning_panel_ui()
                _learning_classes = (
                    ["lingxi-capturing"]
                    if initial_learning.get("phase") == "capturing" else []
                )
                with gr.Column(elem_id="learning-panel",
                               visible=show_learning_panel,
                               elem_classes=_learning_classes) as learning_panel:
                    with gr.Row(elem_id="learning-head", elem_classes=["learning-head"]):
                        gr.Markdown("### 在线学习", elem_id="learning-title")
                    with gr.Row(elem_id="learning-object-row"):
                        learning_targets = gr.Radio(
                            choices=[(item["label"], item["slug"])
                                     for item in initial_learning["objects"]],
                            value=initial_learning["selected"],
                            label="待学习对象（请先单选）",
                            show_label=False,
                            elem_id="learning-targets",
                            container=False,
                            visible=bool(initial_learning["objects"]),
                        )
                        with gr.Row(elem_id="learning-actions"):
                            b_enroll = gr.Button(
                                "采集数据", scale=0, elem_id="btn-enroll",
                                min_width=76, visible=initial_learning["collect"])
                            b_enroll_cancel = gr.Button(
                                "取消采集", scale=0, elem_id="btn-enroll-cancel",
                                min_width=76, visible=initial_learning["cancel"])
                            b_train = gr.Button(
                                "开始训练", scale=0, elem_id="btn-train",
                                min_width=76, visible=initial_learning["train"])
                            b_recollect = gr.Button(
                                "↻", scale=0, elem_id="btn-recollect",
                                min_width=32, visible=initial_learning["recollect"])
                    learning_md = gr.Markdown(
                        initial_learning["message"], elem_id="learning-status")
                    learning_cloud = gr.Image(
                        value=(initial_learning["cloud"]
                               if initial_learning["cloud"] is not None
                               else aux_empty_frame()),
                        label="采集点云（随有效视点更新）", format=UI_IMAGE_FORMAT,
                        interactive=False, buttons=[], elem_id="learning-cloud",
                        visible=initial_learning["phase"] == "capturing")
                    coverage_html = gr.HTML(
                        initial_learning["coverage"], elem_id="learning-coverage")
                    train_progress = gr.HTML(
                        training_progress_html(initial_learning["train_percent"]),
                        elem_id="training-progress",
                        visible=initial_learning["phase"] in (
                            "training", "passed", "failed"),
                    )

        # 通讯行：输入与播报各占一半；语音模式下文本框原位切换为声波。
        with gr.Row(elem_classes=["lingxi-compose"], elem_id="compose-row"):
            with gr.Row(elem_id="compose-input-half"):
                mic = gr.Audio(
                    sources=["microphone"], type="numpy", streaming=True,
                    label="语音输入", show_label=False, container=False,
                    elem_id="mic-audio", scale=0, min_width=40,
                )
                box = gr.Textbox(
                    placeholder="发消息…", show_label=False,
                    elem_id="compose-box", container=False, scale=4,
                    lines=1, max_lines=1, interactive=True,
                )
                gr.HTML(
                    '<canvas id="voice-wave-canvas" width="320" height="32" '
                    'aria-label="正在听"></canvas>',
                    elem_id="voice-waveform",
                )
            with gr.Column(elem_id="reply-audio-half", scale=1):
                reply_audio = gr.Audio(
                    label="机器人播报", autoplay=True, interactive=False,
                    elem_id="reply-audio", show_label=False,
                )
                # 对用户视觉隐藏（CSS），但 visible=True 以便 Gradio 可靠推送 stop token
                tts_stop_sig = gr.HTML(
                    "", elem_id="tts-stop-sig", visible=True)

        # 流式 RMS 通道（隐藏）；声波条 JS 读 data-rms
        voice_rms = gr.HTML(
            '<span id="lingxi-voice-rms" data-rms="0"></span>',
            elem_id="voice-rms",
        )
        gr.HTML(
            '<div id="ptt-hint" data-ptt-mode="space_toggle"></div>',
            elem_id="ptt-hint-wrap",
        )
        with gr.Accordion("对话记录", open=False, elem_id="chat-accordion"):
            # autoscroll=False：最新消息置顶；默认滚到底会与顶部定位互抢导致跳动
            chat = gr.Chatbot(
                label="对话", elem_id="chat-log",
                height=320, autoscroll=False,
            )

        # 隐藏保底：空格停录时若 stop_recording 丢事件，JS 点此提交缓冲
        voice_commit_btn = gr.Button(
            "voice-commit", elem_id="btn-voice-commit", visible="hidden")
        # 浏览器 ASR：读主输入框（常在 DOM）→ spoken 通道（对话 + TTS）
        # 必须用 visible="hidden"：False 时 Gradio 不渲染，JS 无法 .click()
        browser_asr_btn = gr.Button(
            "browser-asr", elem_id="btn-browser-asr", visible="hidden")

        box.submit(
            app.user_message, box, [box, chat, reply_audio, tts_stop_sig])
        browser_asr_btn.click(
            app.spoken_text_message, box,
            [box, chat, reply_audio, tts_stop_sig],
            show_progress="hidden",
        )
        # 流式累积 + 推 RMS；停麦走 stop_recording → voice_commit 整段识别发送。
        mic.stream(
            app.voice_stream, mic, voice_rms,
            stream_every=0.3, queue=False, show_progress="hidden",
        )
        mic.stop_recording(
            app.voice_commit, None, None,
            show_progress="hidden",
        )
        voice_commit_btn.click(
            app.voice_commit, None, None,
            show_progress="hidden",
        )
        b_reset.click(app.btn_reset, None, chat)
        b_enroll.click(app.btn_enroll_start, None, chat)
        b_enroll_cancel.click(app.btn_enroll_cancel, None, chat)
        b_train.click(app.btn_train_start, None, chat)
        b_recollect.click(app.btn_enroll_recollect, None, chat)
        learning_targets.input(
            app.select_learning_target, learning_targets, None, queue=False)

        def _status_panel_classes(learning_visible) -> list[str]:
            classes = ["lingxi-info-card"]
            if learning_visible == "hidden" or learning_visible is False:
                classes.append("status-full")
            return classes

        def _learning_panel_classes(
            learning_visible, *, phase: str | None = None,
        ) -> list[str]:
            if learning_visible == "hidden" or learning_visible is False:
                return []
            if phase is None:
                phase = str(app.learning_panel_ui().get("phase") or "")
            return ["lingxi-capturing"] if phase == "capturing" else []

        # 面板/学习区：仅在签名变化时 gr.update，避免 25fps/0.25s 无差异刷新闪烁
        _panel_tick_sig: dict[str, object] = {
            "title_vis": object(),
            "learning_vis": object(),
            "status_classes": object(),
        }
        _learn_tick_sig: dict[str, object] = {
            "scene": object(),
            "layout": object(),
            "cloud_id": object(),
        }
        _learn_skip = tuple(gr.skip() for _ in range(10))

        def _on_scene_switch(scene_cn: str):
            hist, frame, status_txt = app.switch_scene(scene_cn)
            title_visible, learning_visible = _panel_visibility()
            _panel_tick_sig["title_vis"] = title_visible
            _panel_tick_sig["learning_vis"] = learning_visible
            _panel_tick_sig["status_classes"] = tuple(
                _status_panel_classes(learning_visible))
            _learn_tick_sig["scene"] = object()
            _learn_tick_sig["layout"] = object()
            _learn_tick_sig["cloud_id"] = object()
            # 切到无学习区场景立刻清掉学习区文案，避免切换瞬间闪一下。
            if learning_visible == "hidden":
                learning_md_upd = gr.update(value="", visible=False)
            else:
                learning_md_upd = gr.skip()
            return (
                hist,
                frame,
                status_txt,
                gr.update(
                    value=app._status_panel_title(), visible=title_visible),
                gr.update(
                    visible=learning_visible,
                    elem_classes=_learning_panel_classes(learning_visible),
                ),
                learning_md_upd,
                gr.update(elem_classes=_status_panel_classes(learning_visible)),
            )

        scene_dd.change(
            _on_scene_switch,
            scene_dd,
            [chat, camera, status, status_title, learning_panel, learning_md,
             status_panel],
        )

        def _on_aux_mode(choice: str):
            img, label, choice_out = app.set_aux_mode(choice)
            return gr.update(value=img, label=label), choice_out

        aux_mode.change(_on_aux_mode, aux_mode, [aux_img, aux_mode])

        def _tick_ui():
            hist, frame, status_txt, aux, tts, label, choice, stop_sig = app.tick()
            title_visible, learning_visible = _panel_visibility()
            status_classes = tuple(_status_panel_classes(learning_visible))
            # 学习区布局 class 只由 learning_timer 写；这里只在显隐变化时碰面板，
            # 禁止 25fps 反复 elem_classes/visible 把列表训练视图刷闪。
            if title_visible == _panel_tick_sig["title_vis"]:
                title_upd = gr.skip()
            else:
                _panel_tick_sig["title_vis"] = title_visible
                title_upd = gr.update(
                    value=app._status_panel_title(), visible=title_visible)
            if learning_visible == _panel_tick_sig["learning_vis"]:
                learning_upd = gr.skip()
            else:
                _panel_tick_sig["learning_vis"] = learning_visible
                learning_upd = gr.update(visible=learning_visible)
            if status_classes == _panel_tick_sig["status_classes"]:
                status_upd = gr.skip()
            else:
                _panel_tick_sig["status_classes"] = status_classes
                status_upd = gr.update(elem_classes=list(status_classes))
            return (
                hist, frame, status_txt,
                gr.update(value=aux, label=label),
                tts, choice, stop_sig,
                title_upd,
                learning_upd,
                status_upd,
            )

        timer = gr.Timer(TIMER_INTERVAL_S)  # 只读 latest-frame，不排队补旧帧
        timer.tick(
            _tick_ui, None,
            [chat, camera, status, aux_img, reply_audio, aux_mode, tts_stop_sig,
             status_title, learning_panel, status_panel],
            queue=False)

        def _tick_learning():
            scene_key = getattr(getattr(app, "spec", None), "key", None)
            # conveyor/package：主动清空/隐藏学习区子控件，避免父列 hidden 不稳时闪现。
            if scene_key in ("package", "conveyor"):
                if _learn_tick_sig["scene"] == scene_key:
                    return _learn_skip
                _learn_tick_sig["scene"] = scene_key
                _learn_tick_sig["layout"] = object()
                _learn_tick_sig["cloud_id"] = object()
                hide = gr.update(visible=False)
                return (
                    gr.update(value="", visible=False),
                    hide,
                    hide,
                    gr.update(value="", visible=False),
                    hide,
                    hide,
                    hide,
                    hide,
                    gr.update(value="", visible=False),
                    gr.update(elem_classes=[]),
                )
            if _learn_tick_sig["scene"] != scene_key:
                _learn_tick_sig["scene"] = scene_key
                _learn_tick_sig["layout"] = object()
                _learn_tick_sig["cloud_id"] = object()

            state = app.learning_panel_ui()
            capturing = state["phase"] == "capturing"
            show_training = state["phase"] in ("training", "passed", "failed")
            targets_visible = bool(state["objects"]) and not capturing
            layout_sig = (
                state["phase"],
                state["message"],
                state["selected"],
                tuple((item["slug"], item["label"]) for item in state["objects"]),
                state["collect"],
                state["cancel"],
                state["train"],
                state["recollect"],
                show_training,
                targets_visible,
                round(float(state["train_percent"] or 0.0), 2),
            )
            cloud = state["cloud"]
            cloud_id = id(cloud) if capturing and cloud is not None else None
            layout_changed = layout_sig != _learn_tick_sig["layout"]
            cloud_changed = capturing and cloud_id != _learn_tick_sig["cloud_id"]
            if not layout_changed and not cloud_changed:
                return _learn_skip

            if layout_changed:
                _learn_tick_sig["layout"] = layout_sig
                md_upd = gr.update(
                    value=state["message"], visible=not capturing)
                targets_upd = gr.update(
                    choices=[(item["label"], item["slug"])
                             for item in state["objects"]],
                    value=state["selected"],
                    visible=targets_visible,
                )
                coverage_upd = gr.update(
                    value=state["coverage"], visible=False)
                collect_upd = gr.update(visible=state["collect"])
                cancel_upd = gr.update(visible=state["cancel"])
                train_upd = gr.update(visible=state["train"])
                recollect_upd = gr.update(visible=state["recollect"])
                progress_upd = gr.update(
                    value=training_progress_html(state["train_percent"]),
                    visible=show_training,
                )
                panel_upd = gr.update(
                    elem_classes=(
                        ["lingxi-capturing"] if capturing else []
                    ),
                )
            else:
                md_upd = targets_upd = coverage_upd = gr.skip()
                collect_upd = cancel_upd = train_upd = recollect_upd = gr.skip()
                progress_upd = panel_upd = gr.skip()

            if capturing and cloud_changed:
                _learn_tick_sig["cloud_id"] = cloud_id
                cloud_upd = gr.update(
                    value=(cloud if cloud is not None else aux_empty_frame()),
                    visible=True,
                )
            elif layout_changed and not capturing:
                _learn_tick_sig["cloud_id"] = None
                cloud_upd = gr.update(visible=False)
            elif layout_changed and capturing:
                # 进入采集但本帧尚无新点云：只保证显隐，避免用空帧刷掉旧图
                _learn_tick_sig["cloud_id"] = cloud_id
                cloud_upd = gr.update(
                    value=(cloud if cloud is not None else aux_empty_frame()),
                    visible=True,
                )
            else:
                cloud_upd = gr.skip()

            return (
                md_upd, targets_upd, cloud_upd, coverage_upd,
                collect_upd, cancel_upd, train_upd, recollect_upd,
                progress_upd, panel_upd,
            )

        learning_timer = gr.Timer(0.25)
        learning_timer.tick(
            _tick_learning, None,
            [learning_md, learning_targets, learning_cloud, coverage_html,
             b_enroll, b_enroll_cancel, b_train, b_recollect, train_progress,
             learning_panel],
            queue=False)
    return demo


def launch_kwargs() -> dict:
    """供 run_ui / __main__ 显式传入 Gradio 6 launch 的 css/head（优先于 Blocks 弃用参数）。"""
    return {
        "css": UI_CSS,
        "head": UI_HEAD,
        # 仅放行质检图片目录，支持 /gradio_api/file=... 读取腕拍图，不放大到仓库根。
        "allowed_paths": [str(PACKAGE_IMAGE_DIR)],
    }


if __name__ == "__main__":
    build_app().launch(
        server_name="0.0.0.0", server_port=7861, **launch_kwargs())
