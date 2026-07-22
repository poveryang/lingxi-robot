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
from lingxi.dialogue.manager import DialogueManager
from lingxi.execution.orchestrator import Orchestrator, RobotState
from lingxi.scene.registry import SCENES, build_scene
from lingxi.obs import new_session_logger
from lingxi.video import UI_IMAGE_FORMAT, UI_TIMER_INTERVAL_S

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent

STATE_CN = {"idle": "空闲", "executing": "执行中", "monitoring": "监控中",
            "paused": "已暂停", "cancelling": "取消中"}

# Gradio 临时媒体缓存：(frequency, age) 秒；只清本 Blocks 登记文件，不动 artifacts/videos
DELETE_CACHE = (60, 120)
TIMER_INTERVAL_S = UI_TIMER_INTERVAL_S

# UI-01-R4：单辅助预览（紧凑模式选择 + 单 Image；只读缓存；学习默认点云）
AUX_MODE_RGBD = "rgbd"
AUX_MODE_WRIST = "wrist"
AUX_MODE_CLOUD = "cloud"
AUX_MODE_KEYS = (AUX_MODE_RGBD, AUX_MODE_WRIST, AUX_MODE_CLOUD)
AUX_MODE_CHOICES = ("RGBD 检测", "腕部相机", "点云")
AUX_MODE_TO_CHOICE = {
    AUX_MODE_RGBD: "RGBD 检测",
    AUX_MODE_WRIST: "腕部相机",
    AUX_MODE_CLOUD: "点云",
}
AUX_CHOICE_TO_MODE = {v: k for k, v in AUX_MODE_TO_CHOICE.items()}
AUX_LABELS = {
    AUX_MODE_RGBD: "RGBD 检测相机（上：检测｜下：深度）",
    AUX_MODE_WRIST: "腕部相机（只读缓存）",
    AUX_MODE_CLOUD: "融合点云快照（视点后更新，非每帧实时）",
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
        from lingxi.voice.tts import EdgeTTS
        self.asr = WhisperASR(logger=self.logger)   # 模型懒加载，启动不阻塞
        self.tts = EdgeTTS(logger=self.logger)
        # 流式麦克风 VAD 状态（点一次开启，停顿自动截句发送）
        self._vad_lock = threading.Lock()
        self._vad_reset()
        # 听/说解耦：截句音频入队，独立线程做 ASR→对话→TTS——麦克风永不中断，
        # 播报中也能继续说话（语音打断"暂停/取消"因此可用；回声靠浏览器 AEC 消除）
        import queue
        self._utt_queue: queue.Queue = queue.Queue()
        self._tts_out: deque = deque()   # 待送往前端的播报音频（tick 取走）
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
        self._dm_lock = threading.Lock()
        self._events: deque = deque()
        self._scene_gen = 0
        self._scene_failed = False  # teardown 后直至重建成功：只读返回失败占位
        # UI-01-R4：单辅助预览模式（只读缓存切换；学习/采集默认点云）
        self._aux_mode = AUX_MODE_RGBD
        self._aux_manual = False
        self._enroll_was_active = False
        self._run_on_owner(self._build_owner, scene_key, name=f"lingxi-boot-{scene_key}")

    def _vad_reset(self):
        self._vbuf: list = []          # 累积的 int16 音频块
        self._v_sr: int = 16000
        self._v_speech_sec = 0.0       # 已累计的有效语音时长
        self._v_silence_sec = 0.0      # 语音之后的连续静音时长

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
                parser=IntentParser(LLMClient(logger=self.logger)), logger=self.logger,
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
                        "**机器人状态**：场景不可用，请重新切换")
            finally:
                self._switching = False
        self._append("assistant", f"已切换到{self.spec.cn_name}场景。{self.spec.ui_hint}")
        frame, status, _percep = self._read_view_bundle()
        return self.history(), frame, status

    # ---------------- 对话记录（唯一权威） ----------------
    def _append(self, role: str, content: str):
        with self._chat_lock:
            self.chat_log = self.chat_log + [{"role": role, "content": content}]
        if role == "assistant":
            self._last_reply = content

    def history(self) -> list[dict]:
        with self._chat_lock:
            return self.chat_log

    # ---------------- 画面与状态（纯只读，同代原子） ----------------
    def _status_from_orch(self, orch) -> str:
        state = STATE_CN.get(orch.state.value, orch.state.value)
        queued = len(orch._queue)
        blocks = [f"**机器人状态**：{state}" + (f"（队列 {queued} 个任务）" if queued else "")]
        rules = orch.standing_rules
        if rules:
            blocks.append("**持续任务**：" + "；".join(r.description for r in rules))
        from lingxi.scene.catalog import (
            UI_STATUS_HIDDEN_IDS,
            display_names_for_ids,
            object_display_tags,
        )
        snap = orch.snapshot()
        # 编号仅按面板可见对象；料盒不进列表；不展示位置/inside/grasped
        visible = [e for e in snap if e["id"] not in UI_STATUS_HIDDEN_IDS]
        name_by_oid = display_names_for_ids([e["id"] for e in visible])
        obj_lines = ["**场景对象**："]
        for e in visible:
            tags = object_display_tags(e["id"], e.get("attributes") or {})
            name = name_by_oid.get(e["id"], e["id"])
            if tags:
                obj_lines.append(f"- {name}：{'｜'.join(tags)}")
            else:
                obj_lines.append(f"- {name}")
        blocks.append("\n".join(obj_lines))
        # OVD UI 只读条（确认后相对位置 / 待采集；不触发推理）
        dm = getattr(self, "dm", None)
        status_fn = getattr(dm, "ovd_ui_status", None) if dm is not None else None
        if callable(status_fn):
            st = status_fn() or {}
            if st.get("label"):
                bits = [f"**开放词汇**：{st['label']}"]
                if st.get("relative"):
                    bits.append(f"位置：{st['relative']}")
                if st.get("conflict"):
                    bits.append(st["conflict"])
                if st.get("learning"):
                    bits.append(st["learning"])
                if st.get("bind_note"):
                    bits.append(st["bind_note"])
                if st.get("enroll_ready"):
                    bits.append("可点「开始采集」")
                blocks.append("；".join(bits))
        # ENROLL 进度（只读带锁快照）
        ep_fn = getattr(orch, "enrollment_progress", None)
        if callable(ep_fn):
            ep = ep_fn() or {}
            if ep.get("state") and ep.get("state") != "idle":
                faces = ep.get("n_faces", 0)
                blocks.append(
                    f"**在线采集**：{ep.get('state')}｜"
                    f"轮次 {ep.get('round_idx', 0)+1}/{ep.get('n_rounds', 0)}｜"
                    f"视点 {ep.get('view_idx', 0)+1}/{ep.get('n_views', 0)}｜"
                    f"有效 {ep.get('valid_frames', 0)} / 丢弃 {ep.get('discarded_frames', 0)}｜"
                    f"holdout {ep.get('holdout_frames', 0)}｜面 {faces}｜"
                    f"{ep.get('message', '')}"
                )
        return "\n\n".join(blocks)

    def _read_view_bundle(self) -> tuple[object, str, object]:
        """同代读取 (frame, status, percep)。混代或切换中返回占位。"""
        mode, gen, session, orch, _events = self._capture_read_refs()
        if mode == "switching":
            return None, "**机器人状态**：场景切换中……", None
        if mode != "ok":
            return None, "**机器人状态**：场景不可用，请重新切换", None
        frame, fgen = session.get_frame_view()
        if fgen != gen:
            return None, "**机器人状态**：场景切换中……", None
        status = self._status_from_orch(orch)
        viz = getattr(session.world, "viz_frame", None)
        # viz_frame 已在锁内 copy；此处仅做展示层横→纵重组，不触发感知/渲染
        percep = compose_rgbd_vertical(viz() if viz else None)
        if not self._read_still_current(gen, session, orch):
            return None, "**机器人状态**：场景切换中……", None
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
        """采集进行中（running/cancelling）——辅助预览默认切点云。"""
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

    def _sync_aux_mode_for_enrollment(self) -> None:
        """进入采集→默认点云；离开采集→回到 RGBD。用户手动切换期间尊重手动选择。"""
        active = self._enrollment_active()
        if active and not self._enroll_was_active:
            self._aux_manual = False
            self._aux_mode = AUX_MODE_CLOUD
        elif not active and self._enroll_was_active:
            self._aux_manual = False
            self._aux_mode = AUX_MODE_RGBD
        self._enroll_was_active = active

    def effective_aux_mode(self) -> str:
        self._sync_aux_mode_for_enrollment()
        if self._enrollment_active() and not self._aux_manual:
            return AUX_MODE_CLOUD
        return self._aux_mode if self._aux_mode in AUX_MODE_KEYS else AUX_MODE_RGBD

    def set_aux_mode(self, choice: str):
        """辅助列切换：只读已有缓存，不触发 render/RGBD/step。"""
        key = AUX_CHOICE_TO_MODE.get(choice or "", AUX_MODE_RGBD)
        self._aux_manual = True
        self._aux_mode = key
        return self.aux_frame(), aux_label_for(key), AUX_MODE_TO_CHOICE[key]

    def aux_frame(self):
        """单辅助预览：按模式读 viz / 腕相机 / 点云快照缓存；无图→最小空态。"""
        mode = self.effective_aux_mode()
        if mode == AUX_MODE_RGBD:
            frame = self.percep_frame()
        else:
            wrist, cloud = self.enroll_panels()
            frame = wrist if mode == AUX_MODE_WRIST else cloud
        return frame if frame is not None else aux_empty_frame()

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
            return "", self.history()

    def _user_message(self, text: str):
        text = (text or "").strip()
        if not text:
            return "", self.history()
        self._append("user", text)
        ok, gen, orch, dm, snap = self._try_begin_control()
        if not ok:
            self._append("assistant", "场景正在切换或不可用，请稍后再试。")
            return "", self.history()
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
                    if not cok and control in ("pause", "resume", "cancel"):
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
        final = "\n".join(r for r in replies if r)
        self._append("assistant", final)
        if committed and final != turn.reply:
            # 仅同代场景才改写对话历史
            if gen == self._scene_gen and self.dm is not None:
                self.dm.amend_last_reply(final)
        return "", self.history()

    # ---------------- 语音输入（流式麦克风 → VAD 截句 → ASR → 对话 → TTS） ----------------
    # 能量 VAD：说过话（≥MIN_SPEECH）后连续静音 ≥SILENCE 即截句发送——
    # 用户只需第一次点开麦克风，之后说完停顿即自动执行，无需任何按键
    VAD_RMS_THRESHOLD = int(__import__("os").environ.get("LINGXI_VAD_RMS", 450))
    # ↑ int16 均方根能量门限（用户实测 300 偏低：频繁截出空语音段）
    VAD_SILENCE_SEC = 1.2
    VAD_MIN_SPEECH_SEC = 0.35

    def voice_stream(self, chunk):
        """流式回调只做 VAD 截句入队（毫秒级返回）——绝不阻塞麦克风流。"""
        try:
            self._voice_stream(chunk)
        except Exception as e:  # noqa: BLE001 - UI 事件绝不裸抛
            import traceback
            self.logger.log("ui", "voice_crash", error=repr(e),
                            traceback=traceback.format_exc())

    def _voice_stream(self, chunk):
        import numpy as np
        if chunk is None or self._switching or self._scene_failed:
            return
        sr, data = chunk
        if data.ndim > 1:
            data = data.mean(axis=1)
        if np.issubdtype(data.dtype, np.floating):
            data = (np.clip(data, -1, 1) * 32767).astype(np.int16)
        else:
            data = data.astype(np.int16)
        dur = len(data) / sr
        rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2)))
        with self._vad_lock:
            self._v_sr = sr
            self._vbuf.append(data)
            if rms >= self.VAD_RMS_THRESHOLD:
                self._v_speech_sec += dur
                self._v_silence_sec = 0.0
            else:
                self._v_silence_sec += dur
                if self._v_speech_sec < self.VAD_MIN_SPEECH_SEC:
                    # 还没开口：只保留最近 1 秒的前导缓冲，防无限增长
                    while sum(len(b) for b in self._vbuf) > sr:
                        self._vbuf.pop(0)
                    return
            if not (self._v_speech_sec >= self.VAD_MIN_SPEECH_SEC
                    and self._v_silence_sec >= self.VAD_SILENCE_SEC):
                return
            audio = np.concatenate(self._vbuf)
            self._vad_reset()
        self._utt_queue.put((audio, sr))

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
                    continue
                # 回声防御：播报后短窗口内，识别结果若是最近播报的子串
                # （外放被麦克风收回，如"继续"⊂"收到，继续执行"）→ 丢弃。
                # 用户实测踩过：回声"继续"触发了多余的控制指令
                import re as _re
                import time as _t
                clean = lambda x: _re.sub(r"[^\w]", "", x or "")
                spoken = clean(self._last_reply) + clean(getattr(self, "_last_spoken", ""))
                if (_t.time() - getattr(self, "_last_tts_at", 0) < 12
                        and len(clean(text)) >= 2
                        and clean(text) in spoken):
                    self.logger.log("ui", "echo_dropped", text=text)
                    continue
                self._user_message(text)
                tts_path = self.tts.synthesize(self._last_reply)
                if tts_path:
                    self._last_spoken = self._last_reply
                    self._tts_out.append(tts_path)
                    self._last_tts_at = _t.time()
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
        dm = getattr(self, "dm", None)
        if dm is not None and hasattr(dm, "clear_ovd"):
            dm.clear_ovd()
        orch = getattr(self, "orch", None)
        if orch is not None:
            ep = getattr(orch, "enrollment_progress", lambda: {})()
            if ep.get("state") in ("running", "cancelling"):
                return self._ctl(lambda o: o.cancel_enrollment(), "取消采集")
            if hasattr(orch, "clear_ovd_runtime"):
                orch.clear_ovd_runtime()
        return self._ctl(lambda o: o.cancel(), "取消")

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
        self._append("assistant", "场景已重置。")
        return self.history()

    def _reset_owner(self):
        """仅所有者线程：reset + sync + 新编排器 start（首帧/快照发布）。"""
        if self.env is None or self.session is None:
            raise RuntimeError("reset 时场景引用已失效")
        self.env.reset(seed=self.seed)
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
    def _speak(self, text: str):
        """合成一段播报并送往前端（独立线程调用，不阻塞 tick）。"""
        path = self.tts.synthesize(text)
        if path:
            import time as _t
            self._last_spoken = text
            self._tts_out.append(path)
            self._last_tts_at = _t.time()

    def tick(self):
        mode, gen, session, orch, events = self._capture_read_refs()
        if mode == "switching":
            return (self.history(), None, "**机器人状态**：场景切换中……",
                    aux_empty_frame(),
                    gr.skip(), aux_label_for(AUX_MODE_RGBD), AUX_MODE_TO_CHOICE[AUX_MODE_RGBD])
        if mode != "ok":
            return (self.history(), None, "**机器人状态**：场景不可用，请重新切换",
                    aux_empty_frame(),
                    gr.skip(), aux_label_for(AUX_MODE_RGBD), AUX_MODE_TO_CHOICE[AUX_MODE_RGBD])
        # 事件搬运用捕获的 events 引用；若已换代则跳过
        if events is not None and self._read_still_current(gen, session, orch):
            while events:
                ev = events.popleft()
                if ev.message and ev.kind != "video_saved":
                    self._append("assistant", ev.message)
                    if ev.kind == "plan_failed" or "协助" in ev.message:
                        threading.Thread(target=self._speak, args=(ev.message,),
                                         daemon=True).start()
        self._maybe_ask_low_conf()
        frame, status, _percep = self._read_view_bundle()
        aux = self.aux_frame()
        aux_mode = self.effective_aux_mode()
        tts = self._tts_out.popleft() if self._tts_out else gr.skip()
        return (
            self.history(), frame, status, aux, tts,
            aux_label_for(aux_mode), AUX_MODE_TO_CHOICE[aux_mode],
        )

    def _maybe_ask_low_conf(self):
        """O1：空闲且感知有低置信检测时，用相对空间话术主动问询（每会话最多一次）。"""
        from lingxi.dialogue.manager import DialogueState
        from lingxi.execution.orchestrator import RobotState

        ok, gen, orch, dm, snap = self._try_begin_control()
        if not ok:
            return
        if getattr(self, "_low_conf_asked", False):
            return
        if orch.state != RobotState.IDLE:
            return
        if dm.state == DialogueState.WAITING_CLARIFICATION:
            return
        sess = orch.session
        lows = getattr(sess.world, "last_low_conf", None) or []
        if not lows:
            return
        det = lows[0]
        label = getattr(det, "shape", None)
        if label:
            from lingxi.scene.catalog import cn_name
            label = cn_name(label)
        with self._dm_lock:
            turn = dm.ask_low_conf(det.position, snap, guessed_label=label)

            def _mark(_o):
                return turn.reply

            committed, payload = self._try_commit_control(gen, _mark)
        if not committed:
            return
        self._low_conf_asked = True
        self._append("assistant", turn.reply)
        threading.Thread(target=self._speak, args=(turn.reply,), daemon=True).start()


# ---------------------------------------------------------------------------
# UI-01 布局 / 通讯入口（纯展示层；不改感知数据、线程归属、业务功能）
# ---------------------------------------------------------------------------
APP_TITLE = "灵犀万象"
# Gradio 6.20 流式 Audio 无可靠 Space-hold PTT API（DOM 点录/服务端 recording
# 往返均竞态）；显式降级：声波按钮切换语音模式并露出既有麦克风控件。
PTT_MODE = "degraded_mic_toggle"
PTT_CAPABLE = False

# 主预览宽视口三列；≤1280 断点后全局独占一行，辅助列+状态同组并排（状态不单独换行）
MAIN_GRID_BREAKPOINT_PX = 1280
GLOBAL_VIEW_MAX_W = 960  # 源图 960×720
GLOBAL_VIEW_ASPECT = "4 / 3"
GLOBAL_VIEW_MAX_H = 720  # 960×720 → 列内预览总高上限
# R4：竖向 RGBD（典型 640×960）宽高比驱动辅助列宽；禁止 400–520 硬带宽
AUX_PREVIEW_ASPECT = "2 / 3"  # width / height；compose_rgbd_vertical 输出
STATUS_COL_MAX_W = 280  # 紧凑右列
UI_CONTAINER_MAX_W = 1680  # 为宽预览列+全局余量留空间
COMPOSE_WRAP_BREAKPOINT_PX = 720  # 窄屏通讯行才整体换行
AUX_MODE_CTRL_H = "2.25rem"  # 模式选择固定小高度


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
  --lingxi-status-col-max: 280px;
  --lingxi-card-border: #d0d5dd;
  --lingxi-card-bg: #f7f8fa;
  --lingxi-compose-wrap-bp: 720px;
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
  max-width: 320px; margin: 0 !important; padding: 0 !important;
  min-height: 0 !important; flex: 0 0 auto !important;
}
.scene-switch .scene-label, #scene-label {
  font-size: 0.9rem !important; color: #344054; white-space: nowrap;
  margin: 0 !important; padding: 0 !important; line-height: 1.2 !important;
}
#scene-label { width: auto !important; flex: 0 0 auto !important; }
#scene-dropdown {
  margin: 0 !important; min-height: 0 !important; flex: 1 1 auto !important;
  min-width: 140px !important; max-width: 220px;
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
    minmax(220px, var(--lingxi-status-col-max));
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
  align-self: stretch;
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
}
#global-view img {
  width: 100% !important;
  height: 100% !important;
  max-width: var(--lingxi-global-max);
  max-height: var(--lingxi-global-max-h) !important;
  object-fit: contain !important;
  object-position: center;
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
}
#aux-preview img {
  width: 100% !important;
  height: 100% !important;
  max-height: none !important;
  object-fit: contain !important;
  object-position: center top;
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

/* C：状态卡边框/圆角/内边距；与主区等高可滚动 */
#status-panel.lingxi-info-card,
.lingxi-info-card {
  border: 1px solid var(--lingxi-card-border) !important;
  border-radius: 10px !important;
  background: var(--lingxi-card-bg) !important;
  padding: 10px 12px !important;
  box-sizing: border-box !important;
  overflow-y: auto !important;
  overflow-x: hidden !important;
  width: 100%;
  max-width: var(--lingxi-status-col-max);
  height: 100% !important;
  max-height: none;
  align-self: stretch !important;
  min-width: 0 !important;
  margin: 0 !important;
}
#status-card-title { margin: 0 0 6px !important; }
#status-card-title h3, #status-card-title p {
  margin: 0 !important; font-size: 0.95rem !important;
  font-weight: 600 !important; line-height: 1.3 !important;
}
#status-md { font-size: 0.9rem; line-height: 1.45; }
#status-md strong { font-weight: 600; }
#status-md p { margin: 0.3em 0 !important; }
#status-md ul { margin: 0.25em 0 0.5em 1.1em !important; padding: 0 !important; }
#scene-hint {
  margin-top: 8px !important; padding-top: 8px !important;
  border-top: 1px solid var(--lingxi-card-border);
  font-size: 0.85rem !important; color: #555; line-height: 1.4;
}
#scene-hint p { margin: 0 !important; }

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
#voice-mode-btn {
  min-width: var(--lingxi-compose-h) !important; width: var(--lingxi-compose-h) !important;
  height: var(--lingxi-compose-h) !important; max-width: var(--lingxi-compose-h) !important;
  padding: 0 !important; border-radius: 50% !important; font-size: 18px !important;
  line-height: 1 !important; flex: 0 0 auto !important;
}
#voice-mode-btn[aria-pressed="true"], body.lingxi-voice-mode #voice-mode-btn {
  background: #07c160 !important; color: #fff !important; border-color: #07c160 !important;
}
#compose-box textarea, #compose-box input {
  min-height: var(--lingxi-compose-h) !important; height: var(--lingxi-compose-h) !important;
  max-height: var(--lingxi-compose-h) !important; padding-top: 8px !important;
  padding-bottom: 8px !important; resize: none !important;
}
#compose-box { flex: 1 1 auto !important; min-width: 0 !important; }
.compose-actions {
  display: flex !important; flex-wrap: nowrap !important; gap: 6px !important;
  flex: 0 1 auto !important; white-space: nowrap !important; min-width: 0 !important;
}
.compose-actions button {
  height: var(--lingxi-compose-h) !important; white-space: nowrap !important;
  flex: 0 1 auto !important; min-width: 0 !important;
  padding-left: 10px !important; padding-right: 10px !important;
}
@media (max-width: 720px) {
  #compose-row.lingxi-compose, .lingxi-compose { flex-wrap: wrap !important; }
  .compose-actions { flex: 1 1 100% !important; justify-content: flex-end !important; }
}
#mic-panel { max-height: 0; overflow: hidden; opacity: 0; transition: all .2s; }
body.lingxi-voice-mode #mic-panel {
  max-height: 120px; opacity: 1; overflow: visible; margin-top: 4px;
}
#mic-panel .label-wrap { font-size: 12px !important; }
#reply-row {
  margin: 2px 0 4px !important; min-height: 0 !important; max-height: 44px !important;
  overflow: hidden;
}
#reply-audio {
  max-width: 280px; min-height: 0 !important; max-height: 40px !important;
  margin: 0 !important; padding: 0 !important;
}
#reply-audio .label-wrap {
  font-size: 11px !important; margin: 0 !important; padding: 0 !important;
  line-height: 1.1 !important;
}
#reply-audio audio { height: 28px !important; max-width: 260px; width: 100%; }
#reply-audio .waveform-container, #reply-audio .controls,
#reply-audio .empty, #reply-audio .icon-wrap {
  max-height: 28px !important; min-height: 0 !important;
}
#reply-audio .empty { padding: 2px !important; }
#chat-accordion { margin: 2px 0 !important; }
#ptt-hint { font-size: 12px; color: #666; min-height: 0; margin: 0 0 2px; }
#ptt-cancel-btn { display: none !important; }
"""

UI_HEAD = """
<script>
(function () {
  var PTT_CAPABLE = false; /* Gradio streaming Audio: no reliable Space-hold PTT */
  function tip(el, msg) {
    if (el) el.textContent = msg || "";
  }
  function isEditable(t) {
    if (!t) return false;
    if (t.isContentEditable) return true;
    var tag = (t.tagName || "").toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
    if (t.closest && t.closest('[contenteditable="true"], input, textarea, select'))
      return true;
    return false;
  }
  function voiceOn() {
    return document.body.classList.contains("lingxi-voice-mode");
  }
  function setVoiceMode(on) {
    document.body.classList.toggle("lingxi-voice-mode", !!on);
    var btn = document.getElementById("voice-mode-btn");
    if (btn) {
      btn.setAttribute("aria-pressed", on ? "true" : "false");
      btn.title = on ? "语音输入模式开（再点关闭）" : "语音输入模式";
    }
    var h = document.getElementById("ptt-hint");
    if (on) {
      tip(h, PTT_CAPABLE
        ? "语音模式：按住空格说话，松开丢弃未完成句；VAD 已截稳才发送。"
        : "语音模式已开：请点下方麦克风开启常听。Gradio 流式 Audio 无法可靠支持 Space 按住说话，已降级。");
    } else {
      tip(h, "");
    }
  }
  function onVoiceClick(ev) {
    ev.preventDefault();
    setVoiceMode(!voiceOn());
  }
  function onKeyDown(e) {
    if (!voiceOn()) return;
    if (e.code !== "Space" && e.key !== " ") return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (isEditable(e.target)) return;
    e.preventDefault();
    if (e.repeat) return;
    var h = document.getElementById("ptt-hint");
    if (!PTT_CAPABLE) {
      tip(h, "Space 按住说话不可用（已降级）：请点麦克风控件开始/停止常听。");
      return;
    }
    /* capable path reserved — not enabled on Gradio 6.20 streaming */
  }
  function onKeyUp(e) {
    if (!voiceOn()) return;
    if (e.code !== "Space" && e.key !== " ") return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (isEditable(e.target)) return;
    e.preventDefault();
    var cancel = document.getElementById("ptt-cancel-btn");
    if (cancel) cancel.click();
  }
  function bind() {
    var btn = document.getElementById("voice-mode-btn");
    if (btn && !btn.dataset.lingxiBound) {
      btn.dataset.lingxiBound = "1";
      btn.addEventListener("click", onVoiceClick);
      btn.setAttribute("aria-pressed", "false");
    }
    if (!window.__lingxiPttGuards) {
      window.__lingxiPttGuards = true;
      window.addEventListener("keydown", onKeyDown, true);
      window.addEventListener("keyup", onKeyUp, true);
    }
  }
  if (document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", bind);
  else bind();
  setInterval(bind, 1500);
})();
</script>
"""


def build_app(seed: int = 42) -> gr.Blocks:
    # Blocks 创建前显式安装；import 本模块不会改 gradio.route_utils
    install_gradio_delete_cache_patch()
    app = LingxiApp(seed=seed)
    with gr.Blocks(
        title=APP_TITLE,
        delete_cache=DELETE_CACHE,
    ) as demo:
        with gr.Row(elem_classes=["title-row"], equal_height=True):
            gr.Markdown(f"# {APP_TITLE}", elem_id="app-title", scale=1)
            with gr.Row(elem_classes=["scene-switch"], equal_height=True):
                gr.HTML('<span class="scene-label">场景</span>', elem_id="scene-label")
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
                aux_mode = gr.Dropdown(
                    choices=list(AUX_MODE_CHOICES),
                    value=app.aux_choice(),
                    label="辅助预览",
                    show_label=False,
                    elem_id="aux-mode-switch",
                    container=False,
                    filterable=False,
                    allow_custom_value=False,
                    scale=0,
                    min_width=0,
                )
                aux_img = gr.Image(
                    value=app.aux_frame(), format=UI_IMAGE_FORMAT,
                    interactive=False, scale=1, min_width=0,
                    label=app.aux_label(),
                    elem_id="aux-preview",
                    buttons=[],
                )
            with gr.Column(scale=2, elem_id="status-panel",
                           elem_classes=["lingxi-info-card"]):
                gr.Markdown("### 状态与对象", elem_id="status-card-title")
                status = gr.Markdown(app.status_text(), elem_id="status-md")
                hint_md = gr.Markdown(app.spec.ui_hint, elem_id="scene-hint")

        # 通讯行：声波图标 | 文本 | 重置/采集（大屏同行；窄屏整组换行）
        with gr.Row(elem_classes=["lingxi-compose"], elem_id="compose-row"):
            gr.Button(
                "〰", elem_id="voice-mode-btn",
                elem_classes=["voice-icon-btn"],
                scale=0, min_width=40,
            )
            box = gr.Textbox(
                placeholder="发消息…", show_label=False,
                elem_id="compose-box", container=False, scale=4,
                lines=1, max_lines=1,
            )
            with gr.Row(elem_classes=["compose-actions"], scale=0):
                b_reset = gr.Button("重置场景", scale=0,
                                    elem_id="btn-reset")
                b_enroll = gr.Button("开始采集", scale=0,
                                     elem_id="btn-enroll")
                b_enroll_cancel = gr.Button("取消采集", scale=0,
                                            elem_id="btn-enroll-cancel")

        gr.HTML(
            '<div id="ptt-hint" data-ptt-mode="degraded_mic_toggle"></div>',
            elem_id="ptt-hint-wrap",
        )
        # 降级：语音模式开启后才强调露出的既有流式麦克风
        with gr.Column(elem_id="mic-panel"):
            mic = gr.Audio(
                sources=["microphone"], type="numpy", streaming=True,
                label="麦克风（常听：说完停顿约 1 秒自动发送）",
                elem_id="mic-audio",
            )
        with gr.Row(elem_id="reply-row"):
            reply_audio = gr.Audio(
                label="播报", autoplay=True, interactive=False,
                elem_id="reply-audio", show_label=True, scale=0,
            )
        b_ptt_cancel = gr.Button(
            "ptt_cancel", elem_id="ptt-cancel-btn", visible=False)
        with gr.Accordion("对话记录", open=False, elem_id="chat-accordion"):
            chat = gr.Chatbot(label="对话", elem_id="chat-log")

        box.submit(app.user_message, box, [box, chat])
        mic.stream(app.voice_stream, mic, None, stream_every=0.3)
        b_ptt_cancel.click(app.voice_discard_incomplete, None, None)
        b_reset.click(app.btn_reset, None, chat)
        b_enroll.click(app.btn_enroll_start, None, chat)
        b_enroll_cancel.click(app.btn_enroll_cancel, None, chat)
        scene_dd.change(app.switch_scene, scene_dd, [chat, camera, status])
        scene_dd.change(lambda cn: next(sp.ui_hint for sp in SCENES.values()
                                        if sp.cn_name == cn), scene_dd, hint_md)

        def _on_aux_mode(choice: str):
            img, label, choice_out = app.set_aux_mode(choice)
            return gr.update(value=img, label=label), choice_out

        aux_mode.change(_on_aux_mode, aux_mode, [aux_img, aux_mode])

        def _tick_ui():
            hist, frame, status_txt, aux, tts, label, choice = app.tick()
            return (
                hist, frame, status_txt,
                gr.update(value=aux, label=label),
                tts, choice,
            )

        timer = gr.Timer(TIMER_INTERVAL_S)  # 只读 latest-frame，不排队补旧帧
        timer.tick(
            _tick_ui, None,
            [chat, camera, status, aux_img, reply_audio, aux_mode],
            queue=False)
    return demo


def launch_kwargs() -> dict:
    """供 run_ui / __main__ 显式传入 Gradio 6 launch 的 css/head（优先于 Blocks 弃用参数）。"""
    return {"css": UI_CSS, "head": UI_HEAD}


if __name__ == "__main__":
    build_app().launch(
        server_name="0.0.0.0", server_port=7861, **launch_kwargs())
