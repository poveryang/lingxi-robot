"""灵犀 Gradio 演示界面（阶段 E，体验修复版）。

设计要点（对应用户反馈的四个问题）：
- 服务端持有唯一权威对话记录（chat_log + 锁），所有处理器/定时器都返回全量记录，
  杜绝并发事件互相覆盖导致的消息丢失；
- 不设全局单并发：对话处理（含 LLM 延迟）与画面刷新互不排队，只用锁保护对话状态；
- 画面定时器 0.25s（约 4fps），只读 last_frame，不跨线程调 render；
- 重置走 session.sync_after_reset()：空转数步刷新物理接触缓存，
  消除 env.reset 后 is_grasping 误报（"以为手里抓着东西"）。
- 全链路 JSONL 日志（obs.JsonlLogger）：llm / dialogue / exec / ui 同一文件。
"""

from __future__ import annotations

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

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent

STATE_CN = {"idle": "空闲", "executing": "执行中", "monitoring": "监控中",
            "paused": "已暂停", "cancelling": "取消中"}


class LingxiApp:
    def __init__(self, seed: int = 42, scene_key: str = "desk"):
        self.seed = seed
        self.logger = new_session_logger("ui")
        self._switching = False   # 场景重建窗口内 tick 不得触碰 env（已 close，agent 为 None）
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
        self._build(scene_key)

    def _vad_reset(self):
        self._vbuf: list = []          # 累积的 int16 音频块
        self._v_sr: int = 16000
        self._v_speech_sec = 0.0       # 已累计的有效语音时长
        self._v_silence_sec = 0.0      # 语音之后的连续静音时长

    def _build(self, scene_key: str):
        self.spec, self.env, self.session = build_scene(scene_key, seed=self.seed)
        if hasattr(self.session.world, "logger"):
            self.session.world.logger = self.logger   # 感知回退/失败入全链路日志
        self.session.last_frame = None
        self._events: deque = deque()
        self.orch = Orchestrator(
            self.session,
            on_event=self._events.append,
            video_dir=REPO_ROOT / "artifacts" / "videos",
            logger=self.logger,
            continuous=self.spec.continuous,   # 流水线：监控线程常开，对话前皮带就转
            narration=self.spec.narration,     # 流水线简洁播报，桌面逐步骤播报
        )
        self.dm = DialogueManager(
            parser=IntentParser(LLMClient(logger=self.logger)), logger=self.logger,
            scene=self.spec)
        # 服务端权威对话记录
        self._chat_lock = threading.Lock()
        self.chat_log: list[dict] = []
        # 对话状态锁（dm/orch 提交互斥；不覆盖 LLM 调用以外的刷新路径）
        self._dm_lock = threading.Lock()
        self._refresh_idle_frame()

    def switch_scene(self, scene_cn: str):
        key = next((k for k, sp in SCENES.items() if sp.cn_name == scene_cn), "desk")
        self.logger.log("ui", "switch_scene", scene=key)
        self._switching = True
        try:
            self.orch.cancel()
            self.orch.wait(90)
            self.orch.close()
            self.env.close()
            with self._chat_lock:
                self.chat_log = []
                self._events.clear()
            from lingxi.scene.catalog import clear_taught_attributes
            clear_taught_attributes()   # 教的属性随场景重建失效
            self._build(scene_key=key)
            self._refresh_idle_frame()
        finally:
            self._switching = False
        self._append("assistant", f"已切换到{self.spec.cn_name}场景。{self.spec.ui_hint}")
        return self.history(), self.camera_frame(), self.status_text()

    # ---------------- 对话记录（唯一权威） ----------------
    def _append(self, role: str, content: str):
        with self._chat_lock:
            self.chat_log = self.chat_log + [{"role": role, "content": content}]
        if role == "assistant":
            self._last_reply = content

    def history(self) -> list[dict]:
        with self._chat_lock:
            return self.chat_log

    # ---------------- 画面与状态 ----------------
    def _refresh_idle_frame(self):
        if self.orch.state == RobotState.IDLE:
            try:
                self.session.capture_frame()
                self.session.frames.clear()
            except Exception:  # noqa: BLE001
                pass

    def camera_frame(self):
        if self.orch.state == RobotState.IDLE:
            self._refresh_idle_frame()
        return self.session.last_frame

    def status_text(self) -> str:
        state = STATE_CN.get(self.orch.state.value, self.orch.state.value)
        queued = len(self.orch._queue)
        # 每个区块之间用空行分隔——Markdown 会吞掉单个换行，导致"空闲"和
        # "场景对象"挤在同一行
        blocks = [f"**机器人状态**：{state}" + (f"（队列 {queued} 个任务）" if queued else "")]
        rules = self.orch.standing_rules
        if rules:
            blocks.append("**持续任务**：" + "；".join(r.description for r in rules))
        obj_lines = ["**场景对象**："]
        for e in self.orch.snapshot():
            mark = ""
            if e["state"].get("grasped"):
                mark = "（夹爪中）"
            elif e["state"].get("inside"):
                mark = f"（在 {e['state']['inside']} 内）"
            a = e["attributes"]
            tags = [t for t, on in (("易碎", a.get("fragile")),
                                    ("重", a.get("weight") == "heavy")) if on]
            if tags:
                mark += " ⚠" + "/".join(tags)
            obj_lines.append(f"- {e['id']} {mark}")
        blocks.append("\n".join(obj_lines))
        return "\n\n".join(blocks)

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
        with self._dm_lock:
            # 当前规则集注入解析上下文（"交换/调整规则去向"需要知道现有规则）
            self.dm.standing_desc = [r.description for r in self.orch.standing_rules]
            # 执行状态注入：modify 只在执行中有意义，空闲时"那就放旁边吧"是新任务
            self.dm.robot_busy = self.orch.state.value in ("executing", "paused")
            turn = self.dm.handle(text, self.orch.snapshot())
            replies = [turn.reply]
            if turn.control:
                ok = {
                    "pause": self.orch.pause,
                    "resume": self.orch.resume,
                    "cancel": self.orch.cancel,
                    "modify": (lambda: self.orch.patch_target(turn.patch_target_id)
                               if turn.patch_target_id else False),
                    "stop_rule": (lambda: self.orch.stop_rule(turn.rule_query)
                                  is not None),
                }[turn.control]()
                if not ok and turn.control in ("pause", "resume", "cancel"):
                    replies.append("（当前没有正在执行的任务）")
                if not ok and turn.control == "stop_rule":
                    replies.append("（没有找到这一类的持续任务）")
                if not ok and turn.control == "modify":
                    replies.append("现在没有执行中的任务可以调整——"
                                   "直接告诉我你想让我做什么就行。")
            for rule in turn.standing_rules:
                if not self.orch.start_standing(rule):
                    replies.append("我正在忙，请先说'取消'再下达持续任务。")
                    break
            if turn.goals:
                errs, ok = [], 0
                for goal in turn.goals:
                    try:
                        plan = make_plan(goal, self.orch.snapshot())
                        self.orch.submit(plan)
                        ok += 1
                    except PlanError as e:
                        errs.append(str(e))
                if errs and ok == 0:
                    # 全部目标被规划层拒绝（如属性冲突）：丢弃"好的，我将…"
                    # 只播风险提示——"好的"与拒绝矛盾（用户实测反馈）
                    replies = errs
                else:
                    replies.extend(errs)
                if turn.state.value != "waiting_clarification":
                    self.dm.reset()
        final = "\n".join(r for r in replies if r)
        self._append("assistant", final)
        if final != turn.reply:
            self.dm.amend_last_reply(final)   # 拒绝理由/求助进对话历史，供后续指代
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
        if chunk is None or self._switching:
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
        return self._ctl(self.orch.pause, "暂停")

    def btn_resume(self):
        return self._ctl(self.orch.resume, "继续")

    def btn_cancel(self):
        return self._ctl(self.orch.cancel, "取消")

    def btn_fault(self):
        self.session.inject_fault("grasp_miss")
        self.logger.log("ui", "button", name="fault")
        self._append("assistant", "（已注入一次抓取失败，用于失败恢复演示）")
        return self.history()

    def btn_reset(self):
        self.logger.log("ui", "button", name="reset")
        self._switching = True   # 重建窗口内 tick 不得触碰 env（与切场景同款防线）
        try:
            self.orch.cancel()
            self.orch.wait(60)
            self.orch.close()    # 常开监控线程必须停稳，env.reset 不能与步进并发
            self.env.reset(seed=self.seed)
            self.session.sync_after_reset()  # 关键：刷新接触缓存，消除抓取误报
            self.dm.reset()
            self.dm.clear_history()  # 历史里的场景事实已随重置失效
            from lingxi.scene.catalog import clear_taught_attributes
            clear_taught_attributes()
            if hasattr(self.session.world, "reset"):
                self.session.world.reset()
            with self._chat_lock:
                drained = len(self._events)
                self._events.clear()         # 丢弃重置前遗留的执行事件
            # 重建编排器（监控线程不可复活，直接换新；logger 是共享的不会被关闭）
            self.orch = Orchestrator(
                self.session, on_event=self._events.append,
                video_dir=REPO_ROOT / "artifacts" / "videos",
                logger=self.logger, continuous=self.spec.continuous,
                narration=self.spec.narration)
        finally:
            self._switching = False
        self.logger.log("ui", "reset_done", dropped_events=drained)
        self._append("assistant", "场景已重置。")
        return self.history()

    def _ctl(self, fn, name):
        ok = fn()
        self.logger.log("ui", "button", name=name, accepted=ok)
        self._append("assistant",
                     f"（{name}指令已发出）" if ok else f"（当前无法{name}：没有正在执行的任务）")
        return self.history()

    # ---------------- 定时刷新（只读 + 事件搬运，不做重活） ----------------
    def _speak(self, text: str):
        """合成一段播报并送往前端（独立线程调用，不阻塞 tick）。"""
        path = self.tts.synthesize(text)
        if path:
            import time as _t
            self._last_spoken = text     # 回声防御比对基准
            self._tts_out.append(path)
            self._last_tts_at = _t.time()

    def percep_frame(self):
        """RGBD 感知面板：感知场景图的带锁可视化缓存（任意线程可读）。"""
        viz = getattr(self.session.world, "viz_frame", None)
        return viz() if viz else None

    def tick(self):
        if self._switching:
            return (self.history(), None, "**机器人状态**：场景切换中……", None,
                    gr.skip())
        while self._events:
            ev = self._events.popleft()
            if ev.message and ev.kind != "video_saved":
                self._append("assistant", ev.message)
                # 需要用户介入的事件必须播报出声（用户实测：求助信息只在文字里看到）
                if ev.kind == "plan_failed" or "协助" in ev.message:
                    threading.Thread(target=self._speak, args=(ev.message,),
                                     daemon=True).start()
        self._maybe_ask_low_conf()
        tts = self._tts_out.popleft() if self._tts_out else gr.skip()
        return (self.history(), self.camera_frame(), self.status_text(),
                self.percep_frame(), tts)

    def _maybe_ask_low_conf(self):
        """O1：空闲且感知有低置信检测时，用相对空间话术主动问询（每会话最多一次）。"""
        from lingxi.dialogue.manager import DialogueState
        from lingxi.execution.orchestrator import RobotState

        if getattr(self, "_low_conf_asked", False):
            return
        if self.orch.state != RobotState.IDLE:
            return
        if self.dm.state == DialogueState.WAITING_CLARIFICATION:
            return
        world = self.session.world
        lows = getattr(world, "last_low_conf", None) or []
        if not lows:
            return
        det = lows[0]
        label = getattr(det, "shape", None)
        with self._dm_lock:
            turn = self.dm.ask_low_conf(det.position, self.orch.snapshot(),
                                        guessed_label=label)
        self._low_conf_asked = True
        self._append("assistant", turn.reply)
        threading.Thread(target=self._speak, args=(turn.reply,), daemon=True).start()


def build_app(seed: int = 42) -> gr.Blocks:
    app = LingxiApp(seed=seed)
    with gr.Blocks(title="灵犀机器人") as demo:
        with gr.Row(equal_height=True):
            gr.Markdown("## 灵犀机器人\n交互自然 · 行为透明 · 灵性互动的全场景智能机器人",
                        scale=1)
            scene_dd = gr.Dropdown(choices=[sp.cn_name for sp in SCENES.values()],
                                   value=app.spec.cn_name, label="场景",
                                   scale=0, min_width=200)
        # ---- 画面优先：全局视角 + RGBD 感知并排，状态侧栏 ----
        with gr.Row(equal_height=True):
            camera = gr.Image(value=app.camera_frame(), label="全局视角",
                              interactive=False, scale=2)
            percep = gr.Image(value=app.percep_frame(), interactive=False, scale=4,
                              label="RGBD 感知（左：检测叠加｜右：深度）")
            with gr.Column(scale=1, min_width=180):
                status = gr.Markdown(app.status_text())
                hint_md = gr.Markdown(app.spec.ui_hint)
        # 暂停/继续/取消已由语音（或打字）随时下达——按钮只留演示工具
        with gr.Row():
            b_fault = gr.Button("💥 注入失败", scale=0, min_width=140)
            b_reset = gr.Button("🔄 重置场景", scale=0, min_width=140)
        # ---- 语音输入 → 播报 → 文本输入（回落）→ 对话记录（可折叠） ----
        mic = gr.Audio(sources=["microphone"], type="numpy", streaming=True,
                       label="🎤 点一次开启常听模式：直接说话，停顿约 1 秒自动发送")
        reply_audio = gr.Audio(label="灵犀播报", autoplay=True, interactive=False)
        box = gr.Textbox(placeholder="或打字：对灵犀说…（回车发送）", show_label=False)
        with gr.Accordion("对话记录", open=True):
            chat = gr.Chatbot(label="对话")

        box.submit(app.user_message, box, [box, chat])
        mic.stream(app.voice_stream, mic, None, stream_every=0.3)
        b_fault.click(app.btn_fault, None, chat)
        b_reset.click(app.btn_reset, None, chat)
        scene_dd.change(app.switch_scene, scene_dd, [chat, camera, status])
        scene_dd.change(lambda cn: next(sp.ui_hint for sp in SCENES.values()
                                        if sp.cn_name == cn), scene_dd, hint_md)
        timer = gr.Timer(0.15)  # ~6-7fps；只做只读搬运，负载可忽略
        timer.tick(app.tick, None, [chat, camera, status, percep, reply_audio])
    return demo


if __name__ == "__main__":
    build_app().launch(server_name="0.0.0.0", server_port=7861)
