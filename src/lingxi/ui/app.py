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
        self._build(scene_key)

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

    def history(self) -> list[dict]:
        with self._chat_lock:
            return self.chat_log

    # ---------------- 画面与状态 ----------------
    def _refresh_idle_frame(self):
        if self.orch.state == RobotState.IDLE:
            try:
                self.session.capture_frame()
                self.session.frames = []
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
            for rule in turn.standing_rules:
                if not self.orch.start_standing(rule):
                    replies.append("我正在忙，请先说'取消'再下达持续任务。")
                    break
            if turn.goals:
                for goal in turn.goals:
                    try:
                        plan = make_plan(goal, self.orch.snapshot())
                        self.orch.submit(plan)
                    except PlanError as e:
                        replies.append(str(e))
                if turn.state.value != "waiting_clarification":
                    self.dm.reset()
        self._append("assistant", "\n".join(r for r in replies if r))
        return "", self.history()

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
    def percep_frame(self):
        """RGBD 感知面板：感知场景图的带锁可视化缓存（任意线程可读）。"""
        viz = getattr(self.session.world, "viz_frame", None)
        return viz() if viz else None

    def tick(self):
        if self._switching:
            return self.history(), None, "**机器人状态**：场景切换中……", None
        while self._events:
            ev = self._events.popleft()
            if ev.message and ev.kind != "video_saved":
                self._append("assistant", ev.message)
        return (self.history(), self.camera_frame(), self.status_text(),
                self.percep_frame())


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
        with gr.Row():
            b_pause = gr.Button("⏸ 暂停")
            b_resume = gr.Button("▶ 继续")
            b_cancel = gr.Button("⏹ 取消")
            b_fault = gr.Button("💥 注入失败")
            b_reset = gr.Button("🔄 重置场景")
        # ---- 输入框在前（未来替换为语音键），对话记录随后可折叠 ----
        box = gr.Textbox(placeholder="对灵犀说…（回车发送）", show_label=False)
        with gr.Accordion("对话记录", open=True):
            chat = gr.Chatbot(label="对话")

        box.submit(app.user_message, box, [box, chat])
        b_pause.click(app.btn_pause, None, chat)
        b_resume.click(app.btn_resume, None, chat)
        b_cancel.click(app.btn_cancel, None, chat)
        b_fault.click(app.btn_fault, None, chat)
        b_reset.click(app.btn_reset, None, chat)
        scene_dd.change(app.switch_scene, scene_dd, [chat, camera, status])
        scene_dd.change(lambda cn: next(sp.ui_hint for sp in SCENES.values()
                                        if sp.cn_name == cn), scene_dd, hint_md)
        timer = gr.Timer(0.15)  # ~6-7fps；只做只读搬运，负载可忽略
        timer.tick(app.tick, None, [chat, camera, status, percep])
    return demo


if __name__ == "__main__":
    build_app().launch(server_name="0.0.0.0", server_port=7860)
