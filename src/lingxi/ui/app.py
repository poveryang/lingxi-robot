"""灵犀 Gradio 演示界面（阶段 E）。

布局：左侧相机实时画面 + 状态面板；右侧对话 + 控制按钮。
线程安全约定：env.render 只在机器人线程（执行中）或确认空闲时调用；
执行事件经线程安全队列由定时器刷入对话流。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path

import gradio as gr
import gymnasium as gym

import lingxi.simulation.desk_scene  # noqa: F401 - 注册环境
from lingxi.agent.planner import PlanError, make_plan
from lingxi.dialogue.manager import DialogueManager
from lingxi.execution.orchestrator import Orchestrator, RobotState
from lingxi.execution.session import RobotSession

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent

STATE_CN = {"idle": "空闲", "executing": "执行中", "paused": "已暂停", "cancelling": "取消中"}


class LingxiApp:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.env = gym.make(
            "DeskCollaboration-v1", obs_mode="none", control_mode="pd_joint_pos",
            render_mode="rgb_array", reward_mode="none", sim_backend="physx_cpu",
        )
        self.env.reset(seed=seed)
        self.session = RobotSession(self.env)
        self.session.last_frame = None
        self._events: deque = deque()
        self.orch = Orchestrator(
            self.session,
            on_event=self._events.append,
            video_dir=REPO_ROOT / "artifacts" / "videos",
            log_path=REPO_ROOT / "artifacts" / "logs" / f"ui_session_{int(time.time())}.jsonl",
        )
        self.dm = DialogueManager()
        self._ui_lock = threading.Lock()
        self._refresh_idle_frame()

    # ---------------- 画面与状态 ----------------
    def _refresh_idle_frame(self):
        """仅在机器人空闲（无线程步进）时安全调用 render。"""
        if self.orch.state == RobotState.IDLE:
            try:
                self.session.capture_frame()
                self.session.frames = []  # 空闲刷新不进视频
            except Exception:  # noqa: BLE001
                pass

    def camera_frame(self):
        if self.orch.state == RobotState.IDLE:
            self._refresh_idle_frame()
        return self.session.last_frame

    def status_text(self) -> str:
        state = STATE_CN.get(self.orch.state.value, self.orch.state.value)
        queued = len(self.orch._queue)
        lines = [f"**机器人状态**：{state}" + (f"（队列中还有 {queued} 个任务）" if queued else "")]
        lines.append("**场景对象**：")
        for e in self.orch.snapshot():
            mark = ""
            if e["state"].get("grasped"):
                mark = "（夹爪中）"
            elif e["state"].get("inside"):
                mark = f"（在 {e['state']['inside']} 内）"
            lines.append(f"- {e['id']} {mark}")
        return "\n".join(lines)

    # ---------------- 对话 ----------------
    def user_message(self, text: str, history: list):
        text = (text or "").strip()
        if not text:
            return "", history
        history = history + [{"role": "user", "content": text}]
        with self._ui_lock:
            turn = self.dm.handle(text, self.orch.snapshot())
            replies = [turn.reply]
            if turn.control:
                ok = {
                    "pause": self.orch.pause,
                    "resume": self.orch.resume,
                    "cancel": self.orch.cancel,
                    "modify": (lambda: self.orch.patch_target(turn.patch_target_id)
                               if turn.patch_target_id else False),
                }[turn.control]()
                if not ok and turn.control in ("pause", "resume", "cancel"):
                    replies.append("（当前没有正在执行的任务）")
            if turn.goals:
                for goal in turn.goals:
                    try:
                        plan = make_plan(goal, self.orch.snapshot())
                        self.orch.submit(plan)
                    except PlanError as e:
                        replies.append(str(e))
                if turn.state.value != "waiting_clarification":
                    self.dm.reset()
        history.append({"role": "assistant", "content": "\n".join(replies)})
        return "", history

    # ---------------- 按钮 ----------------
    def btn_pause(self, history):
        return self._ctl(history, self.orch.pause, "暂停")

    def btn_resume(self, history):
        return self._ctl(history, self.orch.resume, "继续")

    def btn_cancel(self, history):
        return self._ctl(history, self.orch.cancel, "取消")

    def btn_fault(self, history):
        self.session.inject_fault("grasp_miss")
        return history + [{"role": "assistant", "content": "（已注入一次抓取失败，用于失败恢复演示）"}]

    def btn_reset(self, history):
        self.orch.cancel()
        self.orch.wait(60)
        self.env.reset(seed=self.seed)
        self.dm.reset()
        self._refresh_idle_frame()
        return history + [{"role": "assistant", "content": "场景已重置。"}]

    def _ctl(self, history, fn, name):
        ok = fn()
        msg = f"（{name}指令已发出）" if ok else f"（当前无法{name}：没有正在执行的任务）"
        return history + [{"role": "assistant", "content": msg}]

    # ---------------- 定时刷新 ----------------
    def tick(self, history: list):
        while self._events:
            ev = self._events.popleft()
            if ev.message and ev.kind != "video_saved":
                history = history + [{"role": "assistant", "content": ev.message}]
        return history, self.camera_frame(), self.status_text()


def build_app(seed: int = 42) -> gr.Blocks:
    app = LingxiApp(seed=seed)
    with gr.Blocks(title="灵犀桌面机器人") as demo:
        gr.Markdown("# 灵犀桌面机器人\n听得懂、问得清、做得到。试试：**把红色的东西放进左边盒子**；执行中可随时说：停一下 / 继续 / 取消 / 改放到右边。")
        with gr.Row():
            with gr.Column(scale=5):
                camera = gr.Image(value=app.camera_frame(), label="机器人视角", interactive=False)
                status = gr.Markdown(app.status_text())
            with gr.Column(scale=5):
                chat = gr.Chatbot(label="对话")
                box = gr.Textbox(placeholder="对灵犀说…（回车发送）", show_label=False)
                with gr.Row():
                    b_pause = gr.Button("⏸ 暂停")
                    b_resume = gr.Button("▶ 继续")
                    b_cancel = gr.Button("⏹ 取消")
                    b_fault = gr.Button("💥 注入失败")
                    b_reset = gr.Button("🔄 重置场景")

        box.submit(app.user_message, [box, chat], [box, chat])
        b_pause.click(app.btn_pause, chat, chat)
        b_resume.click(app.btn_resume, chat, chat)
        b_cancel.click(app.btn_cancel, chat, chat)
        b_fault.click(app.btn_fault, chat, chat)
        b_reset.click(app.btn_reset, chat, chat)
        timer = gr.Timer(0.5)
        timer.tick(app.tick, chat, [chat, camera, status])
        demo.queue(default_concurrency_limit=1)
    return demo


if __name__ == "__main__":
    build_app().launch(server_name="0.0.0.0", server_port=7860)
