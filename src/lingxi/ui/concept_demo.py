"""概念演示 UI：左栏播预录视频分段并在关键帧暂停；右辅助区提示未接深度相机。

不启 ManiSkill / 真机 / USB。语音或文本触发「放下 / 举起」两段动作。
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import gradio as gr
import numpy as np
import yaml

from lingxi.video import RENDER_SIZE, UI_IMAGE_FORMAT, UI_TIMER_INTERVAL_S

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "concept_demo.yaml"


def _resize_rgb(frame: np.ndarray, max_width: int = RENDER_SIZE[0]) -> np.ndarray:
    """按原始横纵比缩小到不超过 max_width，避免拉伸变形。"""
    import cv2

    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    new_w = max_width
    new_h = max(1, int(round(h * (new_w / w))))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

_LOWER_MARKERS = ("把手放下", "放下手", "放下胳膊", "放下手臂", "放下")
_RAISE_MARKERS = ("把手举起来", "把手举起", "举起手", "举手", "抬起手", "抬手", "举起来")


class DemoPhase(str, Enum):
    IDLE_RAISED = "idle_raised"       # 开场：举起，等待「放下」
    PLAYING_LOWER = "playing_lower"
    IDLE_LOWERED = "idle_lowered"     # 已放下，等待「举起」
    PLAYING_RAISE = "playing_raise"
    DONE = "done"


@dataclass
class Segment:
    start_frame: int
    end_frame: int
    reply: str


def _normalize(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]", "", (text or "").strip().lower())


def _match_intent(text: str) -> Optional[str]:
    t = _normalize(text)
    if not t:
        return None
    # 更长短语优先
    for m in sorted(_RAISE_MARKERS, key=len, reverse=True):
        if _normalize(m) in t:
            return "raise"
    for m in sorted(_LOWER_MARKERS, key=len, reverse=True):
        if _normalize(m) in t:
            return "lower"
    return None


def _sec_to_frame(sec: float, fps: float) -> int:
    return max(0, int(round(float(sec) * float(fps))))


def _placeholder_frame(message: str, size: tuple[int, int] = (960, 720)) -> np.ndarray:
    """无中文字体依赖的占位帧（英文+简单布局）；中文说明走右侧 Markdown。"""
    h, w = size[1], size[0]
    img = np.full((h, w, 3), 36, dtype=np.uint8)
    img[h // 2 - 40: h // 2 + 40, :] = 48
    # 中部提示条
    img[h // 2 - 2: h // 2 + 2, w // 6: 5 * w // 6] = 120
    return img


class ConceptVideoPlayer:
    """预载全部帧；播放线程按 fps 推进 [start, end) 后停在 end-1。"""

    def __init__(self, video_path: Path, config: dict[str, Any]):
        self.video_path = Path(video_path)
        self._lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self.fps = 25.0
        self.phase = DemoPhase.IDLE_RAISED
        self._play_end = 0
        self._index = 0
        self._stop = threading.Event()
        self._wake = threading.Event()
        self.status_line = "等待指令"
        self.lower: Segment
        self.raise_seg: Segment
        self.done_reply = str(config.get("done_reply") or "好的，动作完成。")
        self._load(config)
        self._thread = threading.Thread(
            target=self._loop, name="concept-video", daemon=True)
        self._thread.start()

    def _resolve_bound(self, block: dict | None, *, default_sec: float) -> int:
        block = block or {}
        if "frames" in block:
            return int(block["frames"])
        if "seconds" in block:
            return _sec_to_frame(block["seconds"], self.fps)
        return _sec_to_frame(default_sec, self.fps)

    def _resolve_segment(self, block: dict, *, default_reply: str) -> Segment:
        if "start_frames" in block or "end_frames" in block:
            start = int(block.get("start_frames", 0))
            end = int(block.get("end_frames", start + 1))
        else:
            start = _sec_to_frame(block.get("start_seconds", 0.0), self.fps)
            end = _sec_to_frame(block.get("end_seconds", start / self.fps + 1.0), self.fps)
        if end <= start:
            end = start + 1
        return Segment(
            start_frame=start,
            end_frame=end,
            reply=str(block.get("reply") or default_reply),
        )

    def _load(self, config: dict[str, Any]) -> None:
        import cv2

        if not self.video_path.is_file():
            self._frames = [_placeholder_frame(
                f"Missing video:\n{self.video_path}")]
            self.fps = 25.0
            self.lower = Segment(0, 1, "好的，把手放下。")
            self.raise_seg = Segment(0, 1, "好的，把手举起来。")
            self.status_line = f"未找到视频：{self.video_path}"
            return

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            self._frames = [_placeholder_frame("Cannot open video")]
            self.fps = 25.0
            self.lower = Segment(0, 1, "好的，把手放下。")
            self.raise_seg = Segment(0, 1, "好的，把手举起来。")
            self.status_line = "无法打开视频文件"
            return

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if fps > 1e-3 else 25.0
        frames: list[np.ndarray] = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(_resize_rgb(rgb))
        cap.release()
        if not frames:
            frames = [_placeholder_frame("Empty video")]
        self._frames = frames
        n = len(frames)

        self.lower = self._resolve_segment(
            config.get("lower") or {}, default_reply="好的，把手放下。")
        self.raise_seg = self._resolve_segment(
            config.get("raise") or {}, default_reply="好的，把手举起来。")
        # clamp
        self.lower.start_frame = min(max(0, self.lower.start_frame), n - 1)
        self.lower.end_frame = min(max(self.lower.start_frame + 1, self.lower.end_frame), n)
        self.raise_seg.start_frame = min(max(0, self.raise_seg.start_frame), n - 1)
        self.raise_seg.end_frame = min(
            max(self.raise_seg.start_frame + 1, self.raise_seg.end_frame), n)

        idle = self._resolve_bound(config.get("idle_raised"), default_sec=0.0)
        idle = min(max(0, idle), n - 1)
        # 默认开场停在「放下」段起点（举起姿态）
        if "idle_raised" not in config:
            idle = self.lower.start_frame
        self._index = idle
        self.status_line = "等待指令"

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                playing = self.phase in (
                    DemoPhase.PLAYING_LOWER, DemoPhase.PLAYING_RAISE)
                end = self._play_end
                idx = self._index
                fps = self.fps
            if not playing:
                self._wake.wait(timeout=0.05)
                self._wake.clear()
                continue
            time.sleep(1.0 / max(fps, 1.0))
            with self._lock:
                if self.phase not in (
                        DemoPhase.PLAYING_LOWER, DemoPhase.PLAYING_RAISE):
                    continue
                if self._index + 1 >= end:
                    # 停在区间最后一帧
                    self._index = max(end - 1, 0)
                    if self.phase == DemoPhase.PLAYING_LOWER:
                        self.phase = DemoPhase.IDLE_LOWERED
                        self.status_line = "等待指令"
                    else:
                        self.phase = DemoPhase.DONE
                        self.status_line = "空闲"
                else:
                    self._index += 1

    def current_frame(self) -> np.ndarray:
        with self._lock:
            if not self._frames:
                return _placeholder_frame("no frames")
            # 拷贝，避免 Gradio 编码侧与播放线程共享同一 ndarray
            return self._frames[min(self._index, len(self._frames) - 1)].copy()

    def frame_index(self) -> int:
        with self._lock:
            return int(self._index)

    def phase_value(self) -> str:
        with self._lock:
            return self.phase.value

    def status(self) -> str:
        with self._lock:
            return self.status_line

    def request(self, intent: str) -> tuple[bool, str]:
        """intent: lower|raise。返回 (accepted, reply_or_hint)。"""
        with self._lock:
            if intent == "lower":
                if self.phase != DemoPhase.IDLE_RAISED:
                    if self.phase == DemoPhase.IDLE_LOWERED:
                        return False, "手臂已经放下了，可以说「把手举起来」。"
                    if self.phase == DemoPhase.DONE:
                        return False, "当前已结束，请点击「重置场景」。"
                    return False, "正在执行，请稍候。"
                self._index = self.lower.start_frame
                self._play_end = self.lower.end_frame
                self.phase = DemoPhase.PLAYING_LOWER
                self.status_line = "执行中"
                self._wake.set()
                return True, self.lower.reply
            if intent == "raise":
                if self.phase != DemoPhase.IDLE_LOWERED:
                    if self.phase == DemoPhase.IDLE_RAISED:
                        return False, "请先说「把手放下」。"
                    if self.phase == DemoPhase.DONE:
                        return False, "当前已结束，请点击「重置场景」。"
                    return False, "正在执行，请稍候。"
                self._index = self.raise_seg.start_frame
                self._play_end = self.raise_seg.end_frame
                self.phase = DemoPhase.PLAYING_RAISE
                self.status_line = "执行中"
                self._wake.set()
                return True, self.raise_seg.reply
            return False, "可以说「把手放下」或「把手举起来」。"

    def reset(self) -> None:
        with self._lock:
            self.phase = DemoPhase.IDLE_RAISED
            self._index = self.lower.start_frame
            self._play_end = self._index
            self.status_line = "等待指令"
            self._wake.set()

    def robot_state_cn(self) -> str:
        """与主 UI STATE_CN 对齐的粗状态。"""
        with self._lock:
            if self.phase in (DemoPhase.PLAYING_LOWER, DemoPhase.PLAYING_RAISE):
                return "执行中"
            if self.phase == DemoPhase.DONE:
                return "空闲"
            return "空闲"

    def close(self) -> None:
        self._stop.set()
        self._wake.set()


class ConceptDemoApp:
    def __init__(self, config_path: Path | None = None):
        from lingxi.obs import new_session_logger
        from lingxi.voice.asr import WhisperASR
        from lingxi.voice.tts import create_tts

        self.logger = new_session_logger("concept_demo")
        path = Path(config_path or DEFAULT_CONFIG)
        raw = {}
        if path.is_file():
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        video = Path(raw.get("video") or "artifacts/videos/concept_demo/arm_demo.mp4")
        if not video.is_absolute():
            video = REPO_ROOT / video
        self.player = ConceptVideoPlayer(video, raw)
        self.chat_log: list[dict] = []
        self._chat_lock = threading.Lock()
        self.tts = create_tts(logger=self.logger)
        self.asr = WhisperASR(logger=self.logger)
        threading.Thread(
            target=self.asr.warm_start, daemon=True, name="asr-warm-concept"
        ).start()
        self._tts_out: list = []
        self._tts_lock = threading.Lock()
        self._vad_chunks: list = []
        self._vad_sr = 16000
        from lingxi.ui.app import aux_empty_frame

        self._aux_empty = aux_empty_frame()
        self.done_reply = self.player.done_reply
        self._aux_mode_choice = "前置相机"
        self._chat_version = 0
        self._chat_tick_version = -1
        self._last_status = ""
        self._last_frame_idx = -1
        self.logger.log(
            "concept_demo", "ready",
            video=str(video),
            frames=len(self.player._frames),
            fps=self.player.fps,
            lower=(self.player.lower.start_frame, self.player.lower.end_frame),
            raise_seg=(
                self.player.raise_seg.start_frame,
                self.player.raise_seg.end_frame,
            ),
            log=str(self.logger.path),
        )

    def _append(self, role: str, content: str) -> None:
        with self._chat_lock:
            self.chat_log.append({"role": role, "content": content})
            self._chat_version += 1

    def history(self) -> list[dict]:
        with self._chat_lock:
            # 最新在上，与主 UI 一致
            return list(reversed(self.chat_log))

    def _speak_async(self, text: str) -> None:
        def _run():
            path = self.tts.synthesize(text)
            if path:
                with self._tts_lock:
                    self._tts_out.append(path)

        threading.Thread(target=_run, daemon=True, name="concept-tts").start()

    def _handle_command(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        self._append("user", text)
        intent = _match_intent(text)
        self.logger.log(
            "concept_demo", "command",
            text=text, intent=intent,
            phase_before=self.player.phase_value(),
            frame=self.player.frame_index(),
        )
        if intent is None:
            reply = "可以说「把手放下」或「把手举起来」。"
            self._append("assistant", reply)
            self._speak_async(reply)
            return
        ok, reply = self.player.request(intent)
        self.logger.log(
            "concept_demo", "play",
            intent=intent, accepted=ok, reply=reply,
            phase=self.player.phase_value(),
            frame=self.player.frame_index(),
        )
        self._append("assistant", reply)
        self._speak_async(reply)

    def _ui_after_command(self):
        """文字/语音提交后立刻推一帧，不单靠 Timer。"""
        return (
            "",
            self.history(),
            gr.update(value=self.player.current_frame()),
            self.status_text(),
        )

    def user_message(self, text: str):
        try:
            self._handle_command(text)
        except Exception as e:  # noqa: BLE001
            self.logger.log("concept_demo", "handler_crash", error=repr(e))
            self._append("assistant", "（处理出错，请重试）")
        return self._ui_after_command()

    def set_aux_mode(self, choice: str):
        """前置 / 腕部切换：两路均未接入，画面与 caption 一致。"""
        self._aux_mode_choice = choice or "前置相机"
        return gr.update(
            value=self._aux_empty, label="深度相机未接入",
        ), self._aux_mode_choice

    def status_text(self) -> str:
        phase = self.player.phase_value()
        state = self.player.robot_state_cn()
        return f"状态：{state}\n\n阶段：`{phase}`"

    def voice_stream(self, chunk):
        import time as _t

        rms = 0.0
        if chunk is not None:
            try:
                _sr, data = chunk
                self._vad_sr = int(_sr or 16000)
                arr = np.asarray(data)
                if arr.ndim > 1:
                    arr = arr.mean(axis=-1)
                if np.issubdtype(arr.dtype, np.floating):
                    f = np.clip(arr.astype(np.float32), -1.0, 1.0)
                    rms = float(np.sqrt(np.mean(np.square(f))) * 32767.0)
                    self._vad_chunks.append(f)
                else:
                    i16 = arr.astype(np.int16)
                    rms = float(np.sqrt(np.mean(i16.astype(np.float64) ** 2)))
                    self._vad_chunks.append(i16.astype(np.float32) / 32767.0)
            except Exception as e:  # noqa: BLE001
                self.logger.log("concept_demo", "voice_stream_err", error=repr(e))
        return (
            f'<span id="lingxi-voice-rms" data-rms="{rms:.0f}" '
            f'data-ts="{int(_t.time() * 1000)}"></span>'
        )

    def voice_commit(self):
        n_chunks = len(self._vad_chunks)
        if not self._vad_chunks:
            self.logger.log("concept_demo", "asr_empty_buf")
            return self._ui_after_command()
        try:
            audio = np.concatenate(self._vad_chunks)
            self._vad_chunks = []
            text = self._transcribe_array(audio, self._vad_sr)
            self.logger.log(
                "concept_demo", "asr_result",
                text=text, chunks=n_chunks, samples=int(audio.shape[0]),
            )
            if text:
                self._handle_command(text)
            else:
                self._append("assistant", "（没听清，请再说一次或改用文字）")
        except Exception as e:  # noqa: BLE001
            self.logger.log("concept_demo", "asr_crash", error=repr(e))
            self._append("assistant", "（语音识别失败，请改用文字）")
        return self._ui_after_command()

    def _transcribe_array(self, audio_f32: np.ndarray, sr: int) -> str:
        import tempfile
        import wave

        from lingxi.voice.asr import maybe_boost_quiet, resample_i16_to_f32

        if audio_f32.dtype != np.float32:
            audio_f32 = audio_f32.astype(np.float32)
        peak = float(np.max(np.abs(audio_f32))) + 1e-8
        if peak > 1.0:
            audio_f32 = audio_f32 / peak
        if sr != 16000:
            i16 = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16)
            audio_f32 = resample_i16_to_f32(i16, sr, sr_out=16000)
            sr = 16000
        audio_f32 = maybe_boost_quiet(audio_f32)
        i16 = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = tmp.name
        try:
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(i16.tobytes())
            return (self.asr.transcribe(path) or "").strip()
        finally:
            Path(path).unlink(missing_ok=True)

    def btn_reset(self):
        self.player.reset()
        with self._chat_lock:
            self.chat_log.clear()
            self._chat_version += 1
        self._last_status = ""
        self._last_frame_idx = -1
        return (
            self.history(),
            gr.update(value=self.player.current_frame()),
            self.status_text(),
        )

    def tick(self):
        idx = self.player.frame_index()
        status = self.status_text()
        with self._tts_lock:
            tts = self._tts_out.pop(0) if self._tts_out else gr.skip()

        with self._chat_lock:
            version = self._chat_version
        if version == self._chat_tick_version:
            chat = gr.skip()
        else:
            self._chat_tick_version = version
            chat = self.history()

        if idx == self._last_frame_idx:
            frame = gr.skip()
        else:
            self._last_frame_idx = idx
            frame = gr.update(value=self.player.current_frame())

        if status == self._last_status:
            status_out = gr.skip()
        else:
            self._last_status = status
            status_out = status

        return chat, frame, status_out, tts

    def close(self):
        self.player.close()


def build_concept_demo(config_path: Path | None = None) -> gr.Blocks:
    from lingxi.ui.app import (
        APP_TITLE,
        AUX_MODE_CHOICES,
        UI_CSS,
        UI_HEAD,
        install_gradio_delete_cache_patch,
    )

    install_gradio_delete_cache_patch()
    app = ConceptDemoApp(config_path=config_path)

    with gr.Blocks(title=APP_TITLE) as demo:
        with gr.Row(elem_classes=["title-row"], equal_height=True):
            gr.Markdown(f"# {APP_TITLE}", elem_id="app-title", scale=1)
            with gr.Row(elem_classes=["scene-switch"], equal_height=True):
                gr.Dropdown(
                    choices=["桌面协作"],
                    value="桌面协作",
                    label="场景",
                    show_label=False,
                    elem_id="scene-dropdown",
                    container=False,
                    scale=0,
                    min_width=160,
                    interactive=False,
                )
                b_reset = gr.Button(
                    "重置场景", scale=0, min_width=84, elem_id="btn-reset")

        with gr.Row(equal_height=True, elem_classes=["lingxi-main-row"],
                    elem_id="main-preview"):
            camera = gr.Image(
                value=app.player.current_frame(),
                label="全局视角",
                format=UI_IMAGE_FORMAT, interactive=False, scale=6,
                elem_id="global-view",
            )
            with gr.Column(scale=0, elem_id="aux-preview-col",
                           elem_classes=["lingxi-aux-col"]):
                aux_mode = gr.Radio(
                    choices=list(AUX_MODE_CHOICES),
                    value="前置相机",
                    label="辅助预览",
                    show_label=False,
                    elem_id="aux-mode-switch",
                    container=False,
                    scale=0,
                )
                aux_img = gr.Image(
                    value=app._aux_empty, format=UI_IMAGE_FORMAT,
                    interactive=False, scale=1, min_width=0,
                    label="深度相机未接入",
                    elem_id="aux-preview", buttons=[],
                )
            with gr.Column(scale=2, elem_id="status-panel",
                           elem_classes=["lingxi-info-card", "status-full"]):
                gr.Markdown("### 状态", elem_id="status-card-title")
                status = gr.Markdown(app.status_text(), elem_id="status-md")

        with gr.Row(elem_classes=["lingxi-compose"], elem_id="compose-row"):
            with gr.Row(elem_id="compose-input-half"):
                mic = gr.Audio(
                    sources=["microphone"], type="numpy", streaming=True,
                    label="语音输入", show_label=False, container=False,
                    elem_id="mic-audio", scale=0, min_width=40,
                )
                box = gr.Textbox(
                    placeholder="发消息…",
                    show_label=False, elem_id="compose-box", container=False,
                    scale=4, lines=1, max_lines=1, interactive=True,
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

        voice_rms = gr.HTML(
            '<span id="lingxi-voice-rms" data-rms="0"></span>',
            elem_id="voice-rms",
        )
        with gr.Accordion("对话记录", open=False, elem_id="chat-accordion"):
            chat = gr.Chatbot(
                label="对话", elem_id="chat-log",
                height=320, autoscroll=False,
                value=app.history(),
            )

        # 与主 UI 一致：空格停录时 JS 点此保底提交（UI_HEAD → clickVoiceCommit）
        voice_commit_btn = gr.Button(
            "voice-commit", elem_id="btn-voice-commit", visible="hidden")

        box.submit(
            app.user_message, box, [box, chat, camera, status])
        mic.stream(
            app.voice_stream, mic, voice_rms,
            stream_every=0.3, queue=False, show_progress="hidden",
        )
        mic.stop_recording(
            app.voice_commit, None, [box, chat, camera, status],
            show_progress="hidden",
        )
        voice_commit_btn.click(
            app.voice_commit, None, [box, chat, camera, status],
            show_progress="hidden",
        )
        aux_mode.change(
            app.set_aux_mode, aux_mode, [aux_img, aux_mode],
            show_progress="hidden",
        )
        b_reset.click(app.btn_reset, None, [chat, camera, status])

        def _tick():
            return app.tick()

        timer = gr.Timer(UI_TIMER_INTERVAL_S)
        timer.tick(
            _tick, None,
            [chat, camera, status, reply_audio],
            queue=False,
        )

        demo.unload(app.close)

    demo._lingxi_css = UI_CSS  # type: ignore[attr-defined]
    demo._lingxi_head = UI_HEAD  # type: ignore[attr-defined]
    return demo


def concept_launch_kwargs(demo: gr.Blocks) -> dict:
    return {
        "css": getattr(demo, "_lingxi_css", ""),
        "head": getattr(demo, "_lingxi_head", ""),
    }
