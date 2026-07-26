#!/usr/bin/env python3
"""对比 TTS / ASR 延迟：edge-tts vs Piper；ASR beam=5 vs beam=1。

用法：
  uv run python scripts/bench_voice_latency.py
  uv run python scripts/bench_voice_latency.py --skip-edge   # 无网时跳过 edge
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
import wave
from pathlib import Path

TEXTS = (
    "好的。",
    "已将苹果放到左边的盒子。",
    "成品盒6超出机械臂可达范围。需要你的协助。",
)


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[int((len(s) - 1) * p)]


def _summary(name: str, xs: list[float]) -> None:
    if not xs:
        print(f"{name}: n=0 (skipped/failed)")
        return
    print(
        f"{name}: n={len(xs)} mean={statistics.mean(xs):.0f} "
        f"p50={_pct(xs, 0.5):.0f} p95={_pct(xs, 0.95):.0f} "
        f"min={min(xs):.0f} max={max(xs):.0f} ms"
    )


def bench_tts(backend: str, repeats: int) -> list[float]:
    from lingxi.voice.tts import EdgeTTS, PiperTTS

    eng = PiperTTS() if backend == "piper" else EdgeTTS()
    # 预热
    eng.synthesize(TEXTS[0])
    xs: list[float] = []
    for _ in range(repeats):
        for text in TEXTS:
            t0 = time.perf_counter()
            path = eng.synthesize(text)
            ms = (time.perf_counter() - t0) * 1000
            if path:
                xs.append(ms)
                Path(path).unlink(missing_ok=True)
    return xs


def _make_asr_wav(seconds: float = 1.2) -> Path:
    """用 Piper 生成一段中文 wav，供 ASR 延迟对比（比纯静音更接近真实路径）。"""
    from lingxi.voice.tts import PiperTTS

    eng = PiperTTS()
    src = eng.synthesize("把苹果放到左边的盒子里面。")
    if not src:
        # 退化：写 16kHz 短静音
        path = Path(tempfile.mktemp(suffix=".wav"))
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * int(16000 * seconds))
        return path
    return Path(src)


def bench_asr(beam: int, repeats: int, wav: Path, gpu: str) -> list[float]:
    import os

    os.environ["LINGXI_ASR_GPU"] = gpu
    os.environ["LINGXI_ASR_BEAM"] = str(beam)
    from lingxi.voice.asr import WhisperASR

    asr = WhisperASR()
    asr.transcribe(str(wav), beam_size=beam)  # 预热加载
    xs: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        asr.transcribe(str(wav), beam_size=beam)
        xs.append((time.perf_counter() - t0) * 1000)
    return xs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--skip-edge", action="store_true")
    ap.add_argument("--asr-gpu", default="2")
    ap.add_argument("--skip-asr", action="store_true")
    args = ap.parse_args()

    print("=== TTS ===")
    piper_xs = bench_tts("piper", args.repeats)
    _summary("piper (local)", piper_xs)
    if not args.skip_edge:
        try:
            edge_xs = bench_tts("edge", args.repeats)
            _summary("edge-tts (net)", edge_xs)
            if piper_xs and edge_xs:
                speedup = statistics.mean(edge_xs) / statistics.mean(piper_xs)
                print(f"TTS mean speedup (edge/piper): {speedup:.2f}x")
                print(
                    f"TTS p50: edge {_pct(edge_xs, 0.5):.0f} → piper {_pct(piper_xs, 0.5):.0f} ms "
                    f"({(1 - _pct(piper_xs, 0.5) / _pct(edge_xs, 0.5)) * 100:.0f}% faster)"
                )
        except Exception as e:  # noqa: BLE001
            print(f"edge-tts failed: {e!r}")

    if args.skip_asr:
        return
    print("\n=== ASR (same wav, GPU {}) ===".format(args.asr_gpu))
    wav = _make_asr_wav()
    try:
        b5 = bench_asr(5, args.repeats, wav, args.asr_gpu)
        b1 = bench_asr(1, args.repeats, wav, args.asr_gpu)
        _summary("whisper beam=5 (旧默认量级)", b5)
        _summary("whisper beam=1 (新默认)", b1)
        if b5 and b1:
            print(
                f"ASR p50: beam5 {_pct(b5, 0.5):.0f} → beam1 {_pct(b1, 0.5):.0f} ms "
                f"({(1 - _pct(b1, 0.5) / _pct(b5, 0.5)) * 100:.0f}% faster)"
            )
    finally:
        wav.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
