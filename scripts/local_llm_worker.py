#!/usr/bin/env python3
"""LOCAL-LLM-02 isolated Qwen2.5 JSONL worker (stdin/stdout).

Runs in the Transformers venv under CUDA_VISIBLE_DEVICES already set by the
parent. Never opens TCP/HTTP ports. Never loads ManiSkill / .env keys.
Protocol (one JSON object per line):

  parent -> worker:
    {"type":"generate","id":"...","messages":[...],"max_new_tokens":256,"temperature":0.0}
    {"type":"shutdown"}

  worker -> parent:
    {"type":"ready","pid":N,"gpu_visible":"...","model_path":"..."}
    {"type":"result","id":"...","ok":true,"content":"...","ttft_ms":..,"latency_ms":..}
    {"type":"result","id":"...","ok":false,"error":"...","latency_ms":..}
    {"type":"fatal","error":"..."}
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from threading import Thread
from typing import Any


def _emit(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _load_model(model_path: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in local LLM worker")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), local_files_only=True, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.eval()
    torch.cuda.synchronize()
    return tokenizer, model


def _generate(tokenizer, model, messages: list[dict], max_new_tokens: int,
              temperature: float) -> dict[str, Any]:
    import torch
    from transformers import TextIteratorStreamer

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    do_sample = float(temperature) > 0.0
    gen_kwargs: dict[str, Any] = dict(
        **inputs,
        max_new_tokens=int(max_new_tokens),
        do_sample=do_sample,
        streamer=streamer,
    )
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)

    t0 = time.perf_counter()
    ttft_ms = None
    chunks: list[str] = []
    thread = Thread(target=model.generate, kwargs=gen_kwargs, daemon=True)
    thread.start()
    for i, chunk in enumerate(streamer):
        if i == 0:
            ttft_ms = int((time.perf_counter() - t0) * 1000)
        chunks.append(chunk)
    thread.join()
    torch.cuda.synchronize()
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "content": "".join(chunks).strip(),
        "ttft_ms": ttft_ms,
        "latency_ms": latency_ms,
    }


def main() -> int:
    model_path = Path(
        os.environ.get(
            "LINGXI_LOCAL_LLM_MODEL",
            "/data/yjunj/archived/models/Qwen2.5-7B-Instruct",
        )
    )
    if not model_path.is_dir():
        _emit({"type": "fatal", "error": f"model_path_missing:{model_path}"})
        return 2

    try:
        tokenizer, model = _load_model(model_path)
    except Exception as exc:  # noqa: BLE001
        _emit({
            "type": "fatal",
            "error": f"load_failed:{exc}",
            "traceback": traceback.format_exc()[-2000:],
        })
        return 3

    _emit({
        "type": "ready",
        "pid": os.getpid(),
        "gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "model_path": str(model_path),
    })

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _emit({"type": "fatal", "error": f"bad_request_json:{exc}"})
            continue

        rtype = req.get("type")
        if rtype == "shutdown":
            return 0
        if rtype != "generate":
            _emit({
                "type": "result",
                "id": req.get("id"),
                "ok": False,
                "error": f"unknown_type:{rtype}",
                "latency_ms": 0,
            })
            continue

        rid = req.get("id")
        messages = req.get("messages") or []
        max_new_tokens = int(req.get("max_new_tokens") or 256)
        temperature = float(req.get("temperature") or 0.0)
        t0 = time.perf_counter()
        try:
            out = _generate(tokenizer, model, messages, max_new_tokens, temperature)
            _emit({
                "type": "result",
                "id": rid,
                "ok": True,
                "content": out["content"],
                "ttft_ms": out["ttft_ms"],
                "latency_ms": out["latency_ms"],
            })
        except Exception as exc:  # noqa: BLE001
            _emit({
                "type": "result",
                "id": rid,
                "ok": False,
                "error": f"generate_failed:{exc}",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "traceback": traceback.format_exc()[-2000:],
            })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
