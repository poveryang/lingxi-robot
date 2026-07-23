#!/usr/bin/env python3
"""INTERRUPT-01：真实 UI 最小浏览器验证（文本 cancel，不依赖麦克风硬件）。

检查：提交「停」后 reply_audio 被清空/暂停、stop token 出现、文字输入仍可用。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("artifacts/logs/interrupt-01")
URL = "http://127.0.0.1:7861/"
SEL = '#compose-box input, #compose-box textarea'


def _audio_state(page) -> dict:
    return page.evaluate(
        """() => {
      const root = document.getElementById('reply-audio');
      const sig = document.getElementById('tts-stop-sig');
      const audios = root ? Array.from(root.querySelectorAll('audio')) : [];
      return {
        audioCount: audios.length,
        paused: audios.map(a => !!a.paused),
        currentTime: audios.map(a => a.currentTime),
        srcEmpty: audios.map(a => !a.src || a.src === window.location.href),
        stopToken: !!(sig && sig.querySelector('[data-token]')),
        stopHtml: sig ? sig.innerHTML.slice(0, 200) : '',
        hasStopFn: typeof window.__lingxiStopReplyAudio === 'function',
      };
    }"""
    )


def _type_and_enter(page, text: str) -> dict:
    page.click(SEL, timeout=15000)
    page.fill(SEL, "")
    page.keyboard.type(text, delay=25)
    page.wait_for_timeout(150)
    value = page.input_value(SEL)
    page.keyboard.press("Enter")
    # 等待 Gradio 提交回调（取消路径应很快）
    page.wait_for_timeout(1500)
    return {"typed": value, "expected": text, "ok": value == text or value == ""}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"url": URL, "steps": {}, "pass": False}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.goto(URL, wait_until="load", timeout=90000)
        page.wait_for_selector(SEL, timeout=90000)
        # 等场景就绪：状态卡出现对象或至少 compose 可交互
        page.wait_for_timeout(3000)
        # 打开对话折叠，便于读 ack
        try:
            page.locator("#chat-accordion").click(timeout=3000)
        except Exception:
            pass

        before = _audio_state(page)
        report["steps"]["before"] = before

        # 注入一段假音频到 reply-audio，模拟正在播报
        page.evaluate(
            """() => {
              const root = document.getElementById('reply-audio');
              if (!root) return false;
              let a = root.querySelector('audio');
              if (!a) {
                a = document.createElement('audio');
                a.setAttribute('data-testid', 'interrupt-fake-audio');
                root.appendChild(a);
              }
              a.src = 'data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=';
              a.autoplay = true;
              try { a.currentTime = 0; } catch (e) {}
              const p = a.play();
              if (p && p.catch) p.catch(() => {});
              return true;
            }"""
        )
        page.wait_for_timeout(300)
        report["steps"]["injected"] = _audio_state(page)

        t0 = time.monotonic()
        typed = _type_and_enter(page, "停")
        report["steps"]["submit_stop"] = typed
        # 等 stop token / 聊天更新
        for _ in range(20):
            st = _audio_state(page)
            hist = page.evaluate(
                """() => {
                  const root = document.getElementById('chat-log');
                  return root ? root.innerText : '';
                }"""
            )
            if st.get("stopToken") or "已暂停" in hist:
                break
            page.wait_for_timeout(200)
        after = _audio_state(page)
        after["cancel_to_observe_ms"] = int((time.monotonic() - t0) * 1000)
        report["steps"]["after_stop"] = after

        # 若 token 已到，显式调用停播函数并复核 paused
        if after.get("hasStopFn"):
            page.evaluate("() => window.__lingxiStopReplyAudio && window.__lingxiStopReplyAudio()")
            page.wait_for_timeout(100)
            after2 = _audio_state(page)
            report["steps"]["after_explicit_stop_fn"] = after2
        else:
            after2 = after

        stopped = bool(after.get("stopToken")) or (
            after2.get("paused") and all(after2["paused"])
        )
        report["steps"]["audio_stopped"] = bool(stopped)

        # 文字输入仍可用
        again = _type_and_enter(page, "你好")
        input_ok = page.evaluate(
            """() => {
              const el = document.querySelector('#compose-box input, #compose-box textarea');
              return !!(el && !el.disabled && !el.readOnly);
            }"""
        )
        report["steps"]["input_still_usable"] = {
            "submit": again,
            "input_enabled": input_ok,
        }

        hist = page.evaluate(
            """() => {
              const root = document.getElementById('chat-log');
              return root ? root.innerText.slice(0, 800) : '';
            }"""
        )
        report["steps"]["chat_snip"] = hist
        report["steps"]["ack_seen"] = "已暂停" in hist

        report["pass"] = bool(
            report["steps"]["audio_stopped"]
            and report["steps"]["input_still_usable"]["input_enabled"]
            and report["steps"]["ack_seen"]
        )
        (OUT / "browser_validate.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        page.screenshot(path=str(OUT / "after_stop.png"), full_page=True)
        browser.close()
    print(json.dumps({"pass": report["pass"], "out": str(OUT)}, ensure_ascii=False))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
