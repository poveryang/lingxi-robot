#!/usr/bin/env python3
"""UI-TEXT-INPUT-01：真实浏览器验证文本框可点可选可提交（不依赖麦克风硬件）。"""

from __future__ import annotations

import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("artifacts/logs/ui-text-input-01")
URL = "http://127.0.0.1:7861/"
SEL = '#compose-box input, #compose-box textarea'


def _diag(page) -> dict:
    return page.evaluate(
        """() => {
      const half = document.getElementById('compose-input-half');
      const box = document.getElementById('compose-box');
      const mic = document.getElementById('mic-audio');
      const input = box && box.querySelector('input, textarea');
      if (!half || !box || !input) return {ok: false};
      const hr = half.getBoundingClientRect();
      const ir = input.getBoundingClientRect();
      const mr = mic.getBoundingClientRect();
      const cx = hr.left + Math.min(hr.width * 0.55, 120);
      const cy = hr.top + hr.height / 2;
      const hit = document.elementFromPoint(cx, cy);
      return {
        ok: true,
        half: {w: hr.width, h: hr.height, y: hr.y},
        mic: {w: mr.width, h: mr.height, y: mr.y, x: mr.x},
        input: {
          disabled: input.disabled,
          readOnly: input.readOnly,
          value: input.value,
          w: ir.width, h: ir.height, y: ir.y, x: ir.x,
          pe: getComputedStyle(input).pointerEvents,
        },
        sameRow: Math.abs(ir.y - mr.y) < 8 && ir.x >= mr.right - 2,
        clippedBelow: ir.top >= hr.bottom - 1,
        hit: hit && {
          tag: hit.tagName,
          id: hit.id,
          testid: hit.getAttribute('data-testid'),
          isInput: hit === input || hit.tagName === 'INPUT' || hit.tagName === 'TEXTAREA',
        },
        clickPoint: {x: cx, y: cy},
      };
    }"""
    )


def _type_at_visible_half(page, text: str) -> dict:
    """用可视半区坐标点击（不直接 locator 到被裁切节点），再键盘输入。"""
    d = _diag(page)
    if not d.get("ok"):
        return {"ok": False, "diag": d}
    page.mouse.click(d["clickPoint"]["x"], d["clickPoint"]["y"])
    page.keyboard.type(text, delay=35)
    page.wait_for_timeout(200)
    value = page.input_value(SEL)
    return {
        "ok": value == text,
        "value": value,
        "expected": text,
        "diag": _diag(page),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"url": URL, "steps": {}}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.goto(URL, wait_until="load", timeout=60000)
        page.wait_for_selector(SEL, timeout=60000)
        page.wait_for_timeout(2500)
        page.locator("#compose-row").scroll_into_view_if_needed()
        page.wait_for_timeout(400)

        before = _diag(page)
        report["steps"]["default_layout"] = before
        page.locator("#compose-row").screenshot(path=str(OUT / "after_compose_row.png"))

        typed = _type_at_visible_half(page, "键盘输入检查")
        report["steps"]["default_type"] = typed

        submitted = {"ok": False}
        if typed.get("ok"):
            page.keyboard.press("Enter")
            # 等待输入清空或对话区出现用户消息（LLM 可慢/可失败）
            deadline = time.time() + 20
            while time.time() < deadline:
                val = page.input_value(SEL)
                hist = page.evaluate(
                    """() => {
                  const root = document.getElementById('chat-log');
                  return root ? root.innerText.slice(0, 500) : '';
                    }"""
                )
                if val == "" or "键盘输入检查" in hist:
                    submitted = {
                        "ok": True,
                        "cleared": val == "",
                        "hist_has_text": "键盘输入检查" in hist,
                        "hist_snip": hist[:200],
                    }
                    break
                page.wait_for_timeout(400)
            else:
                submitted = {
                    "ok": False,
                    "value": page.input_value(SEL),
                    "hist_snip": page.evaluate(
                        "() => (document.getElementById('chat-log')||{}).innerText?.slice(0,200)"
                    ),
                }
        report["steps"]["default_enter"] = submitted

        # 语音图标：点 record → 再点 stop → 再键入（不申请真实麦克风流亦可观察 DOM）
        voice = {}
        btn = page.evaluate(
            """() => {
              const b = document.querySelector('#mic-audio .record-button');
              if (!b) return null;
              const r = b.getBoundingClientRect();
              return {x: r.x + r.width/2, y: r.y + r.height/2, w: r.width, h: r.height};
            }"""
        )
        if btn and btn["w"] > 0:
            page.mouse.click(btn["x"], btn["y"])
            page.wait_for_timeout(1200)
            voice["after_mic"] = _diag(page)
            voice["recording"] = page.evaluate(
                "() => ({body: document.body.classList.contains('lingxi-voice-mode'),"
                " hasStop: !!document.querySelector('#mic-audio .stop-button')})"
            )
            page.locator(SEL).fill("")
            voice["type_while_voice"] = _type_at_visible_half(page, "voice态")
            stop = page.evaluate(
                """() => {
                  const b = document.querySelector('#mic-audio .stop-button')
                    || document.querySelector('#mic-audio .record-button');
                  const r = b.getBoundingClientRect();
                  return {x: r.x + r.width/2, y: r.y + r.height/2};
                }"""
            )
            page.mouse.click(stop["x"], stop["y"])
            page.wait_for_timeout(1000)
            page.locator(SEL).fill("")
            voice["type_after_stop"] = _type_at_visible_half(page, "停止后键入")
            page.locator("#compose-row").screenshot(
                path=str(OUT / "after_voice_cycle.png")
            )
        else:
            voice["error"] = "record-button missing/invisible"
        report["steps"]["voice_cycle"] = voice

        report["pass"] = bool(
            before.get("sameRow")
            and before.get("hit", {}).get("isInput")
            and not before.get("clippedBelow")
            and typed.get("ok")
            and submitted.get("ok")
            and voice.get("type_while_voice", {}).get("ok")
            and voice.get("type_after_stop", {}).get("ok")
        )
        (OUT / "browser_validate.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        browser.close()
    print(json.dumps({"pass": report["pass"], "out": str(OUT / "browser_validate.json")},
                     ensure_ascii=False))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
