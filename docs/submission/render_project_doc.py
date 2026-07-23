#!/usr/bin/env python3
"""DOC-01-B: render docs/submission/project-doc.md → A4 PDF via Playwright.

No network, no system package install. Reuses env Playwright Chromium + Noto CJK.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from markdown_it import MarkdownIt
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MD = Path(__file__).with_name("project-doc.md")
DEFAULT_CSS = Path(__file__).with_name("project-doc.css")
DEFAULT_PDF = REPO / "artifacts" / "submission" / "灵犀万象-项目说明-草案.pdf"
DEFAULT_HTML = Path(__file__).with_name("project-doc.html")

TODO_CELL_RE = re.compile(r"<td>【待用户填写】</td>")


def md_to_html_body(md_text: str) -> str:
    md = MarkdownIt("commonmark", {"breaks": False, "html": False}).enable("table")
    html = md.render(md_text)
    # Highlight explicit placeholder cells
    html = TODO_CELL_RE.sub('<td class="todo-cell">【待用户填写】</td>', html)
    # Wrap remaining placeholder phrases
    html = html.replace("【待用户填写】", '<span class="todo">【待用户填写】</span>')
    html = html.replace("组地址待填", '<span class="todo">组地址待填</span>')
    html = html.replace("（待填）", '<span class="todo">（待填）</span>')
    # Assign table classes by order / nearby heading context is fragile;
    # use column-count heuristics via sequential tagging.
    tables = list(re.finditer(r"<table>", html))
    class_by_index = {
        0: "meta",
        1: "tech",
        2: "metrics",
        3: "oss",
    }
    out = html
    # Replace from end so offsets stay valid if we rebuild sequentially
    parts: list[str] = []
    last = 0
    for i, m in enumerate(tables):
        parts.append(out[last : m.start()])
        cls = class_by_index.get(i)
        parts.append(f'<table class="{cls}">' if cls else "<table>")
        last = m.end()
    parts.append(out[last:])
    html = "".join(parts)
    # Mark appendix block
    html = html.replace(
        "<h2>附录 A｜答辩 FAQ（入围后；不挤占正文页）</h2>",
        '<div class="appendix"><h2>附录 A｜答辩 FAQ（入围后；不挤占正文页）</h2>',
    )
    if '<div class="appendix">' in html and not html.rstrip().endswith("</div>"):
        html = html.rstrip() + "\n</div>\n"
    # Checklist styling for 提交清单 section
    html = html.replace("<ul>\n<li>[ ] ", '<ul class="checklist">\n<li>')
    html = html.replace("<li>[ ] ", "<li>")
    return html


def build_document(md_path: Path, css_path: Path) -> str:
    md_text = md_path.read_text(encoding="utf-8")
    body = md_to_html_body(md_text)
    css = css_path.read_text(encoding="utf-8")
    banner = (
        '<div class="meta-banner">'
        "<strong>待用户填写（提交前必填）</strong>："
        "战队名、队长名、GitLab Hackathon 组地址。"
        "本文档为可更新草案，非正式最终提交。"
        "</div>"
    )
    footer = (
        '<p class="footer-note">'
        "待填项复核：战队名 / 队长名 / GitLab Hackathon 组地址 "
        "仍为占位，勿当作已填。"
        "</p>"
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <title>灵犀万象 — 项目说明文档（草案）</title>
  <style>
{css}
  </style>
</head>
<body>
{banner}
{body}
{footer}
</body>
</html>
"""


def render_pdf(html: str, html_out: Path, pdf_out: Path) -> None:
    html_out.parent.mkdir(parents=True, exist_ok=True)
    pdf_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(html, encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(html_out.resolve().as_uri(), wait_until="load")
        page.emulate_media(media="print")
        page.pdf(
            path=str(pdf_out),
            format="A4",
            print_background=True,
            margin={
                "top": "12mm",
                "right": "14mm",
                "bottom": "14mm",
                "left": "14mm",
            },
            prefer_css_page_size=True,
        )
        browser.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--css", type=Path, default=DEFAULT_CSS)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    args = parser.parse_args(argv)

    if not args.md.is_file():
        print(f"missing markdown: {args.md}", file=sys.stderr)
        return 2
    if not args.css.is_file():
        print(f"missing css: {args.css}", file=sys.stderr)
        return 2

    html = build_document(args.md, args.css)
    render_pdf(html, args.html, args.pdf)
    print(f"wrote {args.html}")
    print(f"wrote {args.pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
