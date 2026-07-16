#!/usr/bin/env python
"""启动灵犀 Gradio 演示界面：uv run python scripts/run_ui.py [--port 7860]"""

import argparse

from lingxi.ui.app import build_app

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    build_app(seed=args.seed).launch(server_name="0.0.0.0", server_port=args.port)
