"""启动灵犀 Gradio 演示界面：uv run python scripts/run_ui.py [--port 7861] [--share]

麦克风注意：浏览器仅在安全上下文（HTTPS 或 localhost）放行麦克风。经局域网 IP
明文 HTTP 访问会被浏览器拦掉录音。两种方式启用语音：
  1. SSH 端口转发后走 localhost（推荐，低延迟）：
     ssh -L 7861:localhost:7861 <server>   然后浏览器开 http://localhost:7861
  2. --share：Gradio 生成 HTTPS 临时链接（走 gradio 中转，延迟略高，需外网）
文本输入不受此限制，任何访问方式都可用。
"""

import argparse
import atexit

from lingxi.agent.local_llm import get_local_llm_service
from lingxi.ui.app import build_app, launch_kwargs

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7861)
    # OVD-01-A 演示配置：GUEST_LAYOUT=(-0.02,0.18) + seed=33（见 docs/archive/2026-07-28/ovd-spike.md）
    p.add_argument("--seed", type=int, default=33)
    p.add_argument("--share", action="store_true", help="生成 HTTPS 临时链接（启用麦克风）")
    args = p.parse_args()
    demo = build_app(seed=args.seed)
    atexit.register(lambda: get_local_llm_service().shutdown())
    try:
        demo.launch(
            server_name="0.0.0.0", server_port=args.port,
            share=args.share, **launch_kwargs())
    finally:
        get_local_llm_service().shutdown()
