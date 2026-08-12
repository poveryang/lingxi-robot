"""概念演示 UI：预录视频分段播放 + 语音/文本指令。

不启 ManiSkill / 真机。用法：

  # 1. 放置视频并校对 configs/concept_demo.yaml 时间戳
  # 2. 启动
  uv run python scripts/run_concept_demo.py --port 7861

  # Mac 上
  ssh -L 7861:localhost:7861 [host]
  # 浏览器打开 http://localhost:7861
"""

from __future__ import annotations

import argparse
import atexit
from pathlib import Path

from lingxi.ui.concept_demo import (
    DEFAULT_CONFIG,
    build_concept_demo,
    concept_launch_kwargs,
)


def main() -> None:
    p = argparse.ArgumentParser(description="灵犀概念演示（预录视频）")
    p.add_argument("--port", type=int, default=7861)
    p.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="演示配置 YAML（视频路径与分段时间）",
    )
    p.add_argument(
        "--share",
        action="store_true",
        help="生成 HTTPS 临时链接（启用麦克风）",
    )
    args = p.parse_args()
    demo = build_concept_demo(config_path=args.config)

    def _close():
        # Blocks.unload 之外的兜底
        pass

    atexit.register(_close)
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        **concept_launch_kwargs(demo),
    )


if __name__ == "__main__":
    main()
