#!/usr/bin/env python
"""VIDEO-01 real-browser probe server.

Runs the production Blocks/UI and appends one JSON record per completed Timer callback.
The browser and complete-download drivers remain external so their wall clocks are
independent from the server process.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

from lingxi.ui import app as ui_app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--tick-log", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.tick_log.parent.mkdir(parents=True, exist_ok=True)

    original_tick = ui_app.LingxiApp.tick
    log_lock = threading.Lock()

    def measured_tick(self):
        started = time.time()
        result = original_tick(self)
        record = {
            "started": started,
            "finished": time.time(),
            "scene": self.spec.key,
            "generation": self._scene_gen,
            "thread": threading.get_ident(),
        }
        with log_lock, args.tick_log.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        return result

    ui_app.LingxiApp.tick = measured_tick
    ui_app.build_app(seed=args.seed).launch(
        server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
