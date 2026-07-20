"""内存看门狗：进程 RSS 越过阈值就告警（无依赖，读 /proc 自省）。

动机（2026-07-20）：帧缓冲无界增长曾以 3.6GB/分钟撑到 128GB，两次触发内核
OOM Killer 打崩整机（07-19、07-20）——泄漏本身已修（见 session.capture_frame），
但演示期间再崩一次就是灾难。此看门狗是烟雾报警器：**只观测、不干预**，
超阈值写 JSONL 日志并回调（UI 借此在对话里播报），让问题在拖垮整机前先被看见。

阈值取 8GB：常态 2~3GB（仿真+YOLO+Whisper），8GB 意味着已明显异常但离
125GB 物理上限还有充足处置时间。
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

WARN_GB = 8.0        # 首次告警阈值
ESCALATE_GB = 24.0   # 升级告警（距离拖垮整机已不远）
POLL_SEC = 20.0


def rss_gb() -> float:
    """当前进程常驻内存（GB）。读 /proc/self/statm，无第三方依赖。"""
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return pages * 4096 / 1024 ** 3          # Linux 页大小 4KB
    except Exception:  # noqa: BLE001 - 看门狗自身绝不能抛
        return 0.0


class MemoryGuard:
    """后台线程周期采样 RSS；跨过阈值时告警一次（回落后可再次告警）。"""

    def __init__(self, logger=None, on_alert: Optional[Callable[[str], None]] = None,
                 warn_gb: float = WARN_GB, escalate_gb: float = ESCALATE_GB,
                 poll_sec: float = POLL_SEC):
        self.logger = logger
        self.on_alert = on_alert
        self.warn_gb = warn_gb
        self.escalate_gb = escalate_gb
        self.poll_sec = poll_sec
        self.peak_gb = 0.0
        self._fired: set[str] = set()            # 已告警级别，防刷屏
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "MemoryGuard":
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.wait(self.poll_sec):
            try:
                self._check(rss_gb())
            except Exception:  # noqa: BLE001 - 看门狗绝不能拖垮主程序
                pass

    def _check(self, gb: float):
        self.peak_gb = max(self.peak_gb, gb)
        for level, limit in (("escalate", self.escalate_gb), ("warn", self.warn_gb)):
            if gb >= limit:
                if level not in self._fired:
                    self._fired.add(level)
                    self._alert(level, gb, limit)
                return
        self._fired.clear()   # 回落到阈值下 → 允许下次再报

    def _alert(self, level: str, gb: float, limit: float):
        msg = (f"内存告警：当前进程占用 {gb:.1f}GB（阈值 {limit:.0f}GB）。"
               f"疑似泄漏，请检查后台任务或重启服务。")
        if self.logger:
            self.logger.log("memguard", level, rss_gb=round(gb, 2),
                            threshold_gb=limit, peak_gb=round(self.peak_gb, 2))
        if self.on_alert:
            self.on_alert(msg)
