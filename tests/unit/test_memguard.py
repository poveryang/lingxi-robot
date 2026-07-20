"""内存看门狗单测：阈值触发、防刷屏、回落复位（纯逻辑，不起线程）。"""

from lingxi.memguard import MemoryGuard, rss_gb


class _Rec:
    def __init__(self):
        self.rows = []

    def log(self, source, kind, **fields):
        self.rows.append((source, kind, fields))


def _guard():
    rec, alerts = _Rec(), []
    g = MemoryGuard(logger=rec, on_alert=alerts.append, warn_gb=8, escalate_gb=24)
    return g, rec, alerts


def test_rss_reads_positive():
    assert rss_gb() > 0            # 自省当前进程，必然为正


def test_below_threshold_silent():
    g, rec, alerts = _guard()
    g._check(3.0)
    assert not alerts and not rec.rows


def test_warn_fires_once_then_quiet():
    g, rec, alerts = _guard()
    g._check(9.0)
    g._check(10.0)                 # 仍在 warn 档 → 不重复刷屏
    assert len(alerts) == 1
    assert rec.rows[0][1] == "warn"


def test_escalate_level():
    g, rec, alerts = _guard()
    g._check(30.0)
    assert rec.rows[0][1] == "escalate"
    assert "30.0GB" in alerts[0]


def test_recover_then_alert_again():
    g, rec, alerts = _guard()
    g._check(9.0)
    g._check(2.0)                  # 回落 → 复位
    g._check(9.5)                  # 再次越限 → 允许再报
    assert len(alerts) == 2


def test_peak_tracked():
    g, _, _ = _guard()
    for v in (2.0, 12.0, 5.0):
        g._check(v)
    assert g.peak_gb == 12.0
