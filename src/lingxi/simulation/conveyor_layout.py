"""流水线布局参数（CONV-01）：几何/队列可切换；相机 pose/FOV 不在此冻结。

- v1：挂锁+泡棉 各 3，皮带约 2.9m，盒内半宽 0.12（既有演示/测试）
- v2：挂锁+夹钳 各 5，皮带约 3.5m，盒内半宽 0.16（VIS 已选规模；相机另待新图确认）
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConveyorLayout:
    name: str
    # (object_id_prefix without index, ycb_id, n)
    classes: tuple[tuple[str, str, int], ...]
    belt_y_range: tuple[float, float]
    bin_inner_half: float
    bin_wall_half_h: float = 0.045
    queue_gap: float = 0.16
    belt_x_center: float = 0.05
    belt_x_half: float = 0.20
    belt_top_z: float = 0.02
    station_y: float = 0.0
    lateral_scatter: float = 0.04
    park_pos: tuple[float, float, float] = (3.0, 3.0, 0.05)
    bin_z: float = 0.0
    bin_layout: tuple[tuple[str, tuple[float, float]], ...] = (
        ("defect_bin_01", (-0.28, -0.48)),
        ("good_bin_01", (-0.28, 0.48)),
    )

    @property
    def spawn_y(self) -> float:
        return self.belt_y_range[0] + 0.10

    @property
    def exit_y(self) -> float:
        return self.belt_y_range[1] - 0.10

    @property
    def belt_length(self) -> float:
        return float(self.belt_y_range[1] - self.belt_y_range[0])

    def part_ycb(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for prefix, ycb, n in self.classes:
            for i in range(1, n + 1):
                out[f"part_{prefix}_{i:02d}"] = ycb
        return out

    def spawn_order(self) -> list[str]:
        """交错入料：按类轮转，避免同类扎堆。"""
        buckets: list[list[str]] = []
        for prefix, _ycb, n in self.classes:
            buckets.append([f"part_{prefix}_{i:02d}" for i in range(1, n + 1)])
        order: list[str] = []
        remaining = True
        idx = 0
        while remaining:
            remaining = False
            for b in buckets:
                if idx < len(b):
                    order.append(b[idx])
                    remaining = True
            idx += 1
        return order

    def closed_class_names(self) -> list[str]:
        return [prefix for prefix, _ycb, _n in self.classes]


# 既有产线（泡棉主演示）
LAYOUT_V1 = ConveyorLayout(
    name="v1",
    classes=(
        ("padlock", "038_padlock", 3),
        ("foam_brick", "061_foam_brick", 3),
    ),
    belt_y_range=(-1.45, 1.45),
    bin_inner_half=0.12,
)

# VIS 已选规模：10 件 / ~3.5m / 0.16 盒；相机不在此固化
LAYOUT_V2 = ConveyorLayout(
    name="v2",
    classes=(
        ("padlock", "038_padlock", 5),
        ("clamp", "050_medium_clamp", 5),
    ),
    belt_y_range=(-1.75, 1.75),
    bin_inner_half=0.16,
    bin_z=0.01,
    bin_layout=(
        ("defect_bin_01", (-0.34, -0.26)),
        ("good_bin_01", (-0.34, 0.62)),
    ),
)

LAYOUTS: dict[str, ConveyorLayout] = {
    "v1": LAYOUT_V1,
    "v2": LAYOUT_V2,
}


def get_layout(name: str | ConveyorLayout | None = None) -> ConveyorLayout:
    if isinstance(name, ConveyorLayout):
        return name
    key = name or "v1"
    if key not in LAYOUTS:
        raise KeyError(f"unknown conveyor layout {key!r}; choose from {sorted(LAYOUTS)}")
    return LAYOUTS[key]


def bin_release_grid(inner_half: float, n: int = 5) -> list[tuple[float, float]]:
    """盒内释放点网格（相对盒心）。inner=0.16 时外圈约 ±0.10，可容纳约 5 件。"""
    if inner_half >= 0.15:
        return [
            (0.0, 0.0),
            (0.06, 0.06), (-0.06, -0.06), (0.06, -0.06), (-0.06, 0.06),
            (0.10, 0.0), (-0.10, 0.0), (0.0, 0.10), (0.0, -0.10),
            (0.08, 0.08), (-0.08, 0.08), (0.08, -0.08), (-0.08, -0.08),
        ][: max(n + 4, 9)]
    if inner_half >= 0.10:
        return [
            (0.0, 0.0),
            (0.05, 0.05), (-0.05, -0.05), (0.05, -0.05), (-0.05, 0.05),
            (0.07, 0.0), (-0.07, 0.0), (0.0, 0.07), (0.0, -0.07),
        ]
    return [
        (0.0, 0.0), (0.035, 0.035), (-0.035, -0.035),
        (0.035, -0.035), (-0.035, 0.035),
    ]
