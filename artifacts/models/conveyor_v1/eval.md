# conveyor_v1 YOLO11s-seg 评估报告

模型: `artifacts/models/conveyor_v1/best.pt`
训练集: `artifacts/dataset/conveyor_v2`（9:1 划分，seed=42）
留出集: `artifacts/dataset/conveyor_holdout`（部署视角 free-camera，未参与训练）

## 1. Val 集 mAP

| 类别 | mAP50 | mAP50-95 |
|------|-------|----------|
| padlock | 0.981 | 0.965 |
| foam_brick | 0.994 | 0.992 |
| **总体** | **0.987** | **0.978** |

## 2. 留出集检出率（conf≥0.4）

共 30 帧部署视角。
检出率 = 含该类的帧中被检出的比例。

| 类别 | YOLO | HSV 基线 | GT 帧数 |
|------|------|----------|---------|
| padlock | 100.0% | 0.0% | 4 |
| foam_brick | 100.0% | 0.0% | 29 |

### HSV 基线说明

HSV 使用 `rgbd.py` 的 `HSV_RANGES`，映射：
red_cube/red_cylinder→red，blue_cube→blue，cup→green，banana→yellow；
soup_can/marker 无颜色映射（预期失效）。

## 3. 推理延迟（RTX 3090）

- 均值: **9.17 ms/帧**（std 0.49，p50 9.03，p95 9.65，n=100）

## 4. 可视化

预览图: `artifacts/models/conveyor_v1/preview/`（6 张留出集预测）

## 5. 验收结论

- Val mAP50 ≥ 0.90: **通过** （实际 0.987）
- 留出集检出率 ≥ 90%: **通过**
- 延迟 < 30 ms/帧: **通过** （实际 9.17 ms）

### 总结

全部验收项通过，模型可进入 P4 部署接入。
