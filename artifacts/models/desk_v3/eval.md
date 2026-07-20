# desk_v3 YOLO11s-seg 评估报告

模型: `artifacts/models/desk_v3/best.pt`
训练集: `artifacts/dataset/desk_v3`（9:1 划分，seed=42）
留出集: `artifacts/dataset/desk_holdout_v3`（部署视角 free-camera，未参与训练）

## 1. Val 集 mAP

| 类别 | mAP50 | mAP50-95 |
|------|-------|----------|
| gelatin_box | 0.995 | 0.949 |
| banana | 0.990 | 0.936 |
| apple | 0.995 | 0.992 |
| cup | 0.995 | 0.962 |
| baseball | 0.995 | 0.963 |
| **总体** | **0.994** | **0.960** |

## 2. 留出集检出率（conf≥0.4）

共 30 帧部署视角。
检出率 = 含该类的帧中被检出的比例。

| 类别 | YOLO | HSV 基线 | GT 帧数 |
|------|------|----------|---------|
| gelatin_box | 100.0% | 0.0% | 28 |
| banana | 100.0% | 100.0% | 26 |
| apple | 100.0% | 100.0% | 30 |
| cup | 100.0% | 0.0% | 28 |
| baseball | 100.0% | 0.0% | 29 |

### HSV 基线说明

HSV 使用 `rgbd.py` 的 `HSV_RANGES`，映射：
red_cube/red_cylinder→red，blue_cube→blue，cup→green，banana→yellow；
soup_can/marker 无颜色映射（预期失效）。

## 3. 推理延迟（RTX 3090）

- 均值: **9.28 ms/帧**（std 0.28，p50 9.24，p95 9.66，n=100）

## 4. 可视化

预览图: `artifacts/models/desk_v3/preview/`（6 张留出集预测）

## 5. 验收结论

- Val mAP50 ≥ 0.90: **通过** （实际 0.994）
- 留出集检出率 ≥ 90%: **通过**
- 延迟 < 30 ms/帧: **通过** （实际 9.28 ms）

### 总结

全部验收项通过，模型可进入 P4 部署接入。
