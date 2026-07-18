# desk_v1 YOLO11s-seg 评估报告

模型: `/data/yjunj/lingxi-robot/artifacts/models/desk_v1/best.pt`
训练集: `/data/yjunj/lingxi-robot/artifacts/dataset/desk_v1`（9:1 划分，seed=42）
留出集: `/data/yjunj/lingxi-robot/artifacts/dataset/desk_holdout`（部署视角 free-camera，未参与训练）

## 1. Val 集 mAP

| 类别 | mAP50 | mAP50-95 |
|------|-------|----------|
| red_cube | 0.995 | 0.944 |
| blue_cube | 0.995 | 0.974 |
| red_cylinder | 0.995 | 0.963 |
| cup | 0.995 | 0.987 |
| banana | 0.994 | 0.960 |
| soup_can | 0.995 | 0.984 |
| marker | 0.983 | 0.895 |
| **总体** | **0.993** | **0.958** |

## 2. 留出集检出率（conf≥0.4）

共 30 帧部署视角。
检出率 = 含该类的帧中被检出的比例。

| 类别 | YOLO | HSV 基线 | GT 帧数 |
|------|------|----------|---------|
| red_cube | 93.1% | 100.0% | 29 |
| blue_cube | 100.0% | 100.0% | 29 |
| red_cylinder | 96.4% | 100.0% | 28 |
| cup | 100.0% | 4.2% | 24 |
| banana | 100.0% | 100.0% | 28 |
| soup_can | 100.0% | 0.0% | 30 |
| marker | 100.0% | 0.0% | 28 |

### HSV 基线说明

HSV 使用 `rgbd.py` 的 `HSV_RANGES`，映射：
red_cube/red_cylinder→red，blue_cube→blue，cup→green，banana→yellow；
soup_can/marker 无颜色映射（预期失效）。

## 3. 推理延迟（RTX 3090）

- 均值: **8.98 ms/帧**（std 0.19，p50 8.94，p95 9.06，n=100）

## 4. 可视化

预览图: `artifacts/models/desk_v1/preview/`（6 张留出集预测）

## 5. 验收结论

- Val mAP50 ≥ 0.90: **通过** （实际 0.993）
- 留出集（除 marker）检出率 ≥ 90%: **通过**
- marker（挑战件）检出率: 100.0%（如实报告）
- 延迟 < 30 ms/帧: **通过** （实际 8.98 ms）

### 总结

全部验收项通过，模型可进入 P4 部署接入。
