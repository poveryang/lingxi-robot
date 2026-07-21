# conveyor_hw_v2 YOLO11s-seg 评估报告

模型: `artifacts/models/conveyor_hw_v2/best.pt`
训练集: `artifacts/dataset/conveyor_hw_v2_train`（9:1 划分，seed=42）
留出集: `artifacts/dataset/conveyor_hw_v2_holdout`（部署视角 free-camera，未参与训练）

## 1. Val 集 mAP

| 类别 | mAP50 | mAP50-95 |
|------|-------|----------|
| padlock | 0.995 | 0.967 |
| clamp | 0.991 | 0.970 |
| **总体** | **0.993** | **0.969** |

## 2. 留出集检出率（conf≥0.4）

共 120 帧部署视角。
检出率 = 含该类的帧中被检出的比例。

| 类别 | YOLO | HSV 基线 | GT 帧数 |
|------|------|----------|---------|
| padlock | 100.0% | 0.0% | 89 |
| clamp | 100.0% | 0.0% | 96 |

### HSV 基线说明

HSV 使用 `rgbd.py` 的 `HSV_RANGES`，映射：
red_cube/red_cylinder→red，blue_cube→blue，cup→green，banana→yellow；
soup_can/marker 无颜色映射（预期失效）。

## 3. 推理延迟（RTX 3090）

- 均值: **11.14 ms/帧**（std 0.57，p50 10.92，p95 12.26，n=100）

## 4. 可视化

预览图: `artifacts/models/conveyor_hw_v2/preview/`（6 张留出集预测）

## 5. 验收结论

- Val mAP50 ≥ 0.90: **通过** （实际 0.993）
- 留出集检出率 ≥ 90%: **通过**
- 延迟 < 30 ms/帧: **通过** （实际 11.14 ms）

### 总结

全部验收项通过，模型可进入 P4 部署接入。
