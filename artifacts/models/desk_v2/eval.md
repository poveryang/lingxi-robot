# desk_v2 YOLO11s-seg 评估报告

模型: `artifacts/models/desk_v2/best.pt`  
训练集: `artifacts/dataset/desk_v2`（800 帧，5 类）  
训练: 40 epochs

## Val（80 张）

| 类 | Box mAP50 | Mask mAP50 |
|----|-----------|------------|
| gelatin_box | 0.995 | 0.995 |
| banana | 0.995 | 0.995 |
| apple | 0.995 | 0.995 |
| rubiks | 0.995 | 0.995 |
| cup | 0.995 | 0.995 |
| **all** | **0.995** | **0.995** |

推理约 1.9 ms/帧（3090）。

## 备注

- 客座棒球未入闭集（O1 低置信/纠错演示用）
- 旧 desk_v1 与本类表不兼容，仅留档
