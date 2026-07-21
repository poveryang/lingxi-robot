# 视觉候选评审 v3（VIS-01）修正轮

- 基线 commit：`b6016c4`；固定 seed=`42`；GPU=`1`
- 真实 ManiSkill/Sapien；参数仅 `artifacts/logs/vis-01/candidates_r2.json` + 临时脚本注入，**未改生产源码/默认常量**，**未改** `docs/handoff.md`
- 首轮归档：`artifacts/images/visual-review-v3/round1/` + `artifacts/logs/vis-01/round1/`
- Detector 对比：Ultralytics letterbox → **imgsz=640**（scale=min(640/h, 640/w)）

## 首轮核验失败（保留证据，未静默覆盖）

1. **桌面 A** `desk_A_plate_left_drill_right`：盘径≈0.26m 与 left_bin 同 X 交叠；AABB 报 visible 但 `mean_depth=2.281m`，contact 盘几乎不可辨 → **淘汰**。证据：`round1/desk__desk_A_plate_left_drill_right__front.png`
2. **流水线 front**：首轮 pose 几乎拍全 3.5m，零件源像素 15–26px → **淘汰对照**。证据：`round1/conv_A_near_fov28__front640__front.png`
3. **错误推荐**：far B「全收入」+ 源图 960 更大像素；未按 imgsz=640 letterbox → **撤回**
4. **far B render**：零件缩点，仅淘汰对照

## 本轮修正失败（原样记录，未静默换 seed 重跑）

| 标签 | 原因 |
|------|------|
| `desk_A2` | settle 后 plate 从 [0.10,-0.12] 漂到 [-0.066,-0.047]；目检盘/电钻过近 → **failed_visual** |
| `desk_C` | plate 飞出桌面 xyz≈[5.47,-8.27,-0.91] → **failed_physics** |
| `desk_A3` | banana/plate 过近引发连锁飞出 → **failed_physics** |
| `desk_D` | drill 与 right_bin 交叠飞出 z≈-0.89 → **failed_physics** |
| `render_E/F` | 目检仍偏远/机器人裁切；不作主推（保留图） |

## 桌面可选候选（≥2）

### `desk__desk_B_plate_center_drill_left` · **candidate（主推）**
- 说明：盘偏中承台、电钻左前；中央走廊开
- 物体 XY：`{"plate_01": [0.06, 0.06], "drill_01": [-0.1, -0.14], "gelatin_box_01": [0.16, -0.12], "banana_01": [-0.16, 0.1], "apple_01": [0.14, 0.16], "rubiks_01": [-0.18, -0.2]}`
- 盒：`{"left_bin_01": [-0.02, -0.3], "right_bin_01": [-0.02, 0.3]}`
- render：eye=[0.95, -0.7, 0.78] look_at=[-0.05, 0.0, 0.06] FOV=1.2083 (960×720) 耗时 0.0022s
- front：eye=[0.55, 0.0, 0.72] look_at=[-0.05, 0.0, 0.05] FOV=1.2566 (640×480) 耗时 0.0013s
- settle plate={'xyz': [0.06, 0.0614, 0.0147], 'quat_wxyz': [1.0, 0.0001, 0.0, -0.0054], 'z_ok_table': True}；drill={'xyz': [-0.1052, -0.1296, 0.0298], 'quat_wxyz': [1.0, 0.0001, -0.0, 0.0012], 'z_ok_table': True}
- 分离：{'ok': True, 'center_px_dist': 85.3, 'world_xy_dist_m': 0.253, 'plate_credible': True, 'drill_credible': True}
- plate depth_roi={'ok': True, 'median_depth_m': 0.852, 'valid_frac_near_band': 1.0, 'n_valid': 10788}；det_px=115.7×92.6
- drill depth_roi={'ok': True, 'median_depth_m': 0.938, 'valid_frac_near_band': 1.0, 'n_valid': 4588}；det_px=74.6×61.7
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/desk__desk_B_plate_center_drill_left__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/desk__desk_B_plate_center_drill_left__front.png`

### `desk__desk_B2_yflip_plate_drill` · **candidate（备选）**
- 说明：B 的 Y 轴镜像（成对距离同 B）；盘中右前、电钻左后
- 物体 XY：`{"plate_01": [0.06, -0.06], "drill_01": [-0.1, 0.14], "gelatin_box_01": [0.16, 0.12], "banana_01": [-0.16, -0.1], "apple_01": [0.14, -0.16], "rubiks_01": [-0.18, 0.2]}`
- settle plate={'xyz': [0.0598, -0.0595, 0.0147], 'quat_wxyz': [1.0, -0.0001, -0.0, 0.0], 'z_ok_table': True}；drill={'xyz': [-0.1026, 0.1279, 0.0298], 'quat_wxyz': [0.9992, -0.0, 0.0, -0.0396], 'z_ok_table': True}（漂移 <2cm）
- 分离：{'ok': True, 'center_px_dist': 83.8, 'world_xy_dist_m': 0.248, 'plate_credible': True, 'drill_credible': True}
- plate det_px=115.6×91.6；credible=True
- drill det_px=73.5×65.5；credible=True
- 耗时 render 0.0026s / front 0.0011s
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/desk__desk_B2_yflip_plate_drill__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/desk__desk_B2_yflip_plate_drill__front.png`
- 注：自动化门禁曾因 centers_px=83.8<100 拒收；与已接受的 B(85.3) 同量级，**目检通过后升为 candidate**（非换 seed 重跑）

## 流水线 — front（工作区近景，非全线）

### `front_high_near` · **candidate（主推）**
- eye=[0.62, -0.18, 0.52] look_at=[0.02, 0.05, 0.04] FOV=0.9817 (640×480)
- 耗时 0.0011s；letterbox `{'imgsz': 640, 'source_wh': [640, 480], 'scale': 1.0}`
- 零件源像素宽 [49.4, 76.7]；**detector@640 宽 [49.4, 76.7]**（对照淘汰 wide：[16.0, 25.0]）
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/render_C_station_near_fov28__front_high_near__front.png`

### `front_side_near` · **candidate（备选）**
- eye=[0.58, -0.42, 0.48] look_at=[0.02, 0.08, 0.04] FOV=1.0472 (640×480)
- 耗时 0.0014s；detector@640 宽 [32.3, 81.9]
- 注：defect 盒偶发贴边；优选 high_near
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/render_C_station_near_fov28__front_side_near__front.png`

### `front_r1_wide_control` · **eliminated_control**
- 同首轮宽机位；detector@640 宽 [16.0, 25.0]

## 分辨率对比（同 pose/FOV，letterbox→imgsz=640）

| pose | 源分辨率 | letterbox scale | 源像素宽 | **detector@640 宽** |
|------|----------|-----------------|----------|---------------------|
| high_near | 640×480 | 1.0 | [49.4, 76.7] | **[49.4, 76.7]** |
| high_near | 960×720 | 0.6667 | [74.1, 115.0] | **[49.4, 76.7]** |

结论：960 源图经 letterbox 后 detector 像素与 640 **完全相同**（Δ=0）→ **推荐 front 640×480**，只让 pose/FOV 改域。

## 流水线 — render（视频用；完整长线/远入料可裁）

### `render_C_station_near_fov28` · **candidate（主推）**
- eye=[0.95, -0.72, 0.82] look_at=[0.0, 0.12, 0.06] FOV=1.1220 (960×720) 耗时 0.0023s
- crops_far_feed=True；机器人+双盒+工位+多数队列入画
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/render_C_station_near_fov28__front_high_near__render.png`

### `render_D_station_side_fov26` · **candidate（备选）**
- eye=[1.05, -0.55, 0.78] look_at=[0.0, 0.08, 0.06] FOV=1.2083 (960×720) 耗时 0.0028s
- 略偏侧；允许裁最远入料
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/render_D_station_side_fov26__front_high_near__render.png`

### `render_B_far_fov25_control` · **eliminated_control**
- 首轮 far B：全线入画但零件缩点；不作视频主推

## 推荐（一次冻结）

- **桌面**：主推 `desk_B_plate_center_drill_left`；备选 `desk_B2_yflip_plate_drill`
  - 冻结 render=`{"eye": [0.95, -0.7, 0.78], "target": [-0.05, 0.0, 0.06], "fov": 1.208304866765305, "width": 960, "height": 720}`
  - 冻结 front=`{"eye": [0.55, 0.0, 0.72], "target": [-0.05, 0.0, 0.05], "fov": 1.2566370614359172, "width": 640, "height": 480}`
- **流水线 front**：主推 `front_high_near`（640×480）；备选 `front_side_near`
  - 冻结 front=`{"status": "candidate", "role": "front", "note": "\u9ad8\u4f4d\u8fd1\u666f\uff1a\u5165\u6599\u672b\u6bb5+\u5de5\u4f4d+\u642c\u8fd0+\u53cc\u76d2\uff0c\u4e0d\u62cd\u5168\u7ebf", "eye": [0.62, -0.18, 0.52], "target": [0.02, 0.05, 0.04], "fov": 0.9817477042468103, "width": 640, "height": 480}`
  - **分辨率：640**（960 letterbox 无增益）
- **流水线 render**：主推 `render_C_station_near_fov28`；备选 `render_D_station_side_fov26`
  - 冻结 render=`{"status": "candidate", "role": "render", "note": "\u8fd1\u5de5\u4f4d\u659c\u4fef\uff1a\u673a\u5668\u4eba+\u53cc\u76d2+\u5de5\u4f4d+\u591a\u6570\u961f\u5217\uff1b\u88c1\u6389\u6700\u8fdc\u5165\u6599\u5c3e\u7aef", "eye": [0.95, -0.72, 0.82], "target": [0.0, 0.12, 0.06], "fov": 1.121997376282069, "width": 960, "height": 720, "crops_far_feed": true}`
- **训练域**：桌面 → `desk_v4`；流水线 → `conveyor_v2`
- **仍未满足/风险**：A2/C/A3/D 物理不稳说明 029_plate 对交叠极敏感，冻结布局后采数前需再 settle 抽检；render_E/F 近距尝试目检仍偏松，未纳入主推

## Contact sheets

- `artifacts/images/visual-review-v3/contact_desk_candidates.png`
- `artifacts/images/visual-review-v3/contact_conveyor_candidates.png`
- `artifacts/images/visual-review-v3/contact_eliminated_controls.png`

## VIS-01 摊开对比（r3 / spread）
- seed=`42`；GPU=`1`；FOV **未收窄**；front **640×480** 冻结
- 候选表（供 open-world IK）：`/data/yjunj/lingxi-robot/artifacts/logs/vis-01-spread/candidates.json`
- 原图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/`
- **可达性**：不以画面自称 reachable；以 `reachability.json` 为准。
- `reachability.json`：**尚未生成** → 下方不标最终推荐摊开方案。

### r3 渲染/物理失败与修正（原样保留，未换 seed）
- `desk_B_original` settle 注记：`apple_01` 从意图 `[0.14,0.16]` 漂到 `[0.221,0.281]`（仍在桌、credible）；safe/limit 未复现。holdout 需关注。
- `conv_first_attempt`: `KeyError('part_padlock_04')`
- `conv_outward_Y_spread`: `defect_bin front crop margins ≈-259 (safe) / -404 (limit)`
- `conv_env_id_hash`: `TypeError('unhashable type: list')`

### `desk_B_original` · original · **rendered** · reach=pending_open_world
- note：User-selected desk B baseline (no spread)
- objects：`{"plate_01": [0.06, 0.06], "drill_01": [-0.1, -0.14], "gelatin_box_01": [0.16, -0.12], "banana_01": [-0.16, 0.1], "apple_01": [0.14, 0.16], "rubiks_01": [-0.18, -0.2]}`
- bins：`{"left_bin_01": [-0.02, -0.3], "right_bin_01": [-0.02, 0.3]}`
- render：eye=[0.95, -0.7, 0.78] look_at=[-0.05, 0.0, 0.06] FOV=1.2083 (960x720) 耗时 0.0025s
- front：eye=[0.55, 0.0, 0.72] look_at=[-0.05, 0.0, 0.05] FOV=1.2566 (640x480) 耗时 0.0011s
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/desk_B_original__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/desk_B_original__front.png`
- fill_ratio≈`0.093`；empty≈`0.907`；letterbox=`{'imgsz': 640, 'source_wh': [640, 480], 'scale': 1.0}`
- cropped=`[]`；edge_risk=`['rubiks_01']`；aabb_overlaps=`[{'a': 'drill_01', 'b': 'rubiks_01', 'iou': 0.139}]`
  - `apple_01`: det=56.6x60.8 margin_min=112.0 cred=True edge_risk=False
  - `drill_01`: det=74.6x61.7 margin_min=200.8 cred=True edge_risk=False
  - `gelatin_box_01`: det=43.0x34.8 margin_min=145.8 cred=True edge_risk=False
  - `plate_01`: det=115.7x92.6 margin_min=147.6 cred=True edge_risk=False
- **检测风险（holdout）**：
  - rubiks_01 近边缘/过小 → desk_v4/conveyor_v2 holdout 必验
  - 投影 AABB 交叠 [{'a': 'drill_01', 'b': 'rubiks_01', 'iou': 0.139}] → holdout 验遮挡

### `desk_B_spread_limit` · limit · **rendered** · reach=pending_open_world
- note：Reachable-limit spread attempt: bins ±0.45; objects near workspace rim. Soft envelope only — IK may reject.
- objects：`{"plate_01": [0.06, 0.0], "drill_01": [-0.14, -0.2], "gelatin_box_01": [0.18, -0.2], "banana_01": [0.17, 0.2], "apple_01": [-0.17, 0.2], "rubiks_01": [-0.18, 0.05]}`
- bins：`{"left_bin_01": [-0.02, -0.45], "right_bin_01": [-0.02, 0.45]}`
- render：eye=[0.95, -0.7, 0.78] look_at=[-0.05, 0.0, 0.06] FOV=1.2083 (960x720) 耗时 0.0021s
- front：eye=[0.55, 0.0, 0.72] look_at=[-0.05, 0.0, 0.05] FOV=1.2566 (640x480) 耗时 0.0013s
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/desk_B_spread_limit__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/desk_B_spread_limit__front.png`
- fill_ratio≈`0.097`；empty≈`0.903`；letterbox=`{'imgsz': 640, 'source_wh': [640, 480], 'scale': 1.0}`
- cropped=`[]`；edge_risk=`['rubiks_01']`；aabb_overlaps=`[]`
  - `apple_01`: det=32.5x35.0 margin_min=195.7 cred=True edge_risk=False
  - `drill_01`: det=77.0x59.4 margin_min=193.4 cred=True edge_risk=False
  - `gelatin_box_01`: det=47.1x35.6 margin_min=137.6 cred=True edge_risk=False
  - `plate_01`: det=115.6x91.7 margin_min=148.1 cred=True edge_risk=False
- **检测风险（holdout）**：
  - rubiks_01 近边缘/过小 → desk_v4/conveyor_v2 holdout 必验

### `desk_B_spread_safe` · safe · **rendered** · reach=pending_open_world
- note：Safe spread: bins ±0.38; apple left-back vs gelatin right-front (red ambiguity); plate/drill separated; conservative AABB clear of plate
- objects：`{"plate_01": [0.05, 0.0], "drill_01": [-0.13, -0.19], "gelatin_box_01": [0.18, -0.18], "banana_01": [0.16, 0.18], "apple_01": [-0.16, 0.18], "rubiks_01": [-0.18, 0.0]}`
- bins：`{"left_bin_01": [-0.02, -0.38], "right_bin_01": [-0.02, 0.38]}`
- render：eye=[0.95, -0.7, 0.78] look_at=[-0.05, 0.0, 0.06] FOV=1.2083 (960x720) 耗时 0.002s
- front：eye=[0.55, 0.0, 0.72] look_at=[-0.05, 0.0, 0.05] FOV=1.2566 (640x480) 耗时 0.0011s
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/desk_B_spread_safe__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/desk_B_spread_safe__front.png`
- fill_ratio≈`0.094`；empty≈`0.906`；letterbox=`{'imgsz': 640, 'source_wh': [640, 480], 'scale': 1.0}`
- cropped=`[]`；edge_risk=`['rubiks_01']`；aabb_overlaps=`[{'a': 'banana_01', 'b': 'plate_01', 'iou': 0.057}]`
  - `apple_01`: det=32.0x35.3 margin_min=197.9 cred=True edge_risk=False
  - `drill_01`: det=77.0x60.0 margin_min=195.5 cred=True edge_risk=False
  - `gelatin_box_01`: det=46.3x35.6 margin_min=137.6 cred=True edge_risk=False
  - `plate_01`: det=114.6x90.4 margin_min=152.1 cred=True edge_risk=False
- **检测风险（holdout）**：
  - rubiks_01 近边缘/过小 → desk_v4/conveyor_v2 holdout 必验
  - 投影 AABB 交叠 [{'a': 'banana_01', 'b': 'plate_01', 'iou': 0.057}] → holdout 验遮挡

### `conv_C_high_near_original` · original · **rendered** · reach=pending_open_world
- note：Selected render_C + front_high_near baseline; crops_far_feed=true on render
- bin_layout：`{"defect_bin_01": [-0.3, -0.52], "good_bin_01": [-0.3, 0.52]}`
- part_y_span：`[-0.45, 0.55]`
- render crops_far_feed：`True`（最远入料尾端可不在画内，已标注）
- render：eye=[0.95, -0.72, 0.82] look_at=[0.0, 0.12, 0.06] FOV=1.1220 (960x720) 耗时 0.0022s
- front：eye=[0.62, -0.18, 0.52] look_at=[0.02, 0.05, 0.04] FOV=0.9817 (640x480) 耗时 0.0012s
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/conv_C_high_near_original__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/conv_C_high_near_original__front.png`
- fill_ratio≈`0.178`；empty≈`0.822`；letterbox=`{'imgsz': 640, 'source_wh': [640, 480], 'scale': 1.0}`
- cropped=`['part_padlock_01', 'defect_bin_01']`；edge_risk=`['part_padlock_01', 'defect_bin_01']`；aabb_overlaps=`[{'a': 'part_padlock_05', 'b': 'part_clamp_05', 'iou': 0.122}, {'a': 'part_clamp_01', 'b': 'defect_bin_01', 'iou': 0.058}]`
- 零件 detector@640 宽：40–77px；margin_min 范围：-45–216px（n=10）
  - `defect_bin_01`: det=247.3x155.2 margin_min=-152.2 edge_risk=True
  - `good_bin_01`: det=185.0x93.6 margin_min=97.7 edge_risk=False
- **检测风险（holdout）**：
  - part_padlock_01 近边缘/过小 → desk_v4/conveyor_v2 holdout 必验
  - defect_bin_01 近边缘/过小 → desk_v4/conveyor_v2 holdout 必验
  - 投影 AABB 交叠 [{'a': 'part_padlock_05', 'b': 'part_clamp_05', 'iou': 0.122}, {'a': 'part_clamp_01', 'b': 'defect_bin_01', 'iou': 0.058}] → holdout 验遮挡

### `conv_C_high_near_spread_limit` · limit · **rendered** · reach=pending_open_world
- note：IN-FOV limit spread (revised): maximize in-frame span under frozen FOV; prior outward ±0.78 failed. Soft reach still pending IK.
- bin_layout：`{"defect_bin_01": [-0.26, -0.36], "good_bin_01": [-0.26, 0.62]}`
- part_y_span：`[-0.36, 0.62]`
- render crops_far_feed：`True`（最远入料尾端可不在画内，已标注）
- render：eye=[0.95, -0.72, 0.82] look_at=[0.0, 0.12, 0.06] FOV=1.1220 (960x720) 耗时 0.0028s
- front：eye=[0.62, -0.18, 0.52] look_at=[0.02, 0.05, 0.04] FOV=0.9817 (640x480) 耗时 0.0014s
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/conv_C_high_near_spread_limit__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/conv_C_high_near_spread_limit__front.png`
- fill_ratio≈`0.212`；empty≈`0.788`；letterbox=`{'imgsz': 640, 'source_wh': [640, 480], 'scale': 1.0}`
- cropped=`['defect_bin_01']`；edge_risk=`['defect_bin_01']`；aabb_overlaps=`[{'a': 'part_clamp_01', 'b': 'defect_bin_01', 'iou': 0.116}, {'a': 'part_clamp_04', 'b': 'good_bin_01', 'iou': 0.062}, {'a': 'part_clamp_05', 'b': 'good_bin_01', 'iou': 0.118}]`
- 零件 detector@640 宽：44–67px；margin_min 范围：30–209px（n=10）
  - `defect_bin_01`: det=222.3x150.4 margin_min=-40.3 edge_risk=True
  - `good_bin_01`: det=191.7x93.7 margin_min=53.6 edge_risk=False
- **检测风险（holdout）**：
  - defect_bin_01 近边缘/过小 → desk_v4/conveyor_v2 holdout 必验
  - 投影 AABB 交叠 [{'a': 'part_clamp_01', 'b': 'defect_bin_01', 'iou': 0.116}, {'a': 'part_clamp_04', 'b': 'good_bin_01', 'iou': 0.062}, {'a': 'part_clamp_05', 'b': 'good_bin_01', 'iou': 0.118}] → holdout 验遮挡

### `conv_C_high_near_spread_safe` · safe · **rendered** · reach=pending_open_world
- note：IN-FOV safe spread (revised): camera biased -Y so defect pulled inward to -0.40, good to +0.58; parts fill visible belt. Prior outward ±0.64 failed crop.
- bin_layout：`{"defect_bin_01": [-0.28, -0.4], "good_bin_01": [-0.28, 0.58]}`
- part_y_span：`[-0.34, 0.58]`
- render crops_far_feed：`True`（最远入料尾端可不在画内，已标注）
- render：eye=[0.95, -0.72, 0.82] look_at=[0.0, 0.12, 0.06] FOV=1.1220 (960x720) 耗时 0.0022s
- front：eye=[0.62, -0.18, 0.52] look_at=[0.02, 0.05, 0.04] FOV=0.9817 (640x480) 耗时 0.0011s
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/conv_C_high_near_spread_safe__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/conv_C_high_near_spread_safe__front.png`
- fill_ratio≈`0.204`；empty≈`0.796`；letterbox=`{'imgsz': 640, 'source_wh': [640, 480], 'scale': 1.0}`
- cropped=`['defect_bin_01']`；edge_risk=`['defect_bin_01']`；aabb_overlaps=`[{'a': 'part_padlock_05', 'b': 'part_clamp_05', 'iou': 0.063}, {'a': 'part_clamp_01', 'b': 'defect_bin_01', 'iou': 0.067}, {'a': 'part_clamp_05', 'b': 'good_bin_01', 'iou': 0.092}]`
- 零件 detector@640 宽：43–67px；margin_min 范围：48–205px（n=10）
  - `defect_bin_01`: det=225.4x149.3 margin_min=-66.0 edge_risk=True
  - `good_bin_01`: det=188.4x93.3 margin_min=72.5 edge_risk=False
- **检测风险（holdout）**：
  - defect_bin_01 近边缘/过小 → desk_v4/conveyor_v2 holdout 必验
  - 投影 AABB 交叠 [{'a': 'part_padlock_05', 'b': 'part_clamp_05', 'iou': 0.063}, {'a': 'part_clamp_01', 'b': 'defect_bin_01', 'iou': 0.067}, {'a': 'part_clamp_05', 'b': 'good_bin_01', 'iou': 0.092}] → holdout 验遮挡

### 推荐（仅 reachability=passed 的最大摊开）
- **暂不推荐摊开方案**：等待 open-world 写入 `artifacts/logs/vis-01-spread/reachability.json`（多 yaw IK + 抓取/入盒 spike）。图片已出齐供对照。
- 冻结机位仍为：桌面 B 相机 + 流水线 render_C + front_high_near 640；布局待可达验证后在 original/safe/limit 中选最大通过项。

### Contact sheets（spread）
- `artifacts/images/visual-review-v3/spread/contact_desk_spread.png`
- `artifacts/images/visual-review-v3/spread/contact_conveyor_spread.png`

## VIS-01 摊开定稿对比（r3d / max_reachable）
- seed=`42`；GPU=`1`；相机/FOV 与已选 B / render_C / front_high_near 640 **不变**
- Codex 真实验证已收敛两个 `max_reachable`；本轮只补渲染与 contact sheet，不改生产默认。
- **YOLO/检测 holdout：pending**（本轮不声称检测通过）。
- r1–r3 失败证据与 `outward_fail/` **保留未覆盖**。

### `desk_B_spread_max_reachable` · **rendered** · reach=passed_codex
- note：Codex max_reachable: from desk_B_spread_safe; gelatin→[0.16,-0.18]; bins ±0.45. IK: pickable 5/5 yaw, bins 5/5 grid, front min 111px, plate stable. drill generic grasp = DESK-SAFE blocker not layout fail.
- objects：`{"plate_01": [0.05, 0.0], "drill_01": [-0.13, -0.19], "gelatin_box_01": [0.16, -0.18], "banana_01": [0.16, 0.18], "apple_01": [-0.16, 0.18], "rubiks_01": [-0.18, 0.0]}`
- bins：`{"left_bin_01": [-0.02, -0.45], "right_bin_01": [-0.02, 0.45]}`
- render：eye=[0.95, -0.7, 0.78] look_at=[-0.05, 0.0, 0.06] FOV=1.2083 (960x720) 耗时 0.0021s
- front：eye=[0.55, 0.0, 0.72] look_at=[-0.05, 0.0, 0.05] FOV=1.2566 (640x480) 耗时 0.0011s
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/desk_B_spread_max_reachable__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/desk_B_spread_max_reachable__front.png`
- fill≈`0.095`；cropped=`[]`；edge_risk=`['rubiks_01']`
- Codex：pickable 5/5 yaw；双盒 5/5 网格；front 最小 111px；plate 稳定。**drill 通用抓取仍是 DESK-SAFE blocker，不是布局失败。**

### `conv_C_high_near_spread_max_reachable` · **rendered** · reach=passed_codex
- note：Codex max_reachable: from spread_limit; defect[-0.26,-0.26] good[-0.26,0.62] part_y[-0.36,0.62]. PASS: 2 classes 5/5 yaw, 1 grasp each, bins 9/9, all 10 parts+bins front≥8px (min defect12, good44, parts44). Feed queue positions NOT claimed graspable in-place.
- bin_layout：`{"defect_bin_01": [-0.26, -0.26], "good_bin_01": [-0.26, 0.62]}`
- part_y_span：`[-0.36, 0.62]`
- **disclaimer**：`part_y_span` 仅为画面填充/可见队列；**不声称**入料原位可抓。抓取验证点由 Codex spike 定义，不在此冒充。
- render：eye=[0.95, -0.72, 0.82] look_at=[0.0, 0.12, 0.06] FOV=1.1220 (960x720) 耗时 0.0023s
- front：eye=[0.62, -0.18, 0.52] look_at=[0.02, 0.05, 0.04] FOV=0.9817 (640x480) 耗时 0.0012s
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/conv_C_high_near_spread_max_reachable__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/conv_C_high_near_spread_max_reachable__front.png`
- fill≈`0.216`；cropped=`[]`；edge_risk=`[]`
- Codex PASS：两类 5/5 yaw；各 1 次抓放；双盒 9/9；10 件+双盒 front≥8px（min defect12 / good44 / parts44）。

### 推荐（r3d）
- **桌面布局**：`desk_B_spread_max_reachable`（Codex max_reachable；机位仍为 desk B cameras）
- **流水线布局**：`conv_C_high_near_spread_max_reachable`（Codex max_reachable；render_C + front_high_near 640）
- **YOLO holdout：pending** — 边缘/`defect_bin` 裁切风险仍需 conveyor_v2/desk_v4 holdout。
- **入料队列**：画面中的 `part_y_span` 位置 **不声称原位可抓**。

### Contact sheets（r3d：original / safe / max_reachable）
- `artifacts/images/visual-review-v3/spread/contact_desk_spread_r3d.png`
- `artifacts/images/visual-review-v3/spread/contact_conveyor_spread_r3d.png`
- （同步）`contact_desk_spread.png` / `contact_conveyor_spread.png`

## VIS-01 流水线 r4（render 放宽 / 料盒防穿模）
- desk 已冻结：`desk_B_spread_max_reachable`；本段只动 conveyor 评审产物。
- front：**exact high_near** pose/FOV/640×480 不变；belt **3.5m** 不缩；seed=`42`；10 件。
- 料盒：临时基线 x=`-0.34`（outer half≈0.17 防与皮带穿模）；y 近似沿用 max_reachable。
- clearance JSON：`/data/yjunj/lingxi-robot/artifacts/logs/vis-01-spread/conveyor_bin_clearance.json` → 后续已到达且 **passed=true**；本段三图是先行 render-only 候选，最终 xyz/z 修法见下方“r4 收口”。

### Render-only 候选（front 恒为 high_near）

#### `conv_r4_render_C_fov1122`
- note：Selected C pose + FOV≈1.122 baseline with bins x=-0.34 (anti-penetration trial)
- render：eye=[0.95, -0.72, 0.82] look_at=[0.0, 0.12, 0.06] FOV=1.1220 (960x720) 耗时 0.0023s
- front（复用）：eye=[0.62, -0.18, 0.52] look_at=[0.02, 0.05, 0.04] FOV=0.9817 (640x480) 耗时 0.0012s
- bins：`{'defect_bin_01': [-0.34, -0.26], 'good_bin_01': [-0.34, 0.62]}`；part_y_span=`[-0.36, 0.62]`
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/conv_r4_render_C_fov1122__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/conv_r4_render_C_fov1122__front.png`
- front 零件 det@640 宽：[44.3, 67.1]
- front fill≈0.209；cropped=[]；edge_risk=[]
- AABB vs belt：any_penetration=`False`；detail=`{"defect_bin_01": {"center": [-0.34, -0.26], "aabb_xy": [-0.51, -0.43, -0.17, -0.09], "overlap_x_with_belt_m": 0.0, "gap_bin_right_to_belt_left_m": 0.02, "penetrates_belt_x": false}, "good_bin_01": {"center": [-0.34, 0.62], "aabb_xy": [-0.51, 0.45, -0.17, 0.79], "overlap_x_with_belt_m": 0.0, "gap_bin_right_to_belt_left_m": 0.02, "penetrates_belt_x": false}}`
- **代价（诚实）**：放宽 FOV / 后退抬高 → 零件在 render 上更小、空地更多；front 像素不受 render 改动影响。

#### `conv_r4_render_C_fov122`
- note：Same C pose, wider FOV≈1.22 for more arm+belt; expect smaller part px / more empty
- render：eye=[0.95, -0.72, 0.82] look_at=[0.0, 0.12, 0.06] FOV=1.2217 (960x720) 耗时 0.0025s
- front（复用）：eye=[0.62, -0.18, 0.52] look_at=[0.02, 0.05, 0.04] FOV=0.9817 (640x480) 耗时 0.0011s
- bins：`{'defect_bin_01': [-0.34, -0.26], 'good_bin_01': [-0.34, 0.62]}`；part_y_span=`[-0.36, 0.62]`
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/conv_r4_render_C_fov122__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/conv_r4_render_C_fov122__front.png`
- front 零件 det@640 宽：[44.3, 67.1]
- front fill≈0.209；cropped=[]；edge_risk=[]
- AABB vs belt：any_penetration=`False`；detail=`{"defect_bin_01": {"center": [-0.34, -0.26], "aabb_xy": [-0.51, -0.43, -0.17, -0.09], "overlap_x_with_belt_m": 0.0, "gap_bin_right_to_belt_left_m": 0.02, "penetrates_belt_x": false}, "good_bin_01": {"center": [-0.34, 0.62], "aabb_xy": [-0.51, 0.45, -0.17, 0.79], "overlap_x_with_belt_m": 0.0, "gap_bin_right_to_belt_left_m": 0.02, "penetrates_belt_x": false}}`
- **代价（诚实）**：放宽 FOV / 后退抬高 → 零件在 render 上更小、空地更多；front 像素不受 render 改动影响。

#### `conv_r4_render_back_high_fov122`
- note：Slightly back+higher eye, FOV≈1.22; aim clearer full arm links+EE + dual bins + more belt
- render：eye=[1.12, -0.88, 0.98] look_at=[0.0, 0.1, 0.08] FOV=1.2217 (960x720) 耗时 0.0021s
- front（复用）：eye=[0.62, -0.18, 0.52] look_at=[0.02, 0.05, 0.04] FOV=0.9817 (640x480) 耗时 0.0011s
- bins：`{'defect_bin_01': [-0.34, -0.26], 'good_bin_01': [-0.34, 0.62]}`；part_y_span=`[-0.36, 0.62]`
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/conv_r4_render_back_high_fov122__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/conv_r4_render_back_high_fov122__front.png`
- front 零件 det@640 宽：[44.3, 67.1]
- front fill≈0.209；cropped=[]；edge_risk=[]
- AABB vs belt：any_penetration=`False`；detail=`{"defect_bin_01": {"center": [-0.34, -0.26], "aabb_xy": [-0.51, -0.43, -0.17, -0.09], "overlap_x_with_belt_m": 0.0, "gap_bin_right_to_belt_left_m": 0.02, "penetrates_belt_x": false}, "good_bin_01": {"center": [-0.34, 0.62], "aabb_xy": [-0.51, 0.45, -0.17, 0.79], "overlap_x_with_belt_m": 0.0, "gap_bin_right_to_belt_left_m": 0.02, "penetrates_belt_x": false}}`
- **代价（诚实）**：放宽 FOV / 后退抬高 → 零件在 render 上更小、空地更多；front 像素不受 render 改动影响。

### 目检摘要（render）
- `fov1122` / 同 pose `fov122`：机械臂肩/肘仍易被上沿裁切。
- `back_high_fov122`：连杆与末端更完整；零件在 render 上更小、空地更多（诚实代价）。
- front 三图像素一致（同一 high_near）；AABB gap_to_belt≈**0.02m**，any_penetration=False（x=-0.34 临时基线）。

### 推荐状态（历史候选阶段）
- 本段曾等待 `conveyor_bin_clearance.json`；现已由下方 **r4 收口 / `bin_up_10mm`** 结果取代。

### Contact sheets（r4）
- `artifacts/images/visual-review-v3/spread/r4/contact_render_candidates.png`

## VIS-01 r4 收口（实测 PASS）
- desk 冻结布局 + **010_potted_meat_can** 替换 drill 槽；流水线 clearance bins + back_high render；**不改生产默认**。
- clearance JSON：`/data/yjunj/lingxi-robot/artifacts/logs/vis-01-spread/conveyor_bin_clearance.json` → **passed=true**（bins xy 同前；**bin_z=0.01**；front margins 17/69）
- desk can JSON：`/data/yjunj/lingxi-robot/artifacts/logs/desk-safe-can/desk_safe_can.json` → 选中 `010_potted_meat_can`（mass≈0.4085kg，无 set_mass）

### 桌面 `desk_B_spread_max_reachable_meat_can`（本轮未重渲）
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/desk_B_spread_max_reachable_meat_can__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/desk_B_spread_max_reachable_meat_can__front.png`
- 落盘证据：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/desk_meat_can_on_plate_physx_settle__render.png`

### 流水线 `conv_r4_final_clearance_back_high`（z 修法：`bin_up_10mm`）
- bins xy：`{'defect_bin_01': [-0.3400000000000001, -0.26], 'good_bin_01': [-0.3400000000000001, 0.62]}`；**bins pose z=0.01**；outer_half=0.17；belt 侧向净空 **20mm**
- part_y_span=`[-0.36,0.62]`；front=exact high_near；render=back_high fov≈1.22
- 图：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/conv_r4_final_clearance_back_high__render.png` · `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/conv_r4_final_clearance_back_high__front.png`
- 俯视净空示意：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/conv_r4_clearance_20mm_topdown.png`

#### z 几何（推荐 vs 失败对照）
- **推荐 `bin_up_10mm`**：deck 保持生产 pose（`pose_z=-0.005`，`top=+0.01`）；两盒抬到 `pose_z=0.01` → 盒底与 deck 顶相切，`z_penetration=0`。
  - 不露木纹（deck 金属顶面仍在）。
  - 侧视推荐：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/conv_r4_bin_up_10mm_side.png`
- **失败对照 `deck_down`（不推荐）**：把 deck 顶降到 z=0 会露出下方木纹桌面；仅作对照，**不是** final AFTER。
  - 侧视失败对照：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/conv_r4_deck_down_FAIL_side.png`
- **嵌入基线**：deck_top=+0.01、盒底=0 → 视觉嵌入 10mm。
  - 侧视基线：`/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/conv_r4_embed_baseline_side.png`
- z 几何 readback（推荐）：`{'method': 'bin_up_10mm', 'recommended': True, 'deck_half_z': 0.015, 'deck_pose_z': -0.004999999888241291, 'deck_top_z': 0.010000000111758708, 'bin_pose_z': 0.01, 'bin_bottom_z': 0.01, 'z_penetration_m': 0.0, 'bins_readback': {'defect_bin_01': {'pose_xyz': [-0.3400000035762787, -0.25999999046325684, 0.009999999776482582], 'bin_bottom_z': 0.009999999776482582}, 'good_bin_01': {'pose_xyz': [-0.3400000035762787, 0.6200000047683716, 0.009999999776482582], 'bin_bottom_z': 0.009999999776482582}}, 'deck_readback': {'name': 'scene-0_industrial_deck', 'pose_xyz': [-0.11999999731779099, 0.0, -0.004999999888241291], 'deck_pose_z': -0.004999999888241291, 'deck_top_z': 0.010000000111758708}, 'note': 'deck unchanged; raise bins 10mm so bottoms tangent to deck top'}`
- xy 与 industrial_deck 重叠：**不算穿模**（共同支撑面）；皮带/左轨侧向净空 20mm 为硬条件。
- Codex/OW 实测：双盒 9/9 IK、两类 5/5 yaw、隔离抓放通过；front margins **17/69** px。

### Confirmation contact sheet
- `/data/yjunj/lingxi-robot/artifacts/images/visual-review-v3/spread/r4/contact_r4_confirmation_desk_conveyor.png`

### 状态
- **r4 评审收口：实测 PASS**；z 修法冻结为 **`bin_up_10mm`**（VIS 评审产物）；生产 LAYOUT/registry **仍未改**。
- `deck_down` 仅失败对照，禁止当 final AFTER。
