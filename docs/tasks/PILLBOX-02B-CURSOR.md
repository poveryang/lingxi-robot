# PILLBOX-02B｜检视平台 + 分配式 id + 收紧腕拍取景（Cursor 执行卡）

> 归属会话：「场景/仿真」类会话（`--resume` 复用）。REQ-01 场景精修 + 为 REQ-13(A) 备数据。
> 不碰 `ui/app.py`（面板展示是 PILLBOX-03）。不改 desk/conveyor。

## 角色与边界
写代码 + 单测 + 出仿真证据，回写交付段。不 commit、不改 handoff 正文、不改 app.py/desk/conveyor、
不放宽 numpy<2；录制有界。

## 目标（三件，都在 pillbox 场景 + 处理循环上做）

1. **两盒中间加一个"检视平台"**：在 OK 盒(0.12,-0.34) 与 NG 盒(0.12,0.34) **中间**放一个**无边薄平台/垫板**
   （可见 actor，颜色区别于桌面与盒；薄、有碰撞但无侧壁，药盒能稳放其上）。把处理循环的**中转检视位移到这个平台上**
   （原来是裸桌面坐标 0.02,0.00）。药盒先被放到平台上再拍照/判定/路由。位置要可达、不与两盒/药盒簇碰撞。

2. **分配式追溯 id（REQ-13 选 A）**：给每个药盒发**确定性 id**（如 `PB-001`..`PB-005`，与 pillbox_01..05 稳定对应）。
   处理循环**逐盒记录结构化数据**到 run JSON：`{id, object_id, is_ng, result:'OK'|'NG', routed_bin, photo_path}`，
   并汇总 `ok_count / ng_count`。**这是 PILLBOX-03 面板的数据源**。**id 是系统分配的追溯号，不得宣称为"读码/OCR 读出"。**

3. **收紧腕拍取景**：药盒现在固定放在平台上，把 hand_camera 拍照位/朝向调到**框住平台上的药盒**（近景检视特写），
   替换原来偏工作区全景的取景。重出照片墙——每张应是**药盒的近景**，ng 那张仍叠红 NG。

## 证据（交付段）
- 更新的处理循环视频（能看到"放到中间平台→近景腕拍→路由"）+ 新照片墙（近景、ng 有红标）。
- run JSON 样例（含每盒 id/is_ng/result/routed_bin/photo_path + ok_count/ng_count）。

## 测试（纯单测）
- id 分配确定性：pillbox_01..05 → 稳定 PB-001..005；重复调用一致。
- run 记录结构：含 id/result/routed_bin/photo_path 字段；ok_count+ng_count == 5；ng_count == 1。
- 平台在可达区（可扩展 test_pillbox_scene 的可达断言，含平台放置点）。
- `uv run pytest -q` 全绿，不回退既有。

## 验收标准
1. 检视平台可见、居两盒之间、可达；药盒先放平台再路由，全 5 盒如实记录。
2. 分配式 id 确定性 + 结构化 run 记录（含 ok/ng 计数）落盘。
3. 腕拍为近景特写；照片墙 ng 有红标。
4. 纯单测全绿；未碰 app.py/desk/conveyor。

## 交付段（Cursor 回写）
- 平台坐标/尺寸/颜色 + 检视位：
  - 新增平台 actor：`inspect_platform_01`，位于两盒中点 `xy=(0.12, 0.00)`（OK 盒 `(0.12,-0.34)` 与 NG 盒 `(0.12,0.34)` 中间）。
  - 平台几何：无边薄垫板（有碰撞、无侧壁），半尺寸 `hx=0.07, hy=0.06, hz=0.004`（全尺寸 `0.14m x 0.12m x 0.008m`），顶面 `z=0.008`。
  - 平台颜色：`RGBA=(0.20, 0.44, 0.86, 1.0)`，与木地板和灰/绿料盒可区分。
  - 处理中转检视位已从裸桌面迁移到平台中心：`inspect_xy=(0.12, 0.00)`，并在脚本中执行“先放平台，再腕拍，再路由”。
- id 分配方案 + run JSON 结构样例（含计数）：
  - 方案：新增 `src/lingxi/scene/pillbox_trace.py`，确定性映射
    `pillbox_01..05 -> PB-001..005`（系统分配追溯号，非读码/OCR）。
  - 每盒结构化记录字段：`{id, object_id, is_ng, result, routed_bin, photo_path}`，落在 run JSON 的 `trace_records`。
  - 计数汇总：`trace_summary={ok_count, ng_count}`，并同步到 `summary`。
  - 本次 run 样例（节选）：
    - `{"id":"PB-001","object_id":"pillbox_01","is_ng":false,"result":"OK","routed_bin":"ok_bin_01","photo_path":".../pillbox_01_ok.png"}`
    - `{"id":"PB-003","object_id":"pillbox_03","is_ng":true,"result":"NG","routed_bin":"ng_bin_01","photo_path":".../pillbox_03_ng.png"}`
    - `trace_summary={"ok_count":4,"ng_count":1}`（`ok_count+ng_count=5`）。
- 收紧后腕拍取景说明 + 新照片墙路径 + 视频路径：
  - 腕拍位姿收紧为平台近景：俯视 eye `z=0.193`、target `z=0.036`（相对平台顶面近距离构图），替换此前偏工作区全景视角。
  - 新视频：`artifacts/videos/pillbox/full_process_20260725_111042.mp4`
  - 新照片墙：`artifacts/images/pillbox/run_20260725_111042/wrist_photo_wall.png`
  - 5 张近景腕拍：`artifacts/images/pillbox/run_20260725_111042/wrist_photos/`（NG 图含红色 `NG` 叠标）。
  - run JSON：`artifacts/logs/pillbox/full_process_20260725_111042.json`
- 逐盒结果：
  - `PB-001/pillbox_01`：平台放置成功，腕拍成功，路由 `OK -> ok_bin_01` 成功。
  - `PB-002/pillbox_02`：平台放置成功，腕拍成功，路由 `OK -> ok_bin_01` 成功。
  - `PB-003/pillbox_03`：平台放置成功，腕拍成功（叠红 NG），路由 `NG -> ng_bin_01` 成功。
  - `PB-004/pillbox_04`：平台放置成功，腕拍成功，路由 `OK -> ok_bin_01` 成功。
  - `PB-005/pillbox_05`：平台放置成功，腕拍成功，路由 `OK -> ok_bin_01` 成功。
  - 汇总：全 5 盒全流程步骤成功；OK 路由 `4/4`，NG 路由 `1/1`。
- 纯单测 + `uv run pytest -q`：
  - 新增/更新单测：
    - `tests/unit/test_pillbox_trace.py`：id 分配确定性、run 记录字段与计数断言。
    - `tests/unit/test_pillbox_scene.py`：平台对象存在、平台可达点 IK 断言。
  - 定向测试：`uv run pytest -q tests/unit/test_pillbox_scene.py tests/unit/test_pillbox_trace.py tests/unit/test_pillbox_photo.py` -> `10 passed`。
  - 全量回归：`uv run pytest -q` -> `383 passed, 58 deselected`。
- 遗留：
  - 无阻塞遗留；PILLBOX-03 可直接消费 `trace_records + trace_summary` 作为面板数据源。

---

## 用户追加（2026-07-25，打断）——下一轮折叠进来

> 本轮 PILLBOX-02B（平台+id+收紧取景）跑完后，在其基础上做以下调整（可复用其 id/记录/腕拍工具/近景取景）：

1. **药盒数量 5 → 6**（右侧画廊做 3×2，见 REQ-13）。
2. **6 个药盒平行摆放、离机械臂更近**（整齐一排/或紧凑，取代原簇状）。
3. **检视位 = 两盒正中间**：机器人把当次药盒放到**两盒中间**（平台可保留作固定框景，或直接放桌面中间——以画面顺眼为准）。
   放到中间后，**腕相机能明显看出"这一次的目标就是它"**（周围无干扰）。
4. **ROI 标注**：在腕拍照片上**渲染一个 ROI 框**框住当次目标药盒（画在图上，纯标注）；ng 的仍叠红 NG。
5. id/记录/计数照 A 方案不变（6 盒则 ok+ng=6）。

## 6盒+ROI 重跑（2026-07-25）

- 新布局坐标（6 盒平行整齐、靠近机械臂）：
  - `pillbox_01..06` 统一 `x=-0.18`，`y=[-0.20,-0.12,-0.04,0.04,0.12,0.20]`。
  - 检视位保持平台中心：`inspect_xy=(0.12,0.00)`；平台参数保持不变（`0.14m x 0.12m x 0.008m`，蓝色）。
  - 可达性：6 个抓取位 + 平台放置位 + 两盒投放点已通过 reachability 单测（IK dry-run）。

- 6盒逐个结果（真实执行，未伪造）：
  - `PB-001/pillbox_01`：pick 成功，平台放置成功，腕拍+ROI 成功，路由 `OK->ok_bin_01` 成功。
  - `PB-002/pillbox_02`：pick 成功，平台放置成功，腕拍+ROI 成功，路由 `OK->ok_bin_01` 成功。
  - `PB-003/pillbox_03`：pick 成功，平台放置成功，腕拍+ROI 成功，路由 `OK->ok_bin_01` 成功。
  - `PB-004/pillbox_04`：pick 成功，平台放置成功，腕拍+ROI 成功，路由 `OK->ok_bin_01` 成功。
  - `PB-005/pillbox_05`：pick 成功，平台放置成功，腕拍+ROI 成功，路由 `OK->ok_bin_01` 成功。
  - `PB-006/pillbox_06`：pick 成功，平台放置成功，腕拍+ROI+红色 NG 叠标成功，路由 `NG->ng_bin_01` 成功。
  - 汇总：`ok_count=5`，`ng_count=1`，`ok+ng=6`，路由成功率 `OK 5/5`、`NG 1/1`。

- ROI 实现与单测：
  - `src/lingxi/perception/pillbox_photo.py` 新增：
    - `default_roi_rect(...)`：固定中心 ROI（fallback 方案）；
    - `overlay_roi_box(...)`：在图上渲染矩形框（纯标注）；
    - `save_pillbox_photo(...)`：先叠 ROI，再叠 NG 文本（可共存）。
  - 单测（`tests/unit/test_pillbox_photo.py`）新增断言：
    - 叠 ROI 后图像像素变化（与原图不相等）；
    - `is_ng=True` 且有 ROI 时仍检测到红色 `NG` 像素。

- 证据路径（6 盒重跑）：
  - 视频：`artifacts/videos/pillbox/full_process_20260725_111636.mp4`
  - 照片墙（6 张，3x2）：`artifacts/images/pillbox/run_20260725_111636/wrist_photo_wall.png`
  - 6 张近景腕拍：`artifacts/images/pillbox/run_20260725_111636/wrist_photos/`
  - run JSON：`artifacts/logs/pillbox/full_process_20260725_111636.json`
  - latest JSON：`artifacts/logs/pillbox/full_process_latest.json`

- trace JSON 样例（REQ-13 选A 数据源）：
  - `{"id":"PB-006","object_id":"pillbox_06","is_ng":true,"result":"NG","routed_bin":"ng_bin_01","photo_path":".../pillbox_06_ng.png"}`
  - `trace_summary={"ok_count":5,"ng_count":1}`。

- 测试结果：
  - 定向：`uv run pytest -q tests/unit/test_pillbox_scene.py tests/unit/test_pillbox_trace.py tests/unit/test_pillbox_photo.py` -> `12 passed`。
  - 全量：`uv run pytest -q` -> `385 passed, 58 deselected`。
