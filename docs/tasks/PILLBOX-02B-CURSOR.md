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
- id 分配方案 + run JSON 结构样例（含计数）：
- 收紧后腕拍取景说明 + 新照片墙路径 + 视频路径：
- 逐盒结果：
- 纯单测 + `uv run pytest -q`：
- 遗留：
