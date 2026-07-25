# PILLBOX-01｜药盒质检分拣场景：装配 + 选盒 spike + ng 隐藏标（Cursor 执行卡）

> 归属会话：**「场景/仿真」类 Cursor 会话（首卡）**。需求出处：需求池 **REQ-01**（决策已定）。
> 这是 REQ-01 的**第一张卡**：只做**场景装配 + 抓取选盒 + ng 隐藏属性**。
> **不做**处理循环 / 腕拍 / NG 叠标 / UI（那些是 PILLBOX-02）。

## 角色与边界

写代码 + 单测 + 出**仿真证据**，回写「交付段」。**不 commit、不改 `docs/handoff.md` 正文。**
不放宽 `numpy<2`、不碰 torch 源。**不改动 desk / conveyor 两个既有场景**（新增独立场景，别动冻结资产）。
守线程铁律：机器人线程独占 `env`。跨任务架构决策记录交回 Fable5。

## 已定（用户 2026-07-24 拍板）

- **不训练**：新场景感知走 `perception="groundtruth"`（真值兜底），**不为本场景采集/训练**。
- **药盒 = 好夹取的 YCB 盒替身**：由本卡的**抓取 spike** 从候选里选定。
- **NG = 脚本化隐藏标签**：后台给个别盒子隐藏 `ng=True`（确定性 seed），**只为演示重复动作，不宣称视觉判 NG**。
  能顺手做个真实视觉记号（贴色块/划线 actor）就试；做不动就退纯隐藏标签（不阻塞本卡）。

## 参照现有模式（照抄结构，勿另造）

- 场景注册：`src/lingxi/scene/registry.py` 的 `SceneSpec` + `SCENES` 字典（字段：`key/env_id/cn_name/
  description/ui_hint/continuous/narration/perception/env_kwargs`）。
- 场景装配：`src/lingxi/simulation/desk_scene.py`（`OBJECT_LAYOUT`/`BIN_LAYOUT`、`get_ycb_builder`、
  `info_pick_v0.json` 取 bbox/scale 定 z、`set_initial_pose`）。盘子资产 = `029_plate`（desk 的 `plate_01` 即用它）。
- 目录属性：`src/lingxi/scene/catalog.py` 的 `DESK_OBJECTS`（隐藏属性就是 dict 里加个 key，如 `guest`/`defect`/
  `mass_kg`；`ng` 同理）。中文名进 `CN_NAMES`。
- 抓取 spike 模板：`scripts/spike_desk_safe_can.py`（desk-safe 罐头选型就是这么做的：多次抓取数 5/5）。
- 可达性检查模板：`scripts/vis01_spread_reachability.py`。

## 目标：一个能加载、可达、可抓的静态药盒场景

### 1. 新场景（静态，非流水线）
- 新 `SceneSpec`：`key="pillbox"`，`env_id="PillboxSort-v1"`，`cn_name="药盒质检分拣"`，
  `continuous=False`，`perception="groundtruth"`，`env_kwargs={"wrist_camera": True}`（PILLBOX-02 腕拍要用）。
  `description`/`ui_hint` 写清"两个大盘（OK/NG）+ 中间一堆药盒"。
- 新 `simulation/pillbox_scene.py`：注册 env `PillboxSort-v1`；装配
  - **两个大盘**（复用 `029_plate`）：一个 **OK 盘**、一个 **NG 盘**，左右或前后分开，互不碰撞、都在可达区。
  - **中央一簇药盒**：**5 个**（数量可微调，够体现"重复动作"又不过挤）；用选定的 YCB 盒。
  - 机器人 + 相机沿用 desk 的做法（前相机 + 腕相机），**新构图，别套用 desk 冻结相机**。

### 2. 抓取 spike 选盒（出证据）
- 候选：`004_sugar_box` / `008_pudding_box` / `009_gelatin_box`（必要时加 `003_cracker_box`）。
- 对每个候选，在本场景布局下跑**多次抓取→放到盘**（照 `spike_desk_safe_can` 的 5 次口径），记录成功率。
- **选定成功率最高、尺寸最像药盒的一个**，冻结为本场景药盒资产，把 **5/N 成功数写进交付段**（如实，不美化）。
- 顺带跑一次**可达性检查**：5 个药盒位 + 两盘的投放点都在 Panda 稳定可达区。

### 3. ng 隐藏属性
- catalog 给药盒加 `ng`：确定性 seed 选 **1–2 个** 药盒 `ng=True`，其余 `ng=False`。**隐藏**（不进 UI 已知列表、
  不影响真值感知）。加一个只读查询（如 `is_ng(object_id)`）供 PILLBOX-02 路由用。
- **视觉记号（可选，尽力而为）**：试给 `ng=True` 的盒贴一个小色块/划线 visual actor（不影响物理/抓取）。
  做不动就跳过，在交付段说明。

## 测试与证据

**纯单测（必须）**：
- 场景注册可查（`build_scene("pillbox")` 不报错，返回含两盘 + 5 药盒的世界）。
- catalog：药盒条目属性正确；`ng=True` 的数量 = 预期（1–2 个），`is_ng()` 只读查询正确。
- 可达性：投放/药盒位在可达区（照 vis01 的判据写成断言）。
- `uv run pytest -q` 全绿，不回退既有场景测试。

**仿真证据（写进交付段，供 Fable5 + 用户看）**：
- 每个候选盒的抓取成功数（5/N）、最终选定哪个及理由。
- 一张场景预览渲染图路径（两盘 + 一簇药盒的构图），放 `artifacts/models/` 或 `artifacts/images/` 下的
  本场景子目录（gitignore 内，仅本地证据）。

## 涉及文件（预估）

新增 `src/lingxi/simulation/pillbox_scene.py`；改 `src/lingxi/scene/registry.py`（+SceneSpec）、
`src/lingxi/scene/catalog.py`（+药盒条目/ng/中文名/`is_ng`）；新增选盒 spike 脚本
`scripts/spike_pillbox_grasp.py`；新增 `tests/unit/test_pillbox_scene.py`。**不改 desk/conveyor。**

## 验收标准

1. `build_scene("pillbox")` 可加载：两盘（OK/NG）+ 5 药盒，全部可达。
2. 选盒 spike 出证据，选定盒的抓取成功率写进交付段（如实）。
3. `ng` 隐藏属性正确（1–2 个），`is_ng()` 可查；视觉记号做了或明确说明未做。
4. 纯单测全绿；未触碰既有两场景。
5. 交付段附场景预览图路径 + 各候选抓取成功数。

## 交付段（Cursor 回写）

- 选盒 spike 结果（各候选 5/N + 选定 + 理由）：
  - 证据文件：`artifacts/logs/pillbox/pillbox_spike_20260725_100928.json`（latest 同步到 `pillbox_spike_latest.json`）。
  - 本轮动作口径已改为 `pick_then_place_in_ok_bin`（不再用 `place_on`）。
  - 候选 `004_sugar_box`：pick=1/5，pick+place_in=1/5。
  - 候选 `008_pudding_box`：pick=5/5，pick+place_in=5/5。
  - 候选 `009_gelatin_box`：pick=5/5，pick+place_in=4/5（第 5 次 `place_in` 下降段规划失败）。
  - 最终选定 `008_pudding_box`：成功率最高（5/5），且药盒形态分最高（0.99097），继续冻结为默认药盒资产。
- 场景装配摘要（两盘/5盒位置、相机构图）+ 预览图路径：
  - 新静态场景 `pillbox` / `PillboxSort-v1`，`perception="groundtruth"`，`env_kwargs={"wrist_camera": True}`。
  - 两目标容器改为料盒：`ok_bin_01`（绿色）at `(0.12, -0.34)`，`ng_bin_01`（灰色）at `(0.12, 0.34)`。
  - 料盒几何复用现有 `DeskCollaborationEnv._build_bin`，当前内腔 extents 为 `(0.115,0.115,0.095,0.095)`，即约 `0.23m x 0.19m`（两盒等大、视觉对称）。
  - 容器判据复用 `world_model` 既有 `container` 路径（`CONTAINER_IDS` + `containment_of`），并为 pillbox 盒同步了同尺寸 extents。
  - 中央 5 盒：`pillbox_01..05` 固定簇状布局（`(-0.02,0.0)`, `(0.08,-0.1)`, `(0.08,0.1)`, `(-0.1,-0.1)`, `(-0.1,0.1)`）。
  - 相机新构图（未复用 desk 冻结视角）：front `eye=(0.62,-0.05,0.70) target=(0.02,0.0,0.05)`；render `eye=(1.02,-0.66,0.84) target=(0.02,0.0,0.06)`；腕相机沿用手眼挂载参数。
  - 预览图：`artifacts/images/pillbox/pillbox_scene_preview_20260725_100928.png`。
- `ng` 实现（几个、seed、is_ng、视觉记号做没做）：
  - 在 `catalog` 增加 `pillbox_01..05`，用 seed=`20260725` 确定性抽样 `PILLBOX_NG_COUNT=1`。
  - 当前 `ng=True`：`pillbox_03`；其余为 `False`。
  - 新增只读查询：`is_ng(object_id)`。
  - 隐藏性：`ng` 不进入 `physical_attributes` 输出，`snapshot` 的 `attributes` 不含 `ng`（单测已覆盖）。
  - 视觉记号：本卡未做。原因是避免加跟随 visual actor 干扰抓取/稳定性判据，先以隐藏标签满足 REQ-01 第一阶段。
- 真实循环动图证据（pick→place_in）：
  - 脚本：`scripts/pillbox_pick_place_demo.py`（真实仿真执行，未伪造/加速）。
  - 动图（短 mp4）：`artifacts/videos/pillbox/pick_place_in_ok_bin_20260725_102038.mp4`。
  - 本次循环结果：`pick(pillbox_01)` 成功，`place_in(ok_bin_01)` 成功（证据：`artifacts/logs/pillbox/pick_place_demo_20260725_102038.json`，latest 同步到 `pick_place_demo_latest.json`）。
- 实际修改/新增文件：
  - 新增：`src/lingxi/simulation/pillbox_scene.py`
  - 新增：`scripts/spike_pillbox_grasp.py`
  - 新增：`scripts/pillbox_pick_place_demo.py`
  - 新增：`scripts/pillbox_full_sort_demo.py`
  - 新增：`tests/unit/test_pillbox_scene.py`
  - 修改：`src/lingxi/scene/registry.py`（注册 `pillbox` SceneSpec + build_scene 导入）
  - 修改：`src/lingxi/scene/catalog.py`（`PILLBOX_OBJECTS`、`ng`、`is_ng`、中英文名称、`ok/ng` 目标改为 container）
  - 修改：`src/lingxi/scene/world_model.py`（增加 pillbox 料盒 extents，容器归属与释放网格上界同步）
  - 修改：`src/lingxi/skills/core.py`（沿用前序修复 + `place_in` 释放点增加 IK 可达筛选）
- 纯单测结果 + `uv run pytest -q`：
  - `uv run pytest -q tests/unit/test_pillbox_scene.py`：4 passed（本轮 ng=1 断言已同步）。
  - `uv run pytest -q`：377 passed, 58 deselected, 5 warnings（全绿，未回退既有场景测试）。
- 遗留/待 Fable5 决策：
  - 本卡此前“凹盘 + `place_on` 后验误报”遗留已消除（目标改为 container，路由改为 `place_in`，不再依赖 `concave_plate_stability` 兜底）。

### 全 5 盒路由演示（2026-07-25，放大盒复验）

- 证据脚本与产物：
  - 脚本：`scripts/pillbox_full_sort_demo.py`
  - 结果 JSON：`artifacts/logs/pillbox/full_sort_20260725_103932.json`（latest: `artifacts/logs/pillbox/full_sort_latest.json`）
  - 连续视频：`artifacts/videos/pillbox/full_sort_20260725_103932.mp4`
- 盒子放大与可达性复验：
  - 新内腔尺寸：`(x_neg,x_pos,y_neg,y_pos)=(0.115,0.115,0.095,0.095)`，即约 `0.23m x 0.19m`，`ok_bin_01/ng_bin_01` 等大。
  - 可达性检查：`uv run pytest -q tests/unit/test_pillbox_scene.py::test_pillbox_and_bin_drop_points_reachable` 通过（两盒投放点 + 5 药盒抓取位均可达）。
- 路由规则与 ng：
  - 确定性 `is_ng`：`pillbox_03` 为 `ng=True`（其余 4 个 `False`）。
  - 路由：`ng=True -> ng_bin_01`；`ng=False -> ok_bin_01`。
- 5 盒逐个结果（真实执行，未伪造/未加速造假）：
  - `pillbox_01`（OK 路由）：pick 成功，place_in(`ok_bin_01`) 成功。
  - `pillbox_02`（OK 路由）：pick 成功，place_in(`ok_bin_01`) 成功。
  - `pillbox_03`（NG 路由）：pick 成功，place_in(`ng_bin_01`) 成功。
  - `pillbox_04`（OK 路由）：pick 成功，place_in(`ok_bin_01`) 成功。
  - `pillbox_05`（OK 路由）：pick 成功，place_in(`ok_bin_01`) 成功。
- 关键结论（如实）：
  - OK 盒目标共 4 个，最终成功 `4/4`；NG 盒 `1/1`。
  - 整体 5 盒均成功（`all_success=true`）。
- 本轮回归测试：
  - `uv run pytest -q`：`377 passed, 58 deselected, 5 warnings`（全绿，未回退既有场景测试）。
