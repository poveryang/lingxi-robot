# PILLBOX-02｜药盒处理循环：腕拍 + NG 叠标 + 落盘（Cursor 执行卡）

> 归属会话：「场景/仿真」类会话（`--resume` 复用 PILLBOX-01 的会话）。REQ-01 收尾核心动作。
> **本卡不碰 Gradio 主 UI（`ui/app.py`）**——照片在实时界面里的展示留作 PILLBOX-03（那张要专门守 UI 铁律）。
> 本卡产出：处理循环 + 腕拍 + NG 叠标 + 落盘 + **可视化证据**（视频 + 照片墙）。

## 角色与边界

写代码 + 单测 + 出**仿真证据**，回写「交付段」。**不 commit、不改 `docs/handoff.md` 正文、不改 `ui/app.py`。**
不放宽 `numpy<2`、不碰 torch 源、**不改 desk/conveyor 冻结场景**。守线程铁律：机器人线程独占 `env`。
**录制必须有界**（守两次 128GB OOM 教训，用定长 deque / 固定帧数，别无条件 append）。

## 现状（已核实，照用）

- 腕相机 = `hand_camera`（挂 `panda_hand`）；`enrollment.capture_hand_rgb(env, "hand_camera")` 抓单帧 RGB（np 数组）。
  **先确认 pillbox 场景真的挂了 hand_camera**（照 `desk_scene.py:234-243` 的挂法；场景已设 `wrist_camera=True`）。
- 路由已通（PILLBOX-01）：`is_ng` → `place_in(ng_bin_01)`；否则 `place_in(ok_bin_01)`。全 5 盒 5/5、OK 盒 4/4。
- 分拣循环骨架 = `scripts/pillbox_full_sort_demo.py`（本卡在它基础上加"中转+腕拍+叠标"）。
- 照片落盘目录：`artifacts/logs/sessions/`（LOG-ORG-01 后的 session 目录）下开一个 per-run 子目录，或
  `artifacts/images/pillbox/run_<ts>/`（gitignore 内，本地证据）。

## 目标：完整逐盒处理流程（照用户原始设想）

对**每个药盒**依次：
1. **pick** 药盒（从簇状位置）；
2. **place_on_table 到中转位**（场景中央一个固定"检视位"，放下）；
3. 机器人移动使 **hand_camera 俯视中转位** → `capture_hand_rgb` **拍一张俯拍 RGB**；
4. **保存照片**到 per-run 目录；**若 `is_ng` → 在照片上叠红色 "NG" 文字**（PIL 或 cv2 画字，
   **纯 UI 文字叠加，不是 OCR/识别**）；OK 的存原图；
5. **pick 回**中转位的药盒；
6. **place_in** 正确盒（`is_ng`→ NG 盒，否则 OK 盒）。

## 证据（写进交付段，供 Fable5 + 用户看）

- **一段完整处理循环视频**（真实仿真、有界录制、不许伪造/加速造假），能看清"取→放中转→腕拍→路由"。
- **一张照片墙**（5 张腕拍照片拼图），**ng 那张要能看到红色 NG 标**——这是用户要眼审的关键产物。

## 测试（纯单测，必须）

- **NG 叠标函数**（确定性、可单测）：给一张图 + `ng=True` → 输出在图上确有 "NG" 文字像素（如断言指定区域
  有红色像素 / 返回图与原图不同）；`ng=False` → 原图不变。
- **照片保存**：`save_pillbox_photo(...)` 落到预期路径、文件存在、命名含盒 id。
- hand_camera 挂载/可拍：`capture_hand_rgb` 在 pillbox 场景返回非 None 的 RGB（可放 slow/scene 测试）。
- `uv run pytest -q` 全绿，不回退既有测试。

## 涉及文件（预估）

改 `src/lingxi/simulation/pillbox_scene.py`（确认 hand_camera + 加中转位）；新增处理循环脚本
（扩展或新建 `scripts/pillbox_process_demo.py`）；新增 NG 叠标 + 存图工具（放合适模块，如
`src/lingxi/perception/` 或一个 pillbox 工具模块）；新增 `tests/unit/test_pillbox_photo.py`。
**不改 `ui/app.py`、不改 desk/conveyor。**

## 验收标准

1. 每盒走完"取→中转→腕拍→(NG叠标)→路由"完整流程；全 5 盒如实记录成功/失败。
2. 腕拍照片真实来自 hand_camera；ng 那张有可见 NG 标（照片墙可见）。
3. NG 叠标 + 存图有纯单测；录制有界。
4. `uv run pytest -q` 全绿；未碰 app.py / desk / conveyor。
5. 交付段附：处理循环视频路径 + 照片墙路径 + 逐盒结果 + pytest。

## 交付段（Cursor 回写）

- hand_camera 挂载确认 + 中转位坐标：
  - 已在 `pillbox` 场景实测确认 `hand_camera` 挂载成功（`scene.sensors` 含 `front_camera` 与 `hand_camera`），并且 `capture_hand_rgb(env, "hand_camera")` 可稳定返回 `480x640x3` RGB。
  - 中转检视位固定坐标：`(x=0.02, y=0.00)`，释放高度 `z=0.08`，俯视拍摄 look-at 目标 `z=0.03`（眼点 `z=0.30`）。
- 处理循环逐盒结果（取/中转/腕拍/叠标/路由 各步成败）：
  - 执行脚本：`uv run python scripts/pillbox_full_sort_demo.py`（本次产出 stamp=`20260725_105421`）。
  - `pillbox_01`（OK 路由）: pick=成功 / 放中转=成功 / 腕拍=成功 / 叠标=原图(OK) / 回抓=成功 / place_in ok_bin_01=成功。
  - `pillbox_02`（OK 路由）: pick=成功 / 放中转=成功 / 腕拍=成功 / 叠标=原图(OK) / 回抓=成功 / place_in ok_bin_01=成功。
  - `pillbox_03`（NG 路由）: pick=成功 / 放中转=成功 / 腕拍=成功 / 叠标=红色 NG / 回抓=成功 / place_in ng_bin_01=成功。
  - `pillbox_04`（OK 路由）: pick=成功 / 放中转=成功 / 腕拍=成功 / 叠标=原图(OK) / 回抓=成功 / place_in ok_bin_01=成功。
  - `pillbox_05`（OK 路由）: pick=成功 / 放中转=成功 / 腕拍=成功 / 叠标=原图(OK) / 回抓=成功 / place_in ok_bin_01=成功。
  - 汇总：全 5 盒全步骤成功；NG=`pillbox_03`→`ng_bin_01`，OK 盒路由成功 `4/4`，NG 盒路由成功 `1/1`。
- NG 叠标实现（怎么画的、单测怎么断言）：
  - 新增 `src/lingxi/perception/pillbox_photo.py`：
    - `overlay_ng_text(image_rgb, is_ng=...)`：仅在 `is_ng=True` 时使用 OpenCV 叠加红色 `"NG"`（含黑色描边），`is_ng=False` 返回原图副本。
    - `save_pillbox_photo(...)`：按 `pillbox_xx_{ok|ng}.png` 命名保存到 per-run 目录。
    - `build_photo_wall(...)`：将 5 张腕拍拼接成照片墙。
  - 单测断言（`tests/unit/test_pillbox_photo.py`）：
    - `ng=True`：输出图与输入图不相等，且检测到红色文字像素（`R>200,G<80,B<80`）。
    - `ng=False`：输出与输入逐像素相等（原图不变）。
    - 存图：文件存在、文件名含对象 id 且后缀符合 `*_ng.png`/`*_ok.png` 规则。
    - 场景腕拍：`capture_hand_rgb` 在 `pillbox` 场景返回非 `None`。
- 视频路径 + 照片墙路径：
  - 录制策略：`session.start_recording(external=False)` + `capture_every=1` + `_recording_interval_s=1/25`，依赖 `RobotSession` 有界录制缓冲，未使用无界帧列表累积。
  - 全流程视频：`artifacts/videos/pillbox/full_process_20260725_105421.mp4`
  - 单次运行 JSON：`artifacts/logs/pillbox/full_process_20260725_105421.json`
  - latest JSON：`artifacts/logs/pillbox/full_process_latest.json`
  - 5 张腕拍目录：`artifacts/images/pillbox/run_20260725_105421/wrist_photos/`
  - 照片墙：`artifacts/images/pillbox/run_20260725_105421/wrist_photo_wall.png`
- 纯单测结果 + `uv run pytest -q`：
  - `uv run pytest -q tests/unit/test_pillbox_photo.py`：`4 passed`。
  - `uv run pytest -q`：`381 passed, 58 deselected`（全绿，通过回归）。
- 遗留/待 Fable5 决策：
  - 当前脚本已完整覆盖“中转腕拍+NG叠标+路由落盒”主链路；后续若要在实时 UI 中展示 5 张腕拍及 NG 标，按任务边界应在 PILLBOX-03 落地（本卡未改 `ui/app.py`）。
