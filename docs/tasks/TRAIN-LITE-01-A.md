# TRAIN-LITE-01-A｜增量训练基础设施（Cursor 执行卡）

## 角色与边界

这是 TRAIN-LITE-01 的第一张机械开发卡。Cursor 只实现“数据准备、训练子进程、进度/结果协议、
纯单元测试”，**不接 UI、不切运行时模型、不运行正式 GPU 训练、不提交代码、不修改
`docs/handoff.md`**。Codex 后续负责 UI、重置时模型切换、真实训练和最终核验。

必须遵守：numpy<2；torch/torchvision cu126 锁定；不改依赖/锁文件；不改冻结的两场景相机、
布局或现有模型；不碰/删除 `runs/segment/*` 与 `scripts/validate_ui_sem_01_r2/r3_bins.py`；失败
不得自动重试。

## 已确认输入（以磁盘当前内容为准）

- 基线权重：`artifacts/models/desk_v4/best.pt`
- 旧类训练集：`artifacts/dataset/desk_v4_train`，类别 0..4
- 旧类独立 holdout：`artifacts/dataset/desk_v4_holdout`
- 新类数据：`artifacts/dataset/enroll_rubiks`，训练 60、holdout 20，新类原标签 id=0
- 最新 manifest：3 面、两次翻面成功、wall 65.59s、recon IoU mean≈0.973
- 最终类别顺序固定：
  `gelatin_box, banana, apple, potted_meat_can, plate, rubiks`

## 必须实现

### 1. 增量数据准备纯函数

新增合适的模块（建议 `src/lingxi/perception/incremental_training.py`），提供可单测函数：

- 校验上述输入目录、图像/标签一一对应、holdout 不混入 train。
- 构造独立工作目录，旧类标签 0..4 原样保留；rubiks 标签从 0 **确定性重映射为 5**。
- 不修改源数据；优先硬链接，失败时复制。重复调用结果确定，不能删除不属于本次 job 的目录。
- 生成 6 类训练 YAML、旧类 holdout YAML、新类 holdout YAML。
- 返回结构化 manifest，至少含源路径、样本数、类别顺序、标签重映射、seed。

### 2. 训练脚本薄封装

新增 `scripts/train_incremental.py`：

- 初始权重必须是 `desk_v4/best.pt`，禁止退回 `yolo11s-seg.pt` 从头训练。
- 参数至少包括 `--epochs`（默认 30）、`--batch`、`--workers`、`--device`、输入/输出路径。
- Ultralytics epoch callback 原子写 `progress.json`；禁止靠解析 stdout 猜 epoch。
- 状态协议固定为 `idle|preparing|training|evaluating|passed|failed`，字段至少包括：
  `state, stage, epoch, epochs, percent, elapsed_s, eta_s, message, error`。
- 进度必须诚实：训练阶段按 epoch/epochs；评估阶段可停在 95%，只有质量门通过才到 100%。
- 评估质量门：rubiks 独立 holdout 检出率 ≥0.90；旧 5 类 holdout overall mAP50 相对
  `artifacts/models/desk_v4/eval.json` 的基线下降 ≤0.05。
- 输出 `result.json`，含 `passed`、训练/总墙钟、两项实测指标、权重路径、6 类顺序、失败原因。
- 任一阶段失败：写 `failed` 和原始异常摘要，进程非零退出；**不自动换 seed/epoch/参数重跑**。

### 3. UI 将复用的线程安全状态读取器

在模块中提供只读友好的状态存储/读取接口：

- 写侧原子落盘；读侧遇到文件正在替换、暂缺或损坏时返回上一个有效快照并显式带
  `read_warning`，不得伪造成功。
- 提供从 progress/result 判断“是否有可供重置激活的 pending 权重”的纯函数；只有
  `result.passed is True`、权重存在、类别顺序完全匹配时才返回可激活。
- 不持有/访问 ManiSkill env，不调用 render/RGBD/env.step。

### 4. 测试

新增纯单元测试，至少覆盖：

- 新类 0→5 重映射，旧类不变；train/holdout 隔离；源文件不被改写。
- progress 百分比、ETA 边界与原子快照；损坏 JSON 不静默变 passed。
- 两个质量门分别失败、同时通过；失败无自动重试。
- pending 权重只在 passed+文件存在+6 类顺序精确匹配时成立。
- 训练脚本 CLI 参数可解析；用 fake YOLO/callback 或 monkeypatch 验证从 desk_v4 权重初始化，
  不加载/运行真实模型。

## 明确禁止

- 不修改 `src/lingxi/ui/app.py`、`scene/registry.py`、`world.py`、`model_detector.py`。
- 不生成或覆盖正式 `best.pt`，不启动长时 GPU 训练。
- 不增加“latest model”持久指针；服务重启必须仍默认 desk_v4，这由后续卡实现。
- 不 commit、不 push、不改任务状态文档。

## 完成输出

完成后在 Cursor 最终回复中给出：改动文件、测试原始结果、未做项、任何失败原文。另写
`artifacts/logs/train-lite-01-a/summary.json`，字段含 `status, files, tests, warnings`，便于用户
不看长日志也能判断是否结束；`status` 只能是 `done|failed|blocked`。

## Codex 核验退回项（2026-07-22，必须修正后才算通过）

独立核验结果：Cursor 原测试 21/21 通过，真实 500 旧类 + 60 新类、120/20 holdout 的
`--prepare-only` 也可执行；但发现以下问题，禁止直接进入正式训练：

1. 当前 `data_train.yaml` 的 `train` 与 `val` 都指向同一个 `images` 目录，会污染 best
   checkpoint 选择。必须在 500+60 的训练池内部按固定 seed 做**分层确定性 fit-train/fit-val**
   （旧类组、新类组分别切，建议 9:1；最终 120/20 holdout 仍完全隔离），YAML 指向两个互斥
   split 文件或目录。manifest 记录 `fit_train/fit_val` 数量和 split seed；测试验证无交集。
2. 输入校验必须验证标签 id：旧类 train/holdout 只能为 0..4；enroll train/holdout 只能为 0。
   非法或空标签立即失败，不得把异常类别静默带入六类训练。
3. `pending_weights_activatable()` 收到带 `read_warning` 的 result 时必须拒绝激活；损坏/回退快照
   即使上一份曾是 `passed=True`，也不能在重置时静默切模。
4. `prepare_manifest.json` 改用已有 `atomic_write_json()`；移除或隔离 `created_unix`，使相同
   seed/输入的语义 manifest 可确定比较。
5. 为以上四项补单测，重新跑任务卡专项与 enrollment/detector 抽检。仍不得跑 GPU、改 UI、
   commit 或 push。更新同一 `summary.json`，并把本轮原始测试输出写入
   `artifacts/logs/train-lite-01-a/review.log`。

## 正式训练 attempt 1 失败后的第二次退回（2026-07-22）

Codex 在 GPU 1 运行固定 30 epoch 命令，进程 **8.62s、epoch 0** 即失败；失败已显式保留，
不得覆盖或说成训练耗时。原始错误：

`ValueError: train: No labels found in images.cache`

日志逐帧显示 `images/old_*.png` / `images/rubiks_*.png` 不存在。原因是 split 文件写相对
`images/...`，Ultralytics 对 txt 内相对路径按进程 cwd 解析，而不是按 data.yaml 的 `path`
解析。必须修复：

1. `fit_train.txt` / `fit_val.txt` 写**绝对图像路径**（与现有 `train_detector.make_split` 一致），
   或采用已实证能被当前 Ultralytics 版本正确解析的等价格式。单测必须断言每一行
   `Path(line).is_absolute()` 且文件存在；不能只测两个 split 互斥。
2. `failed` 进度不能在 epoch 0 显示 95%。失败百分比应保留实际已完成训练进度：epoch 0 → 0%；
   epoch k → 至多训练段的 `90*k/epochs`；不得伪装成已进入评估。
3. 跑纯测试和 real-data `--prepare-only` 后，额外用当前 Ultralytics 的 dataset/dataloader
   初始化做**无 GPU、无 epoch 的格式 smoke**，证明能扫描到 504 fit-train、56 fit-val 的标签；
   若无法无 GPU 构造，则至少调用其 dataset 检查接口，禁止启动正式训练。
4. 不得重跑正式 GPU 训练；由 Codex 在修正核验后执行 attempt 2。更新 summary，并把原始结果
   追加到 `artifacts/logs/train-lite-01-a/review2.log`。
