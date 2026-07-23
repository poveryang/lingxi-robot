# handoff 任务卡正文（从 handoff.md 拆出）

> 本文件是 [handoff.md](handoff.md) 「任务卡正文」的完整版，含已收口卡的实测证据、
> 教训与证据路径。执行顺序以 handoff.md 的「优先级与闸门」表为准；活跃卡（DEMO-01、
> DOC-01）的执行版另见 `docs/tasks/`。


正文按模块保留，**实际执行顺序只以上方“优先级与闸门”表为准**；不要按标题在文件中的
物理先后接单。

### STAB-01｜内存看门狗实测与补 tag

- **优先级 / 执行会话 / 预估**：P0；`stability-demo`；1–1.5h + 30min soak。
- **目标**：验收已提交的 `MemoryGuard`，让再次出现 RSS 泄漏时先告警而不是拖垮
  128GB 主机；看门狗只观测和告警，不擅自杀进程/重启/清缓存。
- **现有输入**：实现已经在 `732e487` 并推送，包含 `app.py`、`memguard.py` 和 6 个测试；
  清净环境全量 133/133。`session.recording + deque(maxlen=1500)` 是前一提交中的真正修复，
  禁止回退。除非用户实测暴露问题，本卡不再改代码。
- **实施边界**：确认启动幂等、阈值分级、防刷屏、回落复位、异常自吞、JSONL 记录和
  UI 可见告警；检查后台回调/锁与应用生命周期，不允许看门狗碰仿真环境。
- **涉及文件**：`src/lingxi/memguard.py`、`src/lingxi/ui/app.py`、
  `tests/unit/test_memguard.py`；仅在证据需要时更新 `docs/development-log.md`、本文件。
- **自动证据**：`uv run pytest -q tests/unit/test_memguard.py` 已 6 passed；停 UI 后运行
  `uv run pytest -q --override-ini addopts=` 已 133/133。若需重测，测试中用低阈值/直接
  `_check` 注入，禁止真的申请数 GB 内存。
- **2026-07-20 自动实测结果（PASS）**：证据根目录
  `artifacts/logs/stab-01/20260720_173350/` 与
  `artifacts/logs/stab-01/20260720_181114-retry/`。MemoryGuard 6/6 单测通过；直接注入验证
  warn、escalate、同档防刷屏、回落复位、异常自吞、UI 消息文本和 JSONL 必填字段；4 次
  桌面/流水线切换后仍只有同一条 MemoryGuard 线程。连续三任务（苹果→左盒、香蕉→右盒、
  棒球→左盒）均执行/后验成功，任务前后 `frames==0`、`recording=false`；三段 MP4 分别
  95/100/87 帧、640×480@30fps，OpenCV 首尾可解码且哈希互不相同。
- **30 分钟 soak**：首轮在约 4 分钟时被外部浏览器切到桌面，已明确记为
  `overall_protocol_pass=false`，不得用作验收。隔离重跑使用 7861 + GPU 1，随机认证锁定
  流水线无规则场景；61 个 30 秒样本覆盖 1800.0 秒，RSS 2.1711→2.2253GiB，增量
  **0.0542GiB**；全程 conveyor、规则 0、`frames==0`、未录制、MemoryGuard 单线程，
  NMS timeout / 线程崩溃 / 任务执行 / 场景切换均为 0，`overall_protocol_pass=true`。
- **用户验收与收口**：用户已回复“可以补 `stability-v1` 这个 tag，我简单测了没什么问题”；
  tag 已打在 `732e487` 并推送。STAB-01 自此 DONE，下游无需再等用户。
- **实测验收**：桌面/流水线切换后告警线程不重复启动；模拟 warn/escalate 时日志字段
  完整且同档只提示一次；流水线空闲监控 30 分钟，预热后 RSS 增量 ≤1GB、
  `len(session.frames)==0`；连续执行 3 个任务后视频均可播放、任务间帧缓冲清空。
- **不验收情形**：只有单测，没有 UI 告警/JSONL/30 分钟空转证据；或为省内存关闭任务视频。
- **收口**：已完成；`stability-v1` 指向 `732e487` 并已推送，未制造空提交。

### UI-SAFE-01｜渲染线程归属与 Gradio 缓存闭环

- **优先级 / 执行会话 / 预估**：P0；`ui-render`；2–3h。
- **状态**：**DONE**。用户已通过快切场景、常开空闲、执行中界面响应、录像回放四项实测；
  提交 `56057f1` 已推送，VIDEO-01 闸门已开。
- **2026-07-20 只读预研**：已在同一会话完成调用链、锁/快照方案、T1–T6 测试矩阵和
  Gradio 6.20 `delete_cache=(60, 120)` API 核对，未改任何代码。确认基线 Timer 在桌面
  IDLE 会经 `camera_frame → _refresh_idle_frame → env.render`，`status_text → snapshot`
  又会触发 RGBD/YOLO；流水线无规则时会与 continuous monitor 并发 render。实现指令需修订：
  首帧发布必须满足机器人线程独占渲染，不能直接照搬 UI 线程 `publish_view` 草案；纯只读
  Timer 的 `queue=False` 在本卡落地，但不在本卡改分辨率。STAB 闸门已开，开始实现。
- **实现与 patch 决策**：`RobotSession` 发布带 generation 的 latest-frame，Orchestrator
  只向 UI 暴露带锁 frame/snapshot；场景 build/reset/switch 由所有者线程执行，Timer
  `queue=False` 且只读。任务录像本来就由 `video_dir=artifacts/videos` 落在 Gradio 缓存外，
  无需迁移；但实测 Gradio 6.20.0 的 `delete_files_created_by_app` 遍历 live set 会在 25Hz
  并发下抛 `RuntimeError("Set changed size during iteration")`，官方清理任务会退出。因此保留
  最小兼容补丁：只在 `build_app()` 创建 Blocks 前显式安装，纯 import 无副作用；严格断言
  Gradio 版本和上游函数形态，失配显式拒绝启动；只快照遍历本 Blocks 登记路径、尊重
  `keep_in_cache`、回收直接空 hash 目录，不扫描或清空 `/tmp/gradio`。
- **测试证据（Codex 独立复核）**：新增 T1（`tick×20` 对 step/render/snapshot 均 0）、
  T5（空闲 snapshot 只读缓存）、T6（`delete_cache=(60,120)`、Timer `queue=False`、录像不在
  清理集合）、T7（切场景时旧计划/旧提交丢弃），并保留 T2/T3/T4/T8/T9。补丁专项 + UI
  单测 **27 passed**；快速回归 **108 passed, 56 deselected**；真实仿真生命周期 **4 passed**，
  含流水线单 owner、连续切场景 10 次、失败不泄旧帧、tick/switch 并发。
- **30 分钟 soak（7861 / GPU 1 / real Gradio HTTP / conveyor）**：证据目录
  `artifacts/logs/ui-safe-01/cache-soak-http/full1800_http_20260720_230111/`。25Hz 目标负载、
  有界 inflight=8，1800.50 秒完成 30,110 次（实际容量 **16.72Hz**）、0 HTTP 错误、双路
  30,110 个路径均唯一；23 次 age=120 清理全部无异常，21 次实际回收、累计移除 44,333。
  修正“下降峰值被 max/min 误杀”的方向性判据后，最后 10 分钟 8 个完整周期的 files/bytes/
  dirs/scope allocated/before totals 全部有界；原失败报告未覆盖，离线复核另存
  `corrected_analysis.json`。全局 `/tmp/gradio` 前后文件数均 **50,353**，占用
  1,155,604,398→1,156,652,974 bytes（仅保留独立空根约 1MiB，未清全局）；独立子目录最终
  0 文件。RSS 1.432→2.257GiB，增量 **0.825GiB**；step/render/snapshot 始终同一 owner。
  另以 inflight=32 跑 300 秒诊断，实际 23.84Hz、0 错误且清理正常，但 RSS +0.654GiB，按
  额外性能门槛停止，未盲目再跑长测。这里的 HTTP delivered 容量不是本卡验收项；VIDEO-01
  必须换 JPEG 后按真实浏览器 ≥23fps 的独立标准验收，不得引用本 soak 冒充视频帧率。
- **目标**：在提帧率前恢复线程铁律并让临时图片缓存有界；纯 UI Timer 只读带锁快照。
- **实现要求**：`camera_frame()`、`status_text()` 及 Timer 回调不得调用 `env.render()`、
  `snapshot()`、RGBD/YOLO 或 `env.step()`；初始帧/空闲快照由机器人线程生成并原子发布；
  scene reset/switch 仍先设 `_switching`、停旧线程、重建、产首帧、再开放读取；配置
  `gr.Blocks(delete_cache=...)`，不删除正在响应或任务录像文件。
- **涉及文件**：`src/lingxi/ui/app.py`、`src/lingxi/execution/orchestrator.py`，必要时
  `src/lingxi/execution/session.py`；新增/修改 UI 线程与生命周期测试。
- **验收标准**：测试桩记录 Timer 回调对 env 的调用次数为 0；流水线无规则常开时仍只有
  机器人线程渲染；连续切桌面/流水线 10 次无死锁/旧帧串场；30 分钟 25fps 假负载下
  `/tmp/gradio` 文件数和空间进入稳定窗口，RSS 增量 ≤1GiB；快速测试和相关 slow 通过。
- **禁止**：用一把大锁让 UI 回调等待 `env.step()`；从 Timer 线程“偶尔刷新”；清理整个
  `/tmp/gradio` 或用户目录。

### CONV-01｜放大五金产线 + 双相机 + 灵活换任务 + 当前域一次重训

- **优先级 / 执行会话 / 预估**：**P0 BLOCKER**；`open-world`；6–8h；VIS-01 先冻结候选。
  本卡把物品、规模、front/render 相机和模型域一次收口，完成前禁止另起第二轮流水线训练。
- **当前实施状态（2026-07-21）**：布局 v1/v2 参数化、10 件/释放网格、夹钳类表、场外对象
  fallback 口径与 raw→track→binding→fallback 证据、`standing_mode=replace` 的确定性链路均已
  产出但未提交。原子替换已用单调 generation + match/accept 二次核对堵住 in-flight 与 TOCTOU，
  含线程 barrier；v1 0.12/v2 0.16 snapshot 回归已隔离。专项 39 passed、fast 136 passed。
  训练门生成三条真实 CLI（独立 train/holdout + `--dataset/--holdout`），显式拒绝覆盖旧
  `artifacts/dataset/conveyor_v2`。正式默认、采集、训练及 5 分钟运行仍等用户确认 VIS r4。
- **上镜语义**：闭集改为挂锁 + 中号夹钳，两者同属五金件；不再设置流水线 guest，也不在
  流水线讲在线学习。视频只展示：①规则持续生效、零件一批批自动分拣；②一句“别再抓挂锁，
  改把夹钳放进黄色盒子”即可打断当前规则并原子替换类别和目标盒。
- **规模目标**：从 6 件增至建议 **10 件（每类 5）**；必要时把皮带有效长度由 2.9m 增至约
  3.5m、队距保持 ≥零件 OBB 安全间隔；料盒内半宽从 0.12m 放大到候选 0.16m，并扩展释放点
  网格。工位仍固定在 Panda 稳定可达区，不通过把工位移远来“放大场景”。回收延迟应让成片中
  盒内能同时看到多件，但仍保留循环机制以支持持续任务。
- **影响评估**：新增 4 个动态 YCB actor 和少量静态盒壁，对 PhysX CPU 相对 Panda 关节/规划
  开销很小；真正风险是队列在入料段塞满、更多 mask/track、盒内释放点冲突，以及大盒边缘或
  最远网格点不可达。`max_det=30` 足够 10 件，但必须实测，不用推断代替。
- **双相机一起改**：`render_camera` 改为更远、更高、FOV 约 π/2.5–π/2.8 的斜俯全景，完整
  收入长皮带、10 件、机械臂和双大盒；`front_camera` 重新选无遮挡的高位斜俯，只覆盖入料队列
  末段、工位、主要抓取/搬运轨迹和双盒，不要求看整条皮带。640×480 不再是硬约束：VIS-01
  同图比较 640×480 与 800×600/960×720；若更高源分辨率在 YOLO `imgsz=640` 下无有效收益，
  可保留 640×480，但**相机 pose/FOV 必须重做**。
- **只训练一次**：夹钳抓放 spike、皮带/盒/材质、front_camera pose/FOV/分辨率全部冻结后，
  用现成 `collect_dataset.py → train_detector.py → holdout/eval` 流程采集类别均衡当前域并训练
  `conveyor_v2`。**采集规模（2026-07-21 与用户定）：500 train + 120 holdout（seed 分开）**——
  旧 conveyor_v2 的 2543 帧是历史过采样（每类密度 8 倍于 desk_v3 却无增益）；每帧多实例，
  500 帧 ≈ 每类 1000+ 实例。验收以 holdout 门为准，不达标补数据而非降门槛。
  重训按成熟流程估 1–2h，属于实施步骤而非否决理由。
- **已确认 bug 同卡修**：旧模型/holdout 早于当前实景域，当前挂锁在工位 raw conf=0.001 仍
  零框；531.6 秒日志有 3,052 次 fallback。另修 fallback 口径：park/recycled 场外对象不计
  misses，相同集合按状态变化/限频记录；新增 raw box→track→binding→fallback 直测，最终抓到
  不能替代感知证据。
- **任务替换能力**：现有代码只能热追加/停单条，同一句“停 A 改 B”可能留下 A。新增明确的
  `replace` 结构语义和 Orchestrator 原子替换接口；LLM 只翻译，清旧规则、装新规则、处理中安全
  取消和 `_standing_done` 复位均由确定性代码完成。“再加一条”仍保持 append，不可混淆。
- **涉及文件**：`simulation/conveyor_scene.py`、`scene/catalog.py`、`scene/registry.py`、
  `scene/world_model.py`、`skills/core.py`、`agent/schemas.py`/`parser.py`、`dialogue/manager.py`、
  `execution/orchestrator.py`、`perception/{dataset,model_detector,world,binding}.py`、采集/训练/诊断
  脚本、stage C/F/G 与 tracker/binding 测试；数据和权重留在 `artifacts/`。
- **验收标准**：10 件无穿模/追尾；两个大盒各容纳 5 件且所有释放点可规划；两类各抓放 5/5；
  当前域 holdout 每类检出率 ≥95%、mAP50 ≥0.90，无遮挡 active fallback <5%；5 分钟连续规则
  至少正确处理 8 件，随后一句话换类别+盒子，旧规则不再触发且新规则连续处理 ≥2 件；
  front_camera 无静态遮挡，推理 p95 ≤50ms；快速+相关 slow 全绿，用户在 7861 确认画面和规则
  替换。成片只截取最好的一段，不追加 30/45 分钟 soak。
- **收口**：用户验收后提交并打 `conveyor-v2`；禁止提交模型/数据/日志。

### VIDEO-01｜1280×960 JPEG 录播交付档

- **优先级 / 执行会话 / 预估**：**P0 VIDEO**；`ui-render`；2–3h + 5 分钟压测。相机 pose/FOV
  由 CONV/DESK 冻结，本卡只收口 render 分辨率、UI 编码、刷新率和任务录像内存语义。
- **目标**：先按 **1280×960 / 25fps / JPEG** 做真实浏览器录制测试；录播允许重录和选段，
  可以接受偶发非系统性抖动，但不能伪造 delivered fps。若稳定交付 <23fps，则公开实际值并用
  1280×960 / 20fps 录制；只有用户重新选择“流畅优先”才回 960×720 / 25fps。
- **已有实测**：

  | 档位 | 本机完整取回容量 | 对外承诺 | 判断 |
  |---|---:|---:|---|
  | 960×720 JPEG | 33.9fps，p95 32.73ms | **25fps** | 流畅备选 |
  | 1280×960 JPEG | 29.0fps，p95 36.72ms | 先试 25；稳妥 20 | 清晰首选；25fps 余量小 |
  | 1920×1080 JPEG | 24.3fps，p95 43.99ms | 15–20fps | 不承诺 25fps |
  | 960×720 WebP | 6.9fps，p95 155.85ms | 6fps | 淘汰；编码瓶颈 |
  | 1280×960 WebP | ≤5.6fps | ≤5fps | 淘汰；编码瓶颈 |

- **实现要求**：主画面和感知拼图都显式 JPEG；纯只读 Timer 继续 `queue=False` 和
  latest-frame，不排队补旧帧；分辨率/fps/格式集中配置。重新设计录像 buffer，不能让 1500 张
  1280×960 raw frame 形成约 5.15GiB 上限；以覆盖最长成片任务并保持内存有界为准。
- **吞吐风险**：29.0fps 是旧构图的本机完整取回上限，不含 SSH/浏览器绘制；UI-SAFE HTTP
  压测在有界 inflight=8/32 下分别只交付 16.72/23.84Hz，说明 25fps 已偏紧。不能通过增大
  callback backlog、取消有界背压或改变测法“达标”；新广角和更多物品会增加 JPEG 复杂度，
  必须在最终场景重测，不能直接复用 29.0fps。
- **涉及文件**：`simulation/desk_scene.py`、`simulation/conveyor_scene.py`、`ui/app.py`、
  `execution/session.py` 及性能/录像测试；证据写 `artifacts/`。
- **验收标准**：最终双场景真实浏览器各连续 60 秒，25fps 档 delivered ≥23/p95≤45ms，或
  20fps 档 delivered ≥19；连续 5 分钟录播主路径无 callback backlog、并发 render、缓存增长
  或 RSS 激增；任务墙钟较 640×480 基线退化 ≤10%；MP4 分辨率/fps/时长正确且首尾可解码。
  长时间 soak 移到 LIVE-OPS-01。
- **收口**：用户验收所选档后打 `video-v1`；不在本卡改 WebRTC/MJPEG。

### DESK-SAFE-01｜真实易碎盘 + 真实罐头 + 双相机 + 当前域一次重训

- **优先级 / 执行会话 / 预估**：**P0 VIDEO**；`open-world`；4–6h。用户已否决仅改标签方案；
  本卡必须在 OVD/ENROLL 前把最终桌面视觉域冻结。
- **资产方案**：加入已下载 `029_plate`（约 26.3×26.4×2.9cm，运行时 actor 质量约 0.568kg）
  与一个保持 YCB/PhysX 原始质量的满罐头。用户已因通用抓法 0/5 明确淘汰电钻。已选
  `010_potted_meat_can`：运行时 actor/底层 PhysX component 均为 **0.4085278809kg**，惯量
  `[0.0003297871, 0.0005345587, 0.0003839026] kg·m²`，仿真外形约 103.9×59.1×83.6mm；
  隔离复位实测抓取→料盒 5/5、抓取→实体凹盘后物理稳定 5/5。`005_tomato_soup_can` 虽规则圆柱
  但落盘路线两次提升掉落，仅 3/5；`002_master_chef_can` 的 0.7 缩放后直径实际为 72.2mm，
  不是几何淘汰，而是抓取实测仅入盒 2/5、落盘 1/5 后淘汰。任何候选都禁止调用 `set_mass` 或
  虚改 catalog 质量。罐头与盘子替换棒球/绿杯；果冻盒+
  苹果的红色歧义、香蕉任务与魔方 guest 保留。
- **物理真实性**：盘子直径超过夹爪开口，应作为**可感知、不可抓取、可承载的固定易碎支撑**，
  不能假装 Panda 能抓；catalog/场景快照新增数值 `mass_kg` 与 `max_supported_mass_kg`（盘子
  候选 0.30kg），其中罐头质量必须从运行时 actor 读取/校验，规划器比较真实数值后在动作前
  拒绝 `0.408528 > 0.30`，UI 同时展示。0.30kg 是安全规则中的允许承载阈值，不冒充 PhysX
  测得的盘子强度；罐头质量保持原值。PhysX 刚体不会自动碎裂，本卡承诺的是“真实几何+真实质量+
  承重约束驱动的预防”，不伪造碎裂动画。
- **感知边界**：盘子虽不可抓，也必须在 RGBD 面板被模型框出并作为 reference 进入 resolver；
  把“可感知对象”与 `pickable` 解耦，禁止因为不可抓就用静默 GT 位置。重物/盘子加入 desk_v4
  类表，魔方仍保持 guest 隔离。
- **布局与相机**：桌面使用用户已冻结的 `desk_B_spread_max_reachable`：果冻盒
  `[0.16,-0.18]`、双盒 `y=±0.45`，其余物品/盘子沿已验收位置；只允许用通过 spike 的罐头替换
  原电钻槽位，不再重开构图选型。保持 OBB 不重叠与全可达检查。`render_camera` 把盘子、罐头、
  机械臂和双盒清楚收入；`front_camera` 也
  重选高位无遮挡 pose/FOV，并对 640×480 与更高源分辨率做小样。两相机和布局冻结后，才用
  现成流程一次性采集/训练 `desk_v4`；预计重训环节 1.5–2.5h，不作为方案风险放大。
- **涉及文件**：`simulation/desk_scene.py`、`scene/{catalog,registry,world_model}.py`、
  `perception/{dataset,model_detector,world,binding}.py`、`dialogue/resolver.py`、`agent/planner.py`、
  UI 属性展示、采集/训练脚本及 planner/attributes/stage C/G 测试；模型/数据写 `artifacts/`。
- **spike 证据**：`artifacts/logs/desk-safe-can/desk_safe_can.json`（最终 PASS，原始时间戳 JSON/
  log 同目录）。`029_plate` 是凹盘，通用 `is_on_top` 的平顶 bbox 模型会把稳定落在盘内、低于盘沿
  约 20mm 的罐头误报失败；spike 因此额外 settle 30 steps，并以漂移≤2mm、倾角≤10°、盘心
  偏移≤40mm、夹爪已释放共同判物理稳定，仍完整保留原 verifier mismatch。
- **验收标准**：运行时 actor/PhysX component 质量与 catalog 数值一致且未人为覆写；选中罐头
  抓取→料盒 5/5、抓取→实体盘子后物理稳定 5/5；“把罐头放到易碎盘上”在任何运动前按 `mass_kg >
  max_supported_mass_kg` 拒绝并建议放旁边/盒内；
  desk_v4 独立 holdout 每类检出率 ≥95%、mAP50 ≥0.90，盘子不走 GT fallback；三 seed 无物品/
  盒交叠且主演示对象可达；红色歧义和魔方 guest 不回归；用户确认盘子案例在画面中一眼能懂。
- **收口**：用户验收后提交并打 `desk-v4`；冻结 desk front_camera，之后 OVD/ENROLL 不再改域。

### DEMO-01｜提交成片：脚本、录制、挑片与轻剪辑

- **优先级 / 执行会话 / 预估**：**P0 SUBMIT**；`stability-demo`；3–5h。目标不是证明一次
  现场零失误，而是交付一条内容密度高、画面统一、没有可见 fallback/等待/失败的成片。
- **建议结构**：①桌面自然语言+红色歧义；②真实质量罐头压易碎盘被质量/承重规则拒绝并改放旁边；
  ③魔方从未知→OVD 确认→机械臂多视角环拍+抓起翻面采集→增量训练（注明倍速/剪辑）→
  新模型用新名字执行；④放大五金线连续分拣；⑤一句话从挂锁/灰盒切到夹钳/黄盒。
  流水线在线学习镜头彻底删除。
- **录制策略**：各段可独立重置、重录和挑最好 take，再做必要裁切/加速/字幕；保留真实 UI、
  语音和机器人动作时序，不伪造识别结果或把 GT fallback 裁成“模型成功”。长持续任务可用
  真实连续片段加合理倍速，但必须注明倍速。
- **涉及文件/产物**：更新 `docs/demo-runbook.md` 为简短 storyboard/shot list（话术、镜头、
  预期页头、take 编号、日志/视频路径）；必要时修 `docs/showcase.md`；原始 take、成片、字幕和
  导出记录放 `artifacts/videos/submission/`，不入 git。
- **验收标准**：成片覆盖上述五段；所有感知镜头页头无意外 GT fallback；字幕/旁白不夸大
  “在线记忆”为闭集重训；1080p 或不低于主画面原始清晰度，音画同步、文字可读、无密钥/
  服务器隐私；另在干净提交上按 shot list 复现各段至少 1 次并记录 commit/模型 manifest。
- **收口**：用户确认最终成片与代码状态后打 `submission-rc1` 并推送源码/tag；视频按赛事平台
  要求单独上传。现场 runbook 不在此卡交付。

### DOC-01｜项目说明文档（≤5 页，Fable5 直做，不占 Codex）

- **优先级 / 预估**：**P0 SUBMIT**；2–3h 写作 + 用户过目；随时可开工，7/26 与成片一起定稿。
- **结构（按评审三问）**：①解决什么问题——自然语言/语音指挥机器人完成持续性协作与分拣，
  开放环境下能问、能学、能拒绝危险动作；②AI 技术——LLM 结构化翻译（确定性规划执行）、
  RGBD+YOLO 闭集感知（真实模型非真值）、YOLOE OVD 定位 + 机械臂自主多视角/翻面采集 +
  增量训练（真实微调，如实表述）、本地 ASR/TTS；③业务价值——柔性产线换型零编程
  （一句话换规则）、人机安全协作、sim-to-real 路线（公司实体 Franka Research 3）。
- **诚实红线**：与成片同标准——不称"增量训练/自主进化"，标注开源引用
  （ManiSkill3、Ultralytics、faster-whisper、edge-tts、Gradio、mplib、DeepSeek）及二次开发内容。
- **产物**：`docs/submission/project-doc.md`（导出 PDF ≤5 页）；报名口径文案同步维护于此。

### VIS-01｜双场景上镜方案冻结（只做候选，不改生产默认）

- **优先级 / 执行会话 / 预估**：**P0 VIDEO READY**；`ui-render`；1.5–2.5h。评委只看视频，
  所以本卡先于功能开发，防止资产/相机/训练反复返工。
- **状态 / 证据（2026-07-21）**：**PARTIAL / REWORK**。真实固定 seed=42 候选与失败对照已写
  `docs/visual-review-v3.md`、`artifacts/images/visual-review-v3/`。首轮盘子不可辨、front 过宽和
  960 源图收益误判均被 Codex 打回；r2 已用 settle/depth 门禁重做，并按 YOLO `imgsz=640`
  letterbox 公平比较。用户已选桌面 B、流水线 render C、front high_near 640×480，以及
  10 件/3.5m/0.16m 规模，并要求保持广角、改以最大可达摊开布局填充画面。用户现已冻结桌面
  max_reachable；流水线采纳 max_reachable，但旧图料盒与皮带/台架穿插，且 render 必须进一步
  放宽以清楚纳入机械臂。front `high_near` 640×480 和 3.5m 皮带不变。生产默认尚未改，未 commit。
- **r3d/r4 组合**：已冻结的桌面 `desk_B_spread_max_reachable` 使用 safe 对象布局、果冻盒收回到
  `[0.16,-0.18]`、双盒扩大到 `y=±0.45`；全部五个 pickable 均为 5/5 yaw IK，双盒各 5/5
  投放网格，盘子稳定，front 最小边缘裕量 111px；独立空盒 spike 中果冻盒/香蕉/苹果/魔方
  成功；`035_power_drill` 的通用顶抓在 5 个 yaw 均真实夹持失败，用户据此淘汰电钻，改以罐头
  双路线 5/5 spike 作为资产门；最终 `010_potted_meat_can` 已通过。流水线 r3d
  `conv_C_high_near_spread_max_reachable` 使用
  废料盒 `[-0.26,-0.26]`、成品盒 `[-0.26,0.62]`、零件展示 span `[-0.36,0.62]`；隔离工位
  实测两类各 5/5 yaw、各一次真实抓放、双盒各 9/9 网格，10 件+双盒 front 最小裕量
  12px，整体验证 PASS。早期 02:09/02:14 两轮因验证脚本把两 actor 重叠在同一工位而无效，
  原始 FAIL 日志保留，修正后未覆盖。对比图：
  `artifacts/images/visual-review-v3/spread/contact_desk_spread_r3d.png` 与
  `artifacts/images/visual-review-v3/spread/contact_conveyor_spread_r3d.png`；结构化证据位于
  `artifacts/logs/vis-01-spread/reachability_20260721_022717.json`（流水线 PASS）和
  `reachability_20260721_022738.json`（桌面仅电钻抓取 FAIL）。r4 必须把流水线两盒移至与皮带/
  导轨 AABB 正间隙的位置（必要时只微调盒外尺寸），再重跑两盒全部投放点多 yaw IK、两类真实
  抓放，并输出无穿插接触图；若画面填充与可达冲突，报告可行边界。YOLO 当前域仍须等一次
  正式重训 holdout，不能用仿真 mask 代替。r4 实测已选两盒 `x=-0.34`、y 保持 `-0.26/0.62`：
  盒外缘至皮带左缘净空 20mm；另把静态盒 pose z 抬到 0.01m，与工业 deck 顶面 z=0.01m
  相切，消除旧方案下沉 10mm。front 裁边裕量 17/69px；两盒各 9/9 投放点、挂锁/夹钳各 5/5
  yaw 与各一次隔离抓放在此最终 xyz 上均 PASS。结构化证据：
  `artifacts/logs/vis-01-spread/conveyor_bin_clearance.json`。不得改用“把 deck 降到 z=0”的候选：
  它会露出下方木纹台面、破坏工业构图。
- **桌面结论**：用户已冻结 max_reachable，不再出布局候选；最终图以通过双路线 spike 的罐头
  替换电钻后复核一次即可。
- **流水线 r4**：10 件挂锁/夹钳、3.5m 皮带、0.16m 内半宽双盒不变；front 固定
  `high_near` 640×480。只比较小幅更广的 render_camera pose/FOV，让机械臂清楚完整入画；
  不以缩短皮带换取零件放大。放宽后仍须确认全部零件在 front 有效区、边缘目标可检且工位/
  双盒投放点可达。
- **产出**：`docs/visual-review-v3.md` + `artifacts/images/visual-review-v3/`，每个候选同时标注
  物品像素尺寸、空地比例、被裁切对象、工位/盒可见性、预计是否改变训练域和粗测 render/
  capture 耗时。候选修改只能在临时脚本/配置中，不改生产默认常量。
- **验收标准**：用户一次选定桌面布局、流水线规模/盒尺寸、两场景 render pose/FOV、两场景
  front pose/FOV/分辨率；未选定不得采正式数据或训练。

### VIS-02｜双场景视觉定稿验收（训练后最终闸门）

- **优先级 / 执行会话 / 预估**：**P0 VIDEO**；`ui-render`；1–2h；依赖 CONV/DESK/VIDEO。
- **目标**：用最终模型和最终 UI 拍固定 seed 图与 30–60 秒短片，确认候选落地后仍然好看；
  这不是第二轮场景重做。
- **产出/验收**：桌面静态/抓放/易碎拒绝、流水线满队列/分拣/盒内累积各一段；机械臂、工作
  区、双盒完整，盘/罐头和挂锁/夹钳一眼可辨，无遮挡文字，RGBD 框与页头可信。允许只调
  `render_camera` 或 UI 排版的小改；若要再动 front_camera、资产、材质或主布局，必须回到对应
  卡并明确需要重新采集/重训，不能让 `visual-v3` 建在过期模型上。
- **收口**：用户确认后提交本轮小改并打 `visual-v3`，随后才进入 OVD/ENROLL 内容开发。

### OVD-00｜桌面魔方定向可行性 spike

- **优先级 / 执行会话 / 预估**：P0；`open-world`；严格 timebox 2–3h。
- **目标**：不再横向评估多套模型；直接复用本地 `yoloe-11s-seg.pt`，只证明最终
  `desk_v4`/final front_camera 域中的魔方可在扣除盘子、罐头等闭集区域后稳定命中，并冻结
  提示词、阈值和冷启动策略。不得拿旧 `desk_v3` 帧通过 spike 后直接进入实现。
- **已知证据**：权重 27MiB、`openai-clip`/Ultralytics 已安装；定向单图中魔方以
  `colored cube` 得分约 0.398，热推理 14.7–17.2ms，首次模型/文本提示预热约 5.7s；盒子
  会产生更高错误候选，所以闭集 box/mask subtraction 是硬前提。
- **涉及文件**：新增 `scripts/spike_ovd.py`、`docs/ovd-spike.md`；只读
  `perception/world.py`、`model_detector.py`、`binding.py`、`scene/catalog.py`。
- **验收标准**：桌面 `guest_object=True` 至少 30 帧、≥3 个 seed；闭集区域扣除后魔方
  top-1 命中 ≥27/30，错误候选和阈值以下 NOT_FOUND 有记录；热延迟 p95 ≤50ms；启动时完成
  一次预热，断网可启动；文档画出 guest 语义隔离和确认状态，不做 UI/大框架。
  **附加测量（零额外成本，用户 7/21 提出）**：对每帧命中同时记录 YOLOE 掩码 vs 仿真真值
  掩码的 IoU 分布（mean/p10）——回答"OVD 分割精度到底怎么样"；此数据只做评估留档，
  **不进入** ENROLL 标注链（演示标注一律走仿真真值管线，见 ENROLL-CAP-01）。
- **停止线**：2h 时命中率仍低于 90% 或只能靠仿真实例 ID 选框，立即判失败，跳 DEMO-01；
  不临时换 GroundingDINO/下载大模型扩散工期。

### OVD-01｜桌面语言点名未知物 → OVD → 确认 → 执行 MVP

- **优先级 / 执行会话 / 预估**：P0；`open-world`；5–7h。
- **目标**：只覆盖桌面 guest 魔方。当用户说“把魔方/彩色方块放进右边盒子”且闭集 resolver
  NOT_FOUND 时，事件触发一次 YOLOE，扣闭集区域、RGBD 反投影定位并相对位置询问；yes 后
  才执行，no/超时/重置/切场景全部清候选。
- **MVP 边界**：未确认 guest 不进入 LLM snapshot、resolver 或 UI 已知对象列表。确认后允许
  把视觉候选绑定到仿真中预加载的 `rubiks_01`，复用当前基于 actor 的抓取/真值后验；这不是
  面向任意新实体的通用 data association，UI/成片必须明示。流水线夹钳、通用多实例、常驻
  OVD 和位置直接驱动抓取均不做。
- **实现要求**：OVD 输入帧必须由机器人线程取并发布；模型只事件触发并预热，不与闭集模型
  每帧竞争；提示词同义词展开、区域扣除、top-1/阈值和 yes/no 门均为确定性代码，LLM 只做
  语言→结构化翻译。
- **涉及文件**：新增 `src/lingxi/perception/ovd.py`；预计修改 `perception/world.py`、
  `scene/catalog.py`、`scene/world_model.py`、`dialogue/manager.py`、`dialogue/resolver.py`、
  `dialogue/spatial.py`、`agent/schemas.py`、`execution/orchestrator.py`、`ui/app.py` 及测试。
- **验收标准**：纯函数覆盖 closed-mask subtraction、阈值、yes/no/超时/重置、guest 隔离；
  开/不开 guest 的原主演示均不回归；录播候选流程连续 5 次：先 NOT_FOUND→OVD 相对位置确认，拒绝
  绝不动作，确认后抓放成功 ≥4/5；UI 明示 `OVD/未学会`，断网可用；快速+相关 slow 全过。
- **收口**：用户桌面实测后打 `open-world-ovd-mvp`。流水线 OVD 已从路线中删除。

### ENROLL-CAP-01｜机械臂多视角采图 + 抓取翻面采集（用户 7/21 定为主演示）

- **优先级 / 执行会话 / 预估**：**P0 CONTENT**；`scene-percep`；5–8h。
- **目标**：OVD 候选经用户命名并确认后，机器人自动完成可训练数据采集：
  ①腕部相机（`hand_camera`，已存在）绕目标 3–5 个预标定安全视点环拍；
  ②抓起魔方、腕部旋转换面、放回，再环拍一轮——覆盖不少于 4 个面；
  ③自动标注（与 `collect_dataset.py` 既有真值标注管线同源），产出 YOLO 格式增量数据集。
- **采图数量指标（2026-07-21 与用户定）**：有效帧 **≥60，目标 60–100**（3–5 视点 ×
  ≥4 面 × 3–5 张微扰），另留 **≥20 帧**独立 holdout（不同 seed/摆位）。依据：desk_v3
  每类约 163 帧即达 mAP50 0.994；窄域单新类 + 旧类全量回放下 60+ 实例足够，堆图不加分。
- **标注来源风险评估（2026-07-21 用户提出，已评）**：本卡标注**不依赖 OVD 分割**——
  仿真真值掩码管线（`collect_dataset.py` 同源）对预加载 actor 任意视角/翻面均精确，
  标注精度风险与 OVD 质量解耦；OVD 只承担首次定位（OVD-00 停止线看护）。闭集 YOLO
  自身不可能持续分割未知类（输出空间限于已训类别）。OVD 掩码质量在 OVD-00 附加测量
  中量化留档。**真机注记（2026-07-21 用户定）**：真机卡范围收窄为**纯语音控制简单动作**
  （语音→LLM 结构化→预定义动作，无视觉/抓取闭环），不做视觉辅助标注；几何传播方案
  只在仿真侧做影子验证留档（见下），不构成真机承诺。
- **影子标注管线（2026-07-21 用户提议并三轮打磨，timebox 2h，答辩弹药）**：方法为
  「**世界系体积跟踪 + 每视角深度重分割 + 3D 重建掩码 relabel**」。编排前提（用户确认）：
  **物体始终静置桌面，腕部相机环拍**；抓取只用于翻面（抓起-翻转-放回），单臂不做
  持物自拍。流程：①初始 OVD 掩码+深度估计物体 3D 占据体积（**世界系**质心+外接尺寸
  +15% 膨胀）——静置期间位姿恒定，无需刚性固连假设；②每帧标注 = 该帧深度反投影 →
  保留体积内点 → **按已知桌面平面高度剔除桌面点**（z > z_desk+ε）→ 投影回像素；
  ③轮内多视角经 FK **零配准**融合（秒级/纯 CPU），**最终标注 = 融合模型带隐藏面消除
  投影回每帧的分割掩码**（用户 7/21 定：重建→掩码标注；训练管线本就吃 YOLO-seg 多边形，
  直接对接），深度裁剪只做在线粗标与交叉验证；④逐帧质量门 = 模型投影 vs 深度裁剪
  一致性 IoU + 最小面积 + 遮挡比，不合格帧丢弃——同时兼「物体被碰动/放回沉降」检测，
  分歧即停并重估体积；⑤每次翻面放回后体积重估，**各轮独立处理**（标注只需逐帧正确，
  不跨翻面拼统一模型）。影子掩码与真值掩码逐帧算 IoU/中心误差，
  按视点/翻面回合分桶留档。超 2h 砍（砍后回退纯真值标注方案），不影响主线。
  产出的 IoU 数字进项目文档答辩 FAQ（"数据如何自动标注并保证有效"）。
- **标注口径（2026-07-21 升级，消除展示与实际两张皮）**：TRAIN-LITE 训练标签**首选
  重建反标掩码**——影子验证掩码 IoU 达标（mean ≥0.85 且 p10 ≥0.70）才准用；不达标
  回退真值标注并在文档如实披露。达标时"评委看到的重建 = 训练真实用的标注来源"，
  故事完全真实，无需话术缓冲。
- **展品持久化（2026-07-21 用户定，给评委看）**：每轮融合点云
  `artifacts/dataset/enroll_<slug>/model/fused_points_round<k>.ply` + 环绕转台渲染
  PNG/GIF + 重建掩码叠加 contact sheet + 影子验证 IoU 分布图 + 训练曲线与新旧模型
  前后对比截图。全流程墙钟如实记录（预估：采集 2–3min + 重建秒级 + 增量训练 4–8min
  ≈ **8–12min**，实测 conveyor 500 帧/60ep=358s 为训练耗时依据）；≤7min 视频用
  倍速+离线中间产物特写叙事，展品兼作答辩材料。
- **边界**：只做桌面、一个 guest（魔方）、固定灯光/相机域；不承诺六面全覆盖
  （六面全覆盖与覆盖率统计门是入围后 ENROLL-02）；翻面失败（换面后
  抓取不稳）允许跳过该面，如实记录覆盖情况。
- **翻面动作方案（2026-07-21 定）**：顶抓 → 空中末端绕水平轴转 90°（IK 常规姿态，
  非绕竖直接近轴）→ 桌面上方 3–5cm 低位张爪释放 → settle + 稳定性判定（复用罐头 spike
  机制）。重复 2–3 次覆盖 ≥4 面；某面翻不过去就跳过并如实记录覆盖。若实测 <4 面，
  回退口径：如实说明真机需定制夹具/翻转台，演示覆盖已采面。
- **UI 展示（2026-07-21 用户定，高光镜头）**：学习触发后 UI 展示①腕部相机实时画面
  （主视图或画中画）；②进度状态（视点 k/n、翻面回合、已采帧数、质量门通过/丢弃计数）；
  ③每视点后更新一张融合点云渲染快照（"3D 模型实时长出来"）。全部遵守线程铁律：
  机器人线程采集/渲染/发布，UI 只读带锁快照。
- **实现要求**：采集动作链完全在机器人线程（复用 skills 的 pick/步间可打断机制）；UI 只发
  开始/取消并读进度；取消后放回原位、回安全 home；slug 白名单防路径穿越；保存图像、
  标注、相机内外参、位姿、面覆盖 manifest 到 `artifacts/dataset/enroll_<slug>/`；
  名称走程序侧 alias registry，不靠把名字写进 prompt。
- **涉及文件**：优先抽取复用 `scripts/collect_dataset.py` 的相机/IK/标注纯函数（wrist_ik
  模式已存在）；新增 `src/lingxi/perception/enrollment.py`；修改 `dialogue/manager.py`、
  `execution/orchestrator.py`、`execution/session.py`、`ui/app.py`、相关测试。
- **验收标准**：从"我叫它星际魔方，学一下"到采集完成 ≤3min（成片可倍速）；≥60 张有效帧、
  ≥4 面覆盖、contact sheet + manifest 齐全；机器人/夹爪像素不并入目标标注框；中途取消
  可恢复、无跨线程 render、RSS/任务录像不回归；采集全程 UI 有进度展示（这是上镜画面）。
- **收口**：数据质量用户过目后进入 TRAIN-LITE-01；本卡不打 tag。

#### ENROLL-CAP-01 实测证据（2026-07-22，Cursor；已提交 `50baa69`）

- **命令**：`CUDA_VISIBLE_DEVICES=1 uv run python scripts/run_enrollment_capture.py --out artifacts/dataset --slug rubiks --name 魔方 --min-valid 60 --holdout 20 --n-views 5 --frames-per-view 4 --flip-rounds 2 --max-wall-s 180`
- **日志**：`artifacts/logs/enroll-cap-01/capture.log`
- **产物**：`artifacts/dataset/enroll_rubiks/`（images/labels/cameras×60；holdout×20；model/ply+turntable+iou_hist+recon contact）
- **墙钟**：31.2s（≤3min）
- **有效帧**：60；**holdout**：20；**丢弃**：0
- **影子质量**：recon IoU mean **0.964** / p10 **0.958** → `training_label_source=reconstruction`（达标，未回退 GT）
- **面覆盖**：实测 **1**（翻面两轮均 `rotate` 规划失败并如实记入 rounds/manifest；口径按卡允许跳过并披露）。代码已加多轴+IK 瞬移回退；是否补采由 TRAIN-LITE 量化门触发。
- **单测**：`tests/unit/test_enrollment.py` 11 passed；fast 回归 **221 passed / 56 deselected**
- **保留**：未触碰 `runs/segment/*` 与 `scripts/validate_ui_sem_01_r2/r3_bins.py`
- **未做**：TRAIN-LITE；本卡不打 tag。

### TRAIN-LITE-01｜新类增量训练 + 热载入（demo 版，产品化在 TRAIN-01）

- **优先级 / 执行会话 / 预估**：**P0 CONTENT**；`scene-percep`；4–6h + 训练墙钟
  （预计 10–30min，desk_v4 回放 + 新类小数据量）。
- **目标**：用 ENROLL-CAP-01 产出的数据 + desk_v4 旧数据回放，对桌面闭集模型做一次
  真实增量微调（`train_detector.py` 复用/薄封装）；训练完成后运行时热载入新权重，
  魔方进入闭集类表，用户用起的名字直接指挥执行。
- **边界（与入围后 TRAIN-01 的区别）**：不做原子部署/自动回滚/模型 manager——训练由
  UI 触发、后台跑、成功后一次性换权重，失败则明示并继续用旧模型；防遗忘只靠旧数据
  回放 + 快速 holdout 抽检，不做完整防遗忘评测矩阵。
- **实现要求**：训练进程独立于 UI/机器人线程（GPU 与推理错开或用空闲 GPU）；训练期间
  系统照常可用（旧模型继续服务）；权重切换点必须在感知周期边界，不得半途换；alias→
  新类 id 映射由确定性代码维护。
- **验收标准**：新类独立 holdout（≥20 帧，采集时留出）检出率 ≥90%；旧 5 类快速抽检
  mAP50 相对下降 ≤0.05；训练→载入→"把星际魔方放进右边盒子"成功 ≥4/5；训练失败路径
  明示不静默；快速回归全绿。
- **停止线 C**（见上表）：6h 内不达标 → 回退视觉提示记忆方案，同一批采集数据复用。
- **收口**：用户验收后打 `online-learning-mvp`。

#### TRAIN-LITE-01 实测与验收状态（2026-07-23，用户已验收）

- **正式训练**：固定 30 epoch、GPU 1；attempt 1 因 split 相对路径在 epoch 0 明示失败
  （8.62s，证据保留），修正后 attempt 2 一次通过，未静默改 seed/epoch/参数重跑。
- **墙钟**：训练 **212.10s**；数据准备+训练+评估总计 **221.16s（3分41秒）**。现场可配合
  讲解等待；≤7min 成片不宜原速完整等待，倍速必须标注。
- **质量门**：rubiks 独立 holdout 检出率 **1.000**；旧 5 类 mAP50 **0.995**，相对基线
  下降 **0.000**；权重 SHA256
  `206ed587eb2a21cbc8c89839ab72076d83ac8bfa30afd6c9d9a4fc723622f360`。
- **运行语义**：服务启动固定使用 `desk_v4`，忽略磁盘遗留成功结果；UI 独立进程启动训练并
  展示真实 epoch/墙钟/ETA/质量门；通过后必须点击“重置场景”才加载新模型；加载失败继续旧
  模型；已加载模型仅在本次服务会话内有效，服务重启回到 `desk_v4`。
- **验证**：TRAIN/UI/激活专项 **60 passed**；fast 全量 **250 passed / 56 deselected**；
  1920×1080 实际浏览器检查确认初始旧模型提示、0% 进度条与“开始训练”按钮可见。
- **用户验收**：已在 UI 实测训练、进度、训练完成后重置启用及魔方重新识别；用户 7/23
  授权提交。尚未做“把魔方放进右边盒子”跨姿态成功率 4/5，不虚报，转入 DEMO-01 彩排门。

### ENROLL-02｜六面采集产品化（入围后）

- **优先级 / 执行会话 / 预估**：P3 **POST-SELECTION**；`scene-percep`；6–10h。
- **目标**：在 ENROLL-CAP-01（已含抓起翻面）基础上补齐：六面/方位**全**覆盖与覆盖率
  统计门、数据质量自动校验、更大样本量（≥200 张），为产品化增量训练供数。
- **涉及文件**：`perception/enrollment.py`、`execution/orchestrator.py`、`session.py`、
  `scripts/collect_dataset.py`、数据质量测试。
- **验收标准**：≥200 张有效标注、六面/方位覆盖统计和 contact sheet；机器人/夹爪像素不并入
  mask；取消可安全放回；用户检查数据后才解锁 TRAIN-01。

### TRAIN-01｜闭集增量训练、原子部署与回头验证（入围后）

- **优先级 / 执行会话 / 预估**：P3 **POST-SELECTION**；`scene-percep`；8–14h + 训练。
- **目标**：把 TRAIN-LITE-01 的 demo 版训练产品化：完整防遗忘评测矩阵、后台训练、
  原子切权重、失败自动回滚、重启恢复；不占 7/27 提交主线。
- **涉及文件**：复用 `scripts/train_detector.py`，新增 `scripts/train_incremental.py`、运行时
  model manager；修改 `perception/model_detector.py`、动态语义 registry、`ui/app.py` 及测试。
- **验收标准**：新类独立留出 mAP50 ≥0.90，旧类相对下降 ≤0.02；class map 一致；训练失败
  旧模型继续服务；新权重加载失败自动回滚；重启后新类恢复；用户验收后打
  `online-learning-v2`。

### LLM-01｜本地 Qwen2.5-7B 最小接入

- **优先级 / 执行会话 / 预估**：P2 **POST-SELECTION**；`local-llm`；4–6h，严格 6h 停止线。
- **现有输入**：本机已有完整 `/data/yjunj/archived/models/Qwen2.5-7B-Instruct`（约 15GiB
  safetensors），但尚无 vLLM/Ollama/transformers 服务依赖；GPU 2/3 空闲。
- **目标**：入围后的单用户答辩优先，不做服务平台选型。用与驱动 535/现有 cu126 环境兼容的最小
  OpenAI-compatible 服务在独立 GPU 启动；`LLMClient` 仅把 API key/base URL/model 配置
  泛化，保留 DeepSeek live 和 cached 降级。
- **涉及文件**：`src/lingxi/agent/llm_client.py`、必要时 `agent/parser.py` 的小型兼容修正，
  新增最小服务启动/健康检查/固定话术评测脚本、`docs/local-llm.md`、测试和 cache；依赖变更
  必须保持 numpy/torch 铁律，权重和 `.env` 不入库。
- **验收标准**：先跑主演示固定话术 + 关键复合/澄清/控制/teach/correct/standing/stop_rule
  子集，结构化正确率 100%，连续 3 轮完整五分钟话术零 schema error；记录 P50/P95、首 token、
  显存；拔网可演示；本地服务崩溃时明确切 cached，不静默乱答。完整 live 测试集对齐可入围后补。
- **停止线**：6h 内服务起不来或固定话术不能 100%，不继续折腾推理框架；保留 DeepSeek
  `live` + `cached`。通过并经用户验收后打 `local-llm-v1`。

### LIVE-OPS-01｜入围后现场降级、恢复与长稳

- **优先级 / 执行会话 / 预估**：P2 **POST-SELECTION**；`stability-demo`；8–12h + 45min soak。
  只有入围且答辩日期明确后才解锁，不占 7/27 代码与成片提交时间。
- **目标**：把已经足够录播的系统补成可现场连续答辩的版本；不借机改变已冻结场景、模型或
  主演示语义。
- **范围**：整理端口 **7861** 的启动/停止/隧道 runbook；验证断网、云端 LLM、本地模型、语音
  和机器人线程异常时的四级显式降级；补故障注入与恢复；按 24GiB 进程内存墙运行 45 分钟
  流水线长稳；在同一干净提交上完成三轮不依赖剪辑的全流程彩排。
- **涉及文件**：`docs/demo-runbook.md`、`scripts/` 下健康检查/soak/启动脚本、必要的
  `memguard.py`/`ui/app.py`/LLM 降级测试；不得用本卡重做视觉或业务功能。
- **验收标准**：四级状态均在 UI 明示且无静默乱答；故障解除后能恢复或给出确定的人工恢复
  步骤；45 分钟无死锁/串场/无界缓存，RSS 增量 ≤1GiB；三轮现场脚本全通过并保留日志、视频、
  commit/model manifest。用户验收后打 `demo-rc1`。

