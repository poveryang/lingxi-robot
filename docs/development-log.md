# 开发日志

## 2026-07-15 — 阶段 A：环境搭建

**服务器环境确认：**

- GPU：4 × NVIDIA GeForce RTX 3090 (24GB)，驱动 580.159.03，CUDA 13.0
- CPU：64 核；内存 125GB；/home 可用约 52GB
- OS：Linux 6.8.0-124-generic（headless，无显示器）
- Vulkan：NVIDIA ICD 就位（`/usr/share/vulkan/icd.d/nvidia_icd.json`，API 1.4.312），
  `libvulkan.so.1` 与 `libEGL_nvidia.so.0` 均存在 → 满足 SAPIEN headless 渲染条件
- Python：系统 3.10.12；项目使用 uv 管理的 Python 3.11 虚拟环境

**完成事项：**

1. 创建仓库 `lingxi-robot`（按规划书第 9 节结构；仓库名统一为 lingxi-robot，包名 lingxi）
2. 安装 uv 0.11.28，`uv venv --python 3.11`
3. `pyproject.toml` 声明依赖：mani-skill(3.x beta)、torch、pydantic、gradio、anthropic、imageio[ffmpeg] 等；
   注意：**mani-skill 强制依赖 mplib==0.1.1**，不能自行声明更高版本的 mplib
4. 编写 `scripts/check_environment.py`（6 项自检：Python/驱动/CUDA/Vulkan/SAPIEN 渲染/ManiSkill 环境创建）
5. 编写 `scripts/run_pick_cube.py`（官方 Panda 运动规划方案跑 PickCube-v1，RecordEpisode 保存视频）

**阶段 A 退出条件验证（全部达成 ✅）：**

- 环境自检 6/6 通过（Python 3.11.15 / 驱动 580 / torch 2.13.0+cu130 4 GPUs / Vulkan ICD /
  SAPIEN 3.0.3 离屏渲染 / mani_skill 3.0.1 环境创建）
- PickCube-v1 官方运动规划方案 headless 连续 3/3 成功（seed 42/43/44）
- 视频保存到 `artifacts/videos/`（RecordEpisode，512×512@30fps），抽帧人工确认画面正常

**踩坑记录：**

- 系统无 ffmpeg 二进制 → 使用 `imageio[ffmpeg]`（自带 ffmpeg 轮子）保存视频
- mplib 版本冲突：mani-skill pin 死 mplib==0.1.1，pyproject 中移除显式 mplib 依赖
- **mplib 0.1.1 与 numpy 2.x 二进制不兼容**：`mplib.Planner.__init__` 直接段错误 (exit 139)，
  已在 pyproject 中锁定 `numpy<2`（实际解析为 1.26.4）后正常

**待办（明天 07-16 正式开发日）：**

- 阶段 B：自定义 DeskCollaboration 场景（红方块/红圆柱/蓝方块/双容器/RGB-D 相机）
- 包装 pick / place_in / verify 技能与技能状态机

## 2026-07-15（续）— 阶段 B 开工前全盘审查

按"每阶段开工前重新审视计划"的原则，审查结论及计划修正：

1. **中断的并发模型必须在阶段 B 定型（最重要的修正）**。P0 #14-16 的"执行中打断"
   要求执行器不能是阻塞式函数调用：技能状态机按小步推进（每个运动段/若干 env.step
   为一步），步间检查控制标志（pause/cancel/patch）。若阶段 B 写成阻塞调用，
   阶段 D 将被迫重写执行器。→ 技能基类直接设计成可步进 + 步间控制点。
2. **持久会话与 episodic env 的矛盾**：ManiSkill 任务默认有 time limit 且按 episode
   reset；灵犀的对话是长会话、任务间不允许 reset。→ 自定义 env 关闭超时截断，
   reset 仅用于"一键重置演示"。
3. **视频录制自建**：RecordEpisode 在 reset/close 时落盘，不适合长会话交互。
   → 执行器每步抓相机帧进环形缓冲，任务结束时用 imageio 写 mp4。
4. **verify 时机**：place 后物体可能仍在下落/弹跳，需先跑若干 settle 步再做几何判定。
5. **P0 #9 与阶段 B 范围的差口**：P0 要求 5 技能，阶段 B 计划只有 3 个。place_on /
   place_next_to 与 place_in 共享框架，在 place_in 稳定后补上（B 末或 D 初），不改架构。
6. **仿真后端固定 physx_cpu**：mplib 运动规划按单场景 CPU 仿真工作，显式固定后端，
   避免 auto 在其他机器上选到 GPU 后端导致行为不一致。
7. **LLM API 连通性提前验证**：原计划阶段 C 才碰 API；若这台服务器出网受限，
   18 号才发现就晚了。→ 提前为独立冒烟测试（5 分钟），排进明天第一批。

时间预算复核：B(07-16~17) C(18~19) D(20~22) E(23~25)，26 缓冲，27 演示彩排——可行，
其中阶段 B 的 place_in 容器碰撞是最大技术风险，对策为调场景（浅容器、拉开间距）而非调算法。

## 2026-07-15（续）— 阶段 B 完成（提前于计划）

**交付物：**

- `src/lingxi/simulation/desk_scene.py`：DeskCollaboration-v1 自定义环境
  （3 可抓物 + 双容器 + 640×480 前置 RGB-D 相机；physx_cpu；确定性布局，spawn_noise 可选）。
  命名约定经截图验证：**画面左 = -y**，left_bin（灰）在左、right_bin（黄）在右
- `src/lingxi/scene/world_model.py`：真值场景图；几何判定为纯函数，可脱离仿真单测
- `src/lingxi/skills/base.py`：SkillResult + 枚举化错误码 + ControlHandle
  （步间控制点，pause/cancel 语义已具备并有单测，阶段 D 直接挂接）
- `src/lingxi/execution/session.py`：RobotSession 可步进执行器——规划一律 dry_run
  取轨迹逐步执行，每步之间是控制点；自建帧缓冲替代 RecordEpisode
- `src/lingxi/skills/core.py`：pick（含 GRASP_MISSED 内部重试一次）/ place_in
  （含 settle 后真值后验）/ verify；SKILL_REGISTRY 供阶段 C 生成 LLM Schema

**验收结果（scripts/run_scripted_demo.py）：**

- 固定种子 42 连跑 10/10 通过；变种子 5/5；红圆柱→右容器 3/3；蓝方块→右容器 3/3
- 单元测试 14 通过（场景图 9 + ControlHandle 5）；集成测试 5 通过（含 4 项前置条件拒绝路径）
- 单次任务约 168 仿真步，视频落盘正常

**遗留（按审查结论排期）：**

- place_on / place_next_to 两个技能变体：place_in 框架已稳，排阶段 B 末补齐或 D 初顺带
- LLM API 连通性冒烟测试：明天第一批
- 阶段 C 起点：歧义解析器（纯逻辑可先行）+ LLM Schema

## 2026-07-15（续）— 阶段 C：自然语言与主动询问（DeepSeek）

**LLM 选型（用户决策）**：DeepSeek `deepseek-v4-flash` 起步（能力不够再切 `deepseek-v4-pro`），
OpenAI 兼容接口；未来可能换 qwen3.7-plus/qwen3.6-flash + fun-asr-realtime + cosyvoice-v3-flash
语音栈（qwen3.7-max 只用于复杂规划/关键演示场景）。阶段 C 不含 ASR/TTS。

**完成事项：**

1. 连通性冒烟：key 有效，v4-flash/v4-pro 可用，JSON 模式正常，主演示句子一次解析正确
2. `agent/llm_client.py`：live（写穿缓存）/ cached（纯离线）双模式 → 降级 Level 2 就绪
3. `agent/schemas.py`：UserIntent Pydantic Schema（task/clarify_answer/control/chitchat/unsupported），
   LLM 只输出查询条件，不允许挑选对象
4. `dialogue/resolver.py`：确定性歧义解析（0=未找到/1=唯一/N=询问）+ 9 个单元测试
5. `agent/parser.py`：场景图注入 prompt + few-shot + 校验失败回喂重试一次
6. `dialogue/manager.py`：对话状态机 IDLE/WAITING_CLARIFICATION/READY_TO_EXECUTE，
   输出 TaskGoal 供阶段 D 消费；控制指令（pause/resume/cancel/modify）识别透传
7. `scripts/run_dialogue_demo.py`：文本对话 demo，主演示对话与规划书台词一致

**阶段 C 退出条件验收（tests/scenarios/test_stage_c.py，6/6 通过）：**

- 多对象匹配不随机执行（红色歧义 → 主动询问 → 澄清后唯一解析）✅
- 指令不明确主动询问（缺目标容器时反问）✅
- 超能力范围拒绝（"把桌子搬走"→ 解释边界 + 替代建议）✅
- 附加：pause/cancel 控制指令识别、唯一对象免澄清直达 ✅
- cached 模式离线复跑 6/6 通过（现场断网保底可用）

**成本观察**：全部开发 + 验收调用消耗 tokens 极少（v4-flash 输出 $0.28/M），
缓存命中后复跑零成本。

## 2026-07-15（续）— 阶段 D 开工前全盘审查

1. **计划生成用确定性模板，不用 LLM**。当前动作空间只有 pick/place_in，TaskGoal → 步骤序列
   是可枚举的模板展开；LLM 已在语言层完成其职责，规划层引入 LLM 只会增加不确定性。
   LLM 规划器推迟到 P1 多步复合任务。合法性校验（对象存在/技能注册/前置条件/是否已完成）保留。
2. **线程模型（本阶段核心风险）**：执行器在后台"机器人线程"独占 env.step；主线程只碰
   ControlHandle 和命令队列。场景快照由机器人线程在步间刷新到带锁缓存，供对话线程读取，
   避免跨线程读仿真状态。
3. **失败重试从技能内部上移到编排器**：pick 内部重试会吞掉"第一次没抓到"这个事实，
   而失败恢复演示需要机器人播报"第一次抓取没有成功，我会调整并重试"。技能只做单次尝试，
   编排器按错误码执行恢复策略并输出叙事。
4. **故障注入**：失败恢复演示需要可复现的失败。RobotSession 加 fault 队列，
   pick 消费 "grasp_miss" 故障强制一次夹空——现场演示一键触发。
5. **取消的安全语义**：取消时若夹着物体，执行"放回原拾取位置 → 回安全高度"，
   不做立即冻结；原位置从计划上下文取。
6. **修改的局部性**：对象未放下前改目标容器 = 局部修改剩余步骤；已进入 place 段则
   取消当前技能后仅重跑 place_in(新目标)，不整体重来。
7. **结构化日志（P0 #12）**：对话轮次 + 执行事件统一写 JSONL。

## 2026-07-15（续）— 阶段 D 完成：规划、反馈和失败恢复

**交付物：**

- `agent/planner.py`：TaskGoal → 确定性计划模板（pick / pick+place_in+verify）+
  独立合法性校验（对象存在/技能注册/已完成检测）+ patch_plan_target 局部修改
- `execution/orchestrator.py`：执行编排器——机器人线程独占 env.step，主线程只碰
  控制接口和带锁快照缓存；状态机 IDLE/EXECUTING/PAUSED/CANCELLING；
  恢复策略（GRASP_MISSED 重试叙事 / OBJECT_DROPPED 补抓 / VERIFY_FAILED 重规划 /
  其余求助）；任务级视频落盘 + JSONL 结构化日志
- `session.py` 加 step_listeners 与故障注入队列；`pick` 幂等化（已持有目标物即成功——
  修复 patch 打断后重跑 pick 撞前置检查的 bug）
- 对话层 modify 支持：解析新容器并透传 patch_target_id
- `scripts/run_demo.py`：完整闭环 demo（/fault 注入失败、/reset 一键重置）

**验收（tests/scenarios/test_stage_d.py，5/5）：**

- 主演示 E2E：歧义→澄清→计划→执行→验证，红方块入左盒 ✅
- 执行中取消：物体安全放回拾取原位（±4cm 内），回安全高度 ✅
- 故障注入失败恢复：播报"第一次抓取没有成功…"后重试成功 ✅
- 执行中改目标（"改放到右边"）：局部修改剩余计划，入右盒 ✅
- 暂停/继续：暂停后步进停止，继续后任务完成 ✅

全量回归 48/48（单元 31 + LLM 缓存 7 + 仿真 10）。E2E demo 实跑：失败恢复演示
台词完整，视频 task_01.mp4 + JSONL 日志落盘，末帧人工确认。

**遗留 → 阶段 E**：Gradio 界面（相机画面/对话/计划/状态展示）、place_on/place_next_to、
预录视频降级、演示彩排脚本。

## 2026-07-15（续）— D6：复合任务队列（用户实测反馈驱动）

用户实测发现两个缺口：一句话多任务（"把红的放黄盒子，蓝的放左盒子"）第二个子任务被丢弃；
澄清时"都移过去"不被理解。升级：

- Schema：UserIntent.tasks 数组（TaskSpec 含 all_matching）+ 澄清 select_all
- 对话管理器重写为任务队列：逐个澄清、已解析先交付、"所有/全部"展开、
  NOT_FOUND 跳过并说明；Cursor 补充 _coerce_clarification 防御层
  （关键词兜底"都移"、纠正 LLM 把澄清回答误判为新任务）+ 假 parser 单测
- 编排器计划队列：忙碌时 submit 自动排队播报，任务间顺序执行，
  失败/取消清空队列
- 验收：单元 34 + LLM 10（含用户原话三用例）+ 仿真 12（队列顺序执行、取消清队列），
  56/56 全绿；E2E 实跑用户原对话，三任务连续执行三段视频落盘

## 2026-07-15（续）— 阶段 E1：Gradio 演示界面

- `src/lingxi/ui/app.py` + `scripts/run_ui.py`：左侧机器人视角实时画面 + 状态/队列/
  场景对象面板，右侧对话 + 暂停/继续/取消/注入失败/重置按钮
- 线程安全：env.render 只在机器人线程（执行中经 capture_frame → last_frame）或
  确认空闲时调用；执行事件经线程安全队列由 gr.Timer(0.5s) 刷入对话流
- 踩坑：gradio 6.x Chatbot 移除了 type/height 参数（messages 格式已默认）
- 验证：headless 启动 HTTP 200，gradio_client 冒烟对话正常（DeepSeek 实时应答）
- 用法：uv run python scripts/run_ui.py，浏览器开 http://<服务器IP>:7860

## 2026-07-15（续）— E2：UI 体验修复 + 全链路观测日志（用户实测反馈）

四个问题的根因与修复：

1. **响应迟缓**：全局 default_concurrency_limit=1 使相机定时刷新与对话在同一队列
   排队 → 移除全局限制，各事件独立并发，对话状态用 _dm_lock 保护
2. **消息丢失**：对话记录经 Gradio 组件状态在并发事件间传递，互相覆盖 →
   改为服务端权威 chat_log（带锁），所有处理器返回全量记录
3. **画面卡顿**：0.5s 刷新（2fps）→ 0.25s（4fps），且只读 last_frame 不做重活
4. **重置后误报"手里抓着东西"**（真 bug）：env.reset 后物理接触缓存陈旧，
   is_grasping 沿用重置前状态 → RobotSession.sync_after_reset() 空转 4 步刷新接触
   + force_snapshot_refresh 丢弃执行期缓存 + 清空遗留事件队列；
   run_demo.py /reset 同步修复；新增回归测试 TestResetWhileGrasping

**全链路日志（src/lingxi/obs.py）**：JsonlLogger 单文件贯通
llm（模型/缓存命中/延迟/原始输出）、dialogue（用户原文/意图/回复/状态迁移/耗时）、
exec（事件+技能结果）、ui（按钮/重置）。UI 会话一个文件，排查时按 ts 串起完整因果链。

回归 57/57。实测对话往返 2.0s（LLM 延迟为主，缓存命中即时）。

**交互愿景记录**：最终形态语音优先（像人与人交流）。对响应延迟的治理
（本次并发修复 + LLM 缓存 + 未来 qwen-flash/流式）都是为语音化铺路；
执行叙事文本已按"可直接播报"风格设计，接 TTS 时零改造。

## 2026-07-15（续）— 修复 E2 引入的日志崩溃 + 机器人线程兜底

用户实测：UI 下任务后预览无动作。根因：E2 日志重构中 _log 把含 "kind" 键的事件
记录再以位置参数传 kind → TypeError → 机器人线程崩溃 → 状态卡死 EXECUTING、UI 冻结。

- 修复 _log 参数归一（事件用事件名，其余用记录类型）
- _run_plan 加兜底 try/except：线程内任何异常 → 记 traceback + 播报"内部错误请重置"
  + 清队列 + 回 IDLE，UI 永不冻结
- **验证盲区复盘**：当时只测了 UI 对话没走执行路径，且测试夹具不带 logger 使日志
  代码零覆盖 → 夹具挂真实 JsonlLogger，13 项仿真用例全部穿透日志路径
- 复验：gradio_client 通过 UI 下发"红色圆柱体→右盒"，plan_done 落日志，无 Traceback

## 2026-07-15（续）— E3：指代消解与状态查询（架构级，用户实测反馈）

用户实测："桌上最后一个东西放黄色盒子里"无法理解。根因是两个架构缺口，
均按全局能力修复（无任何话术特判）：

1. **解析器看不到对话历史** → DialogueManager 维护滚动对话窗口（10 条），
   每次解析注入 [最近对话]。任务级 reset 保留历史；场景重置才 clear_history
   （历史中的场景事实随重置失效）。收益：'也放进去/另一个/最后一个'类指代全局可用
2. **查询语言表达不了状态** → ObjectQuery.on_table（true=桌面上/false=容器内），
   解析器只翻译，确定性 resolver 过滤。'桌上剩下的' → {on_table:true} → 唯一解析
3. 帧率：UI 定时器 0.25s→0.15s（约 6-7fps，只读搬运，负载可忽略）

验收 61/61：新增 resolver 状态过滤单测 2、用户原话 LLM 用例 2
（状态指代 + 历史指代，DeepSeek 实测通过）。

## 2026-07-15（续）— E4：place_on / place_next_to 全链路，P0 收官

- 世界模型：half_height / is_on_top / is_next_to 纯几何判定 + WorldModel 方法
- 技能：place_on（叠放高度按双方半高计算，post_check 真值判定）、
  place_next_to（参照物四方向找空位：避开其他物体 5cm、工作区边界、容器区）
- 语言层：ActionType += place_on/place_next_to；TaskSpec.reference_query 参照物查询；
  resolve_reference（可抓物+容器，排除被移动对象）；参照物歧义走同一澄清流程
- planner 模板 + verify 新条件（object_on_target / object_next_to_target）+ 编排器叙事

**Prompt 回归攻防（验收体系的价值时刻）**：本轮 prompt 两次变更引发两个回归，
均被 LLM 验收集当场抓住——① 模型把"放"拆成 pick+place 两任务 → 提示词规则 +
管理器确定性归并（_merge_pick_place）双重防御；② 模型把"红色的东西"自行枚举成
两个具体任务（替用户做选择，破坏主演示歧义询问）→ 规则明示 + 主演示话术钉进 few-shot。

**验收 74/74**：单元 44 + LLM 15（新增叠放/旁放/参照物歧义 3 用例）+ 仿真 15
（真实执行叠放与旁放）；cached 离线复跑通过；叠放视频抽帧人工确认。

**P0 十六项全部完成** ✅（技能五件套齐：pick/place_in/place_on/place_next_to/verify）

## 2026-07-15（续）— E5：LLM 输出健壮性 + 澄清追加任务（用户实测崩溃驱动）

用户话术"都移进去，然后把剩下的放到右边去"触发解析崩溃（重试路径模型返回空串，
异常穿透到 UI）。修复分三层 + 两个能力升级：

**健壮性（三层防御）：**
1. llm_client：空/非 JSON 响应内部重试一次，仍坏抛 LLMInvalidResponse；
   **坏响应不写缓存**（否则永久复放）
2. parser：两次尝试失败统一抛 ParseError（带原因），不再泄露底层异常
3. manager 捕获 ParseError → "能换一种说法吗"；UI user_message 兜底 try/except
   （事件裸抛会导致前端静默失败）

**能力升级：**
4. 澄清回答携带追加任务：clarify_answer.tasks 排入队尾（含 _coerce 路径保留、
   与待澄清任务查重）
5. **已认领排除**（架构级）：同轮队列中前序任务认领的对象，后续任务的
   "剩下的/所有"不再匹配 → "都移进去，然后剩下的放右边"正确解析为 3 个任务
6. 澄清话术去掉括号提示（语音播报不适配），改为口语化"还是都要？"，
   文字提示挪到 UI 页头

验收 78/78（单元 47 + LLM 16 含用户原话用例 + 仿真 15）；cached 离线复跑通过。

## 2026-07-15（续）— E6：盒内空位放置 + 队列语义修正（用户实测反馈）

用户场景：红方块、红圆柱先后入左盒，圆柱验证误判失败两次后"求助"，
排队的蓝色任务被连带丢弃（暂停/继续无关，纯巧合同场出现）。

根因与修复：
1. **place_in 永远释放在盒中心**：中心已被先放入的物体占据，后放的落在它顶上，
   姿态不可控 → _free_spot_in_bin 盒内五点候选避让已占位置（全占退回中心）
2. **containment z 容差过紧**：物体落在盒内另一物体上（圆柱立方块顶中心 z≈0.08）
   语义上仍在盒内 → 上界放宽到壁沿+0.08（携带高度 0.2 不受影响）
3. **失败清空队列**：改为仅取消清空；单任务失败播报"这个任务先放一放，
   我继续执行后面的任务"后继续队列
4. **PlanAlreadySatisfied**：重规划发现目标已达成（验证曾误判）→ 按成功收尾，
   不再出现"抓出来再放回去"的循环

验收 80/80（新增：同盒双物体 2 任务连续成功；注入双故障任务失败后队列存活）。

## 2026-07-16 — 阶段 F 完成：多场景框架 + 工业流水线（常驻指令）

**交付物：**

- `scene/catalog.py`：全场景对象目录（语义元数据 + 中文名，纯数据层），
  world_model/resolver 与单场景解耦（按当前环境对象过滤）
- `scene/registry.py`：SceneSpec（场景说明注入 LLM、UI 提示、continuous 标记）+
  build_scene 统一构建（自动挂接世界推进回调）
- `simulation/conveyor_scene.py`：ConveyorLine-v1——零件池瞬移入场（CPU 仿真不中途
  建 actor）、皮带步进推进、拾取线停止 + 前后车排队、左右分拣盒复用容器构建
- 常驻指令三层：LLM 翻译（TaskSpec.standing + 场景说明提示）→ StandingRule
  （schemas，纯数据）→ 编排器监控线程（空闲步进推动世界 + 确定性规则匹配 + 自动入队）
- UI：场景下拉切换（重建会话）、监控状态/规则展示、常驻指令接入

**踩坑与修正（诊断驱动）：**

1. 移动中的零件被匹配 → 抓取位姿过期扑空 → **静止判定**（连续两周期位置不变才处理）
2. 不匹配规则的零件停在拾取线堵死产线 → 拾取区覆盖停止线+前两个排队位（x≤0.19）
3. 测试用旧 x_max=0.10 导致超时 3 分钟（实际功能 2.5s 完成）——参数改动要同步测试
4. "停止"被解析为暂停 → 提示词区分暂停（可继续）/停止（终止常驻任务）

**验收 84/84**（单元 47 + LLM 18 + 仿真 19）：
零件入场排队、一句话规则 → 连续自动分拣 3 件（6 秒）→ 蓝件不动 → "停止分拣"终止；
UI 层实测：切场景 → 真实 LLM 下规则 → 自动分拣 → 状态面板正确。
视频 task_80~82.mp4 + 终态截图人工确认。

## 2026-07-17 — 流水线循环贯通版（崩溃恢复检查点）

**背景：** 7-16 实现本节内容期间服务器内核损坏，系统重装、用户目录恢复。
所有编辑均已落盘，本次提交为恢复后的保护性检查点。

**交付物（回应"能否循环不断的流水线"）：**

- `conveyor_scene.py` 升级为工位节拍式输送：零件到达检测工位**停留 DWELL**
  接受处理；不匹配规则的零件由监控调用 `release_station()` 显式放行
  （工业 PLC 语义），**穿过工位流向线尾**"进入下道工序"；
  出线零件与入盒超时零件回收再入队 → **无限循环**，根治不匹配零件堵线
- 拾取区从 `x_max` 门限泛化为**矩形 zone**，单一配置源在
  `scene/registry.py` 的 `pickup_zone`（LLM 层不再硬编码坐标）
- 抓取合拢方向固定横跨皮带（`GRASP_CLOSING_DIR`）：零件沿 y 排队，
  手指沿 y 张开会撞 7cm 邻件（实测踩坑）；`QUEUE_GAP` 0.055 → 0.07
- 常驻规则匹配增加**静止 + 在区**双重判定，已处理零件离开拾取区
  （回收再上线）自动视为新一轮零件

**验证状态：** 崩溃前中间版本实测三红零件全部入盒（3.1s）、蓝件按相位
放行/停留/排队正确；恢复后单元测试 47/47 通过。驱动升级 535 后全量回归
**83/83 通过**（含 test_stage_f 仿真 + LLM 缓存），循环贯通版验收完成。

**环境修正（重装后）：** 驱动 apt 只到 535（CUDA 12.2），venv 原 torch
2.13.0+cu130 需 580+ 驱动无法初始化 → pyproject 增加 `[tool.uv.sources]`
固定 torch 走 cu126 索引（CUDA 12.x 小版本兼容 535），版本号不变。
另确认 /home/yjunj 是 /data/yjunj 的绑定挂载，项目/venv 实为同一份。

**流程改进：** 自本节起每个成功关键节点提交并打 tag（`stage-f` 已补），
仓库同步远端，防止再因系统故障找回数据。

## 2026-07-17 — 多规则常驻模式 + 流水线场景升级（用户实测驱动）

**背景：** 用户 UI 实测：红色分拣常驻中说"把蓝色的放到黄色盒子里"，被解析成
一次性任务 → 对皮带上移动零件规划抓取 + 监控线程照旧放行该零件 →
零件被回收瞬移出工作空间 → 运动规划对不可达位姿重试卡死执行线程 43s+。
用户定方向：常驻规则应可随时取消、可动态追加新规则。

**交付物：**

- **多规则常驻**：编排器 `_standing` 单规则 → `_standing_rules` 规则集；
  监控中 `start_standing` 热追加（同查询条件替换）；`stop_rule(query)` 停单条，
  最后一条移除后监控自然退出；只有**所有规则都不认领**的零件才放行；
  UI 状态面板展示全部规则
- **语言层**：ControlType 新增 `stop_rule`（"停止抓红色"只停一条，"全部停止"清空）；
  提示词与 few-shot 更新——**流水线场景按类放置默认 standing=true**
  （零件源源不断，一次性语义不成立；这正是用户实测踩中的解析歧义）
- **pick 可达性预检**：目标超出工作空间（xy 距底座 >0.82m）快速失败，
  杜绝运动规划对场外料仓零件的重试卡死
- **场景升级**：皮带 1.1m→2.0m、宽 0.14→0.24 加护栏，belt_step 0.002→0.0015、
  入场节拍 80→140、排队间距 0.07→0.12——观感接近真实产线；
  分拣盒外移避让加宽皮带；相机拉远覆盖全线；拾取区收窄到工位附近
  （多规则下不匹配即放行，无堵线，无需覆盖排队位）；测试改为常量推导

**验收 86/86**（新增：多规则并行分拣+停单条仿真、流水线按类放置默认常驻 +
stop_rule 解析 LLM 实测）。另修 UI 切场景竞态（已单独提交 0e8ec16）。

## 2026-07-17 — 产线常开 + 规则调整语义 + 分场景播报（用户实测驱动，验收后提交）

**流程变更：自本节起，测试全绿后须用户实测验收通过才提交。**

**交付物：**

- **产线常开**：编排器 `continuous` 模式——监控线程随会话启动，无规则也空闲
  步进推动世界（对话开始前皮带就在送料）；取消/停规则不再杀线程，产线持续
  运转；`close()` 停线并摘除快照监听；UI 重置改为重建式（与常开线程无竞态）
- **场景观感**：皮带通长 2.4m（与桌面纵深一致）×0.30 宽；零件入场 x 向随机
  散布（LATERAL_SCATTER=0.05，可达性约束内）；分拣盒外移避让
- **规则调整语义**（用户实测："现在把红色的放到黄色盒子，蓝色的放到灰色盒子"
  被当成一次性任务追问澄清；"盒子交换一下"解析失败）：
  ① 当前规则集每轮注入解析上下文——"交换/调整去向"必须知道现有规则才有语义；
  ② 一句话多条常驻规则全收（原来只取第一条），同类替换旧规则；
  ③ few-shot 补交换模式
- **分场景播报**：SceneSpec.narration（desk=detailed 逐步骤 / conveyor=concise
  每件一句结果）；concise 下过程事件（plan_started/step_*/发现/放行）只入日志
  不进对话——语音播报（阶段 H）直接复用此开关

**验收 88/88** + 用户 UI 实测通过（规则交换即时生效、对话框清爽）。

## 2026-07-17 —"拿起X→放进Y"链路两处误拦（用户实测驱动，验收后提交）

用户实测：拿起蓝方块后说"放到盒子里"，同一条链上两道断点先后暴露：

1. **resolver**：匹配时一律排除夹爪中的对象 →"没有找到符合描述的物体"。
   修复：`resolve_object` 增加 `prefer_grasped`（place 类动作夹爪中的匹配对象
   直接命中；pick 保持排除——"再拿一个红色的"应匹配没拿着的）
2. **planner**：对象已被持有则拒绝一切计划（"已在夹爪中"）——嘴上答应手上不动。
   修复：只拦 pick；place 类计划放行（计划内 pick 步骤幂等直通）

另：LLM 模型对比实测（5 话术×2 次，绕缓存）——v4-pro 与 v4-flash 均 10/10 正确，
pro 中位延迟 4.0s vs flash 2.7s → 保持 flash（延迟优先）。

**验收 91/91** + 用户 UI 实测通过。

## 2026-07-17 — 阶段 G 完成：RGBD 感知 + UI 改版 + 项目改名（用户验收通过）

**RGBD 感知（G1~G3）：**

- `perception/rgbd.py`：手动取流 front_camera（obs_mode=none，按需 capture 不拖累
  仿真）→ HSV 分割 → 掩码点云内参反投影 + 外参变换世界系 → 顶面带质心定位
  （避开"表面点当中心"系统偏差）→ 形状判别（顶面 xy 长宽比 + 占空比区分方块/
  立置圆柱/躺置圆柱）；同色最近邻真值身份关联（v1，文档标注升级路径=卡尔曼跟踪）
- `perception/world.py`：PerceivedWorldModel 与真值 WorldModel 同接口；单对象漏检
  回退真值记日志、整帧失败播报一次；viz_frame 带锁缓存供 UI
- SceneSpec.perception=groundtruth|rgbd（两场景默认 rgbd），环境变量
  LINGXI_PERCEPTION 整体覆盖（演示降级开关）
- scripts/perception_report.py：双轨误差报告——**实测桌面平均 3.4mm / 流水线 4.4mm**
- 接入踩坑：①常开模式主线程直读快照撞渲染线程→改带锁缓存；②静止判定 0.1mm 阈值
  在感知抖动下永不成立→放宽 5mm（皮带位移 12mm/周期，界限清晰）；③立置圆柱顶面
  是圆非矩形→占空比判别

**UI 改版（画面优先）：** 全局第三人称渲染相机（机械臂全身+RGBD 覆盖区/整条产线
入画）；布局＝小标题行→全局视角|RGBD 感知|状态侧栏→按钮→输入框→对话记录（可折叠）；
状态栏区块空行分隔修 Markdown 吞换行。

**项目改名**：灵犀桌面机器人 → 灵犀机器人（呼应未来移动机器人方向），
UI/README/pyproject/脚本/文档统一。

**验收 93/93** + 用户 UI 实测通过。未来方向（roadmap）：开放世界在线编号、
属性驱动操作约束。

## 2026-07-17/18 — 阶段 H 完成：语音交互（本地栈，常听 + 打断）+ UI 定稿

**选型（用户决策，延迟优先）**：本地栈——faster-whisper（3090，热启动 0.2~0.3s，
领域热词偏置修"灵犀/分拣"同音误识，VAD 滤静音）+ edge-tts（0.36s，中文自然，
免 key）。对比原计划通义云栈：省网络往返、无需 DashScope key；抽象层保留可切。

**交互形态（三轮实测迭代）**：

1. v1 按钮录音 → v2 流式常听：点一次开启，能量 VAD 停顿 1.2s 自动截句发送，
   全程无按键
2. v3 听/说解耦（用户实测：播报未完说话发不出去）——流式回调只做 VAD 截句
   （毫秒级），识别→对话→合成移入独立工作线程按序消费，播报经 tick 送前端；
   麦克风永不中断 → **执行中语音"暂停/取消"随时打断机械臂**（D 阶段中断状态机
   的语音入口）；回声靠浏览器 AEC
3. 暂停/继续/取消按钮移除（语音全覆盖），仅留注入失败/重置场景演示工具

**UI 定稿**：标题"灵犀机器人·交互自然·行为透明·灵性互动的全场景智能机器人"；
全局视角|RGBD 感知|状态侧栏 → 演示工具 → 🎤 常听 → 播报 → 文本回落 → 对话记录
（可折叠）。麦克风需安全上下文：SSH 转发 localhost（scripts/run_ui.py 文档）。

**验证**：合成语音切块喂流式入口的服务端 E2E（截句恰一次、背靠背两句按序处理、
"暂停"控制正确）；单测 50/50。环境备忘：~/.bash_profile 存在会跳过 ~/.profile
（PATH 丢 ~/.local/bin），已补 source 接回。

## 2026-07-18 — 属性系统 v1 + 五个实测修复（用户验收通过）

**属性系统（用户构想落地）**：catalog 物理属性（material/fragile/weight/stackable）
+ 桌面新增绿色玻璃杯 cup_01（玻璃→自动推断易碎）；intent=teach 对话教属性 →
运行时覆盖层，快照/LLM 可见，UI 侧栏 ⚠标记；planner 确定性冲突规则（叠到易碎/
不可承载→拒绝+替代建议、heavy 不可叠）；技能轻放模式 gentle（3 倍慢下放 +
释放高度 0.10→0.075 + 双倍稳定，place_in/on/next_to/on_table 全支持）；
感知 green HSV 段。多 Agent 接力机制：AGENTS.md（稳定约定）+ docs/handoff.md（易变状态）。

**用户实测驱动的五个修复**：

1. **能力空缺**："把盒子里的圆柱拿出来放到桌上"两次解析失败 → 新增
   place_on_table 全链路（技能找桌面空位 + 规划模板 + verify object_on_table）
2. **播报回声**：外放"收到，继续执行"被麦克风收回触发"继续"→ 播报后 12s 窗口内
   识别文本为最近播报子串即丢弃（echo_dropped）
3. **VAD 门限**：10 次空转写 → 300→450，LINGXI_VAD_RMS 可调
4. **矛盾话术**："好的我将叠放…"+拒绝同屏 → 全部目标被拒时只播风险提示
5. **"那就放旁边吧"失效**（modify 三环断链）：执行状态注入解析上下文（空闲时
   改述=新任务）+ UI 最终回复回写对话历史（拒绝理由供指代消解）+ modify
   失败诚实反馈。另：求助类事件（plan_failed）强制语音播报

**验收 105/105**（新增：属性规则单测 5、teach/叠杯拒绝/取出放桌/拒后改述 LLM
实测、轻放与取出仿真 E2E）+ 用户 UI 实测通过。

## 2026-07-18 — 感知 v2 P1：YCB 真实物品入场（用户验收通过）

方案见 docs/perception-v2-plan.md（用户批准，含视角域一致/数据存档/真实物品要求）。

- 桌面场景四件 YCB 真实扫描件：011_banana、005_tomato_soup_can（初始位太靠边致
  提升 IK 失败→内移 (0.06,0.16)）、065-b_cups（替换几何绿杯，6.2cm 夹爪开度内，
  易碎属性沿用；025_mug 10.7cm 超开度弃用）、040_large_marker（挑战件）；
  四件 pick+入盒 E2E 全过
- 语言层：ObjectQuery.category（banana/can/cup/marker…）+ resolver 匹配 +
  parser 词表与 few-shot；can/marker 不占颜色枚举（保护"红色的东西"演示语义）
- 修真 bug：resolve_reference 漏 category（"放到杯子上面"误触歧义追问）；
  拒后改述复读被拒动作 → manager 确定性方位词纠正（"旁边"↛place_on）
- world_model half_height YCB 尺寸表；测试数量断言目录化（对象增删不再脆断）

**验收 105/105** + 用户 UI 实测通过。下一步 P2：腕装相机采集（部署相机视角
分布采样）→ 仿真自动分割标注 → artifacts/dataset/ 存档。

## 2026-07-18 — 感知 v2 P2 完成（Cursor 执行 + Claude 审查补采，用户验收）

Cursor Agent 交付：腕装 hand_camera + random_layout + 分层方位采集 1200 帧
（仿真实例分割自动标注→YOLO-seg，overlays/contact_sheet/stats 齐全）。
Claude 审查发现**部署视角域缺口**（方位 [-45°,45°) 仅 11 帧——腕装臂展够不到
+x 回望位），派 Cursor 补采 free-camera 部署位标定批 300 帧 → 该扇区 311 帧，
总 1500 帧、7 类各 ~1475 实例。多 Agent 工作模式确立：Claude 统筹/方案/审查，
cursor-agent 无头执行。backlog：random_layout 长物体穿模（正式采集前修）。

## 2026-07-18 — 感知 v2 P3：自训 YOLO11s-seg（Cursor 执行，用户验收）

desk_v1 1500 帧微调：val mAP50 **0.993**；全新部署视角留出集 30 帧逐类检出率
≥93%（挑战件 marker 100%）；延迟 **8.98ms/帧**（3090）。**HSV 基线对照**（演示
核心证据）：杯 4.2%/汤罐 0%/记号笔 0% vs 自训模型全 100%——证实"纯色几何体
会误导结论"的预判，真实物品对照组价值兑现。Cursor 中途自修三坑（语法/相对
路径/BGR-RGB 传参致指标虚低），BGR 坑记入 handoff 供 P4。

## 2026-07-18 — 感知 v2 P4：自训模型部署接入（Cursor 执行 + Claude 修复，用户验收）

- ModelDetector（YOLO11s-seg best.pt，BGR 输入，conf 0.4）与 HSV 同 Detection 接口，
  类名→(color,shape) 映射对齐 catalog，associate 零改动；定位数学提炼共享函数
  （world_points_from_mask/center_from_world_points/detection_from_mask）
- 三级降级：模型（权重缺失/加载失败/连续 3 帧零检出）→HSV→逐对象真值兜底，
  感知面板标注来源；降级链拔权重自测通过
- desk perception=rgbd_model（7 类定位误差 0.9~5.5mm），conveyor 保持 HSV（模型
  未见传送带背景）
- Claude 复检修三处：①Cursor 的 fallback 日志 source= 撞 JsonlLogger 位置参数
  （每次感知快照 TypeError、执行线程崩溃、2242 条堆栈刷屏）→backend=；
  ②面板文字英文化（cv2 无中文字形）；③空间坐标移深度图侧（RGB 只留检测框+ID）
- 教训：派单验收需含"带 logger 冒烟"路径

**验收 66 单元 + stage_g/attributes 仿真 5/5** + 用户 UI 实测通过。

## 2026-07-18 — 感知 v2 P5：卡尔曼跟踪身份，清除真值关联（Cursor 接力收官）

- tracker.py：按类分组匈牙利 + 匀速卡尔曼（含速度输出，供未来运动抓取）+
  coast≤10 周期（机械臂横穿遮挡不丢身份）
- binding.py：桌面类唯一直接绑定；流水线**入料顺序绑定**（conveyor_scene
  spawn_events 只读接口，上游 PLC 入料信号的工业语义）
- PerceivedWorldModel：检测→跟踪→绑定，**真值最近邻关联删除**；真值仅剩
  夹爪本体感知/单对象兜底/评估三个正当用途
- 验收：桌面 7 类 0.9~5.5mm；流水线分拣 E2E 全程感知驱动；遮挡 identity
  稳定；单元 + slow 场景回归（含 logger 路径）

**感知 v2 全线完成**（P1 真实物品→P2 腕采→P3 自训→P4 部署→P5 跟踪），
打 tag `perception-v2`。

开放世界方案 docs/open-world-plan.md：用户否决几何门；改为低 conf 主动问询 +
高分误检口头矫正 + OVD 作语言任务兜底（先扣 YOLO 区域）；桌面/流水线均可
用 OVD；教学高光（记住→腕扫→在线训）三条入口汇合。

## 2026-07-19 — assets-v2：资产定稿 + 自训双模型 + 场景实景化

**资产**（用户点选）：桌面闭集五类（果冻盒/香蕉/苹果/棒球/绿杯）+ 魔方客座
（六面不同，为在线学习准备）；流水线挂锁/泡棉块（螺丝刀/锤子入盒易掉废弃）+
夹钳客座。红色歧义对改为苹果 vs 果冻盒，经典主演示在新资产上复活。

**模型**：desk_v3（800 帧，mAP50 0.994）、conveyor_v1（500 帧，mAP50 0.987，
HSV 对照 0%）。

**场景实景化**：程序化纹理（numpy 生成可平铺 PNG）——桌面木地板、流水线水泥地 +
橡胶带面 + 拉丝金属台；两场景渲染相机收紧构图。模型对背景变更鲁棒（未重训，
感知测试全绿）。

**四个关键 bug**（Claude 复检 Cursor 产出时发现，详见 handoff）：
①**零检出误降级**——流水线启动时零件未入视野，模型正确零检出却被判失效，
永久降级真值、模型感知整体禁用且面板冻结（用户实测发现"RGBD 不动"）；
②registry 模型路径 off-by-one 导致初始化即降级（桌面精度曾是假阳性）；
③掩码蹭机械臂致 z 虚高 167mm；④LLM 空响应重试需注入纠偏消息。

**验收**：单元 75 + slow 感知 4 全绿 + 用户 UI 实测通过。

## 2026-07-20 — 紧急修复：帧缓冲无界增长致 128GB OOM（打崩整机）

**发现**：用户报 UI 出现 `NMS time limit 2.05s exceeded`；顺藤查 dmesg 发现
**两次 OOM 击杀**（07-19 18:44 与 07-20 09:27），均为 python3/UID 1005、
各占 **128GB anon-rss**。（上次"内核崩溃重装系统"很可能也是同一原因。）

**根因**：`RobotSession.capture_frame()` 每 `capture_every`(=2) 步把一帧
640×480×3(~0.9MB) 追加进 `self.frames`，而清空只发生在**任务结束** flush_video
或 UI 空闲刷新。流水线常开模式下监控线程永不停步 `settle(8)`，当状态为
MONITORING（有规则无任务）**或浏览器页面关闭导致 UI 定时器停摆**时，无人清理
→ 实测 **3.6GB/分钟，约 35 分钟吃满 128GB**，与两次 OOM 时间线吻合。

**修复**：
1. 帧缓冲**只在任务执行期间累积**（`session.recording`，`_execute_plan` 开、
   `_flush_video` 关）——帧本就只服务任务视频，UI 实时画面用单帧 `last_frame`
2. 第二道防线：`frames` 改 `deque(maxlen=1500)`，即便逻辑再出错也硬封顶 ~1.3GB
3. `NMS time limit`：低阈值（为低置信问询保留低分框，conf=0.12）让海量候选涌入
   NMS → 加 `max_det=30`（场景至多 7 对象）把 NMS 规模钉死

**验证**：常开空转 25s 步进 3240 步，帧缓冲恒 0、进程内存 2.09GB 纹丝不动
（修复前同期 +1.5GB）；任务视频仍正常落盘（171KB）并自动停录；检测延迟
均值 24ms（含渲染取流）；全量 127/127。

**运维待办（用户侧）**：内核 5.15.0-139 已装未启用，择维护窗口重启；
Swap 仅 2GB 建议扩大。

## 2026-07-20（续）— 内存看门狗 + 运维结论

OOM 修复后加装烟雾报警器 `src/lingxi/memguard.py`：后台线程周期读 /proc 自省
RSS，>8GB 写 JSONL 告警并在 UI 对话里播报，>24GB 升级；防刷屏（同档只报一次、
回落后复位），只观测不干预，异常绝不外抛。6 个单测 + 端到端触发验证。
UI 常态基线实测 **2.2GB**。

**运维结论（推翻部分外部建议）**：①**不扩 swap**——对无界泄漏无效，只会把
"快速 OOM 击杀"变成"整机僵死、SSH 无响应"（正是用户经历的现象）；②内核
5.15.0-139 已装未启用，DKMS 已为两内核都构建 NVIDIA 535（重启风险低），但它
**不修任何现有问题**，赛后再做；③真正有效的是进程级内存墙
（`systemd-run --user --scope -p MemoryMax=24G`，无需 sudo）。

**测试踩坑**：UI 运行中跑 slow 套件会 GPU 争用（365s vs 166s），带超时的流水线
仿真测试假性失败——**跑 slow 前先停 UI**。清净环境 133/133 全绿。
