# PACKAGE-04｜语言触发质检流程 + 实时逐件记录（Cursor 执行卡）

> 归属会话：**「场景/仿真」类会话**（`--resume` 复用 PACKAGE-01/02 会话）。
> 需求出处：REQ-01 收尾缺口——**处理循环目前只活在脚本里，UI/对话无法触发**。
> 用户已定：**入口固定为语言（说话/文字），不做按钮**——交互入口固定、能力靠语言展开，才体现灵活性。

## 缺口说明（本卡要补的）

`scripts/package_full_sort_demo.py` 的处理循环是**独立脚本**：自建 env、跑完退出、写 JSON。
后果是 UI 里切到 package 场景后：说什么都不会启动质检；右侧面板（PACKAGE-03 已做）
因为 orch 上没有 trace 数据，**永远显示占位**。本卡把这条链接起来。

## 角色与边界

写代码 + 单测 + 出证据，回写交付段。**不 commit、不改 handoff 正文。**
不放宽 `numpy<2`、不碰 torch 源、不改 desk/conveyor 冻结场景、不改模型/相机。
**本卡尽量不碰 `ui/app.py`**（面板已就绪，只需数据流进 orch）；若确实必须改，只允许在
`_status_from_orch` 内，且不得触碰 Timer / `queue=False` / 帧率 / 布局骨架。

## 🔒 线程铁律（最重要）

**机器人线程独占 `env`**。质检循环必须在**机器人所有者线程**上执行——照 `orchestrator` 既有做法
（`start_standing` / `submit` 那条路径），**绝不可从 UI 线程直接跑 pick/place 或抓 RGBD**。
UI 只读带锁快照。**录制/记录必须有界**（守两次 128GB OOM 教训）。

## 参照范式（照抄，勿另造）

流水线的**常驻规则**就是"一句话 → 常驻任务 → 编排器在机器人线程持续执行"的现成范式：
- 对话侧：`dialogue/manager.py` 的 `_start_standing`、`standing_rules` 字段（`DialogueTurn`）。
- 编排侧：`execution/orchestrator.py` 的 `start_standing(rule)`（`:448`）、`_standing_rules`（`:109`）、
  常驻匹配与逐件处理循环。
- 质检流程与之高度同构：**逐件处理直到处理完/被叫停**。

## 目标

### 1. 语言触发（固定入口，不加按钮）
用户在 package 场景说 **"开始质检" / "开始检查这些包装" / "把这些包装检一遍"** 等 → 
**确定性**识别为"启动包装质检"任务 → 交给编排器在机器人线程执行。
- **守"LLM 只翻译"铁律**：LLM 只把话翻成结构化意图；**是否触发、怎么执行由确定性代码决定**。
- 也要能**叫停**（"停" / "停止质检"）——复用既有取消/停止常驻的路径。
- 场景不对时（如在 desk 说"开始质检"）给确定性拒绝话术，不要静默。

### 2. 循环搬进运行时（核心）
把 `scripts/package_full_sort_demo.py` 的**逐件处理逻辑**抽成**可被编排器调用的模块函数**
（放 `src/lingxi/execution/` 或 `src/lingxi/skills/` 下合适位置），脚本改为薄壳调用它（保持脚本仍可跑）。
每件流程不变：pick → 放检视平台 → 腕拍 → NG 叠标 → 存图 → 取回 → `place_in` 正确盒。

### 3. 实时逐件记录（用户已定：计数实时跳）
**每处理完一件就立刻把该件记录 append 到 orch 上的有界列表**（如 `orch.package_trace_records`，
`deque(maxlen=...)`），供面板读取。**不要等全部处理完再一次性写**——用户要计数实时跳。
- 面板已在读 `orch.trace_records` / `package_trace_records`（PACKAGE-03 已实现），
  **属性名要对上**；对不上就在本卡对齐（优先改这里，别改面板）。
- 记录结构沿用 `package_trace`：`{id, object_id, is_ng, result, routed_bin, photo_path}`。
- 有界：`maxlen` 取够（如 64），别无条件累积。

## 测试（纯单测，必须）

- **触发解析确定性**："开始质检"类说法 → 识别为质检任务（mock 掉 LLM，喂已解析意图即可）；
  场景不对 → 确定性拒绝。
- **记录实时性**：模拟处理 3 件，断言每件处理后 orch 上记录数**递增**（1→2→3），不是最后一次性出现。
- **记录有界**：超过 maxlen 后长度不再增长。
- **面板读得到**：构造带记录的假 orch，`_status_from_orch` 输出含对应 PKG id 与计数（可复用
  `tests/unit/test_package_panel.py` 的构造方式）。
- `uv run pytest -q` 全绿，不回退既有（尤其 `test_ui_*`、`test_package_*`、流水线常驻相关测试）。

## 证据（交付段）

- **一段 UI 可复现的说明**：在 package 场景说哪句话能启动、说哪句能停。
- 一次运行时循环的真实记录 JSON（含逐件 id/结果/路由）。

## 验收标准

1. 在 package 场景**用一句话**能启动质检、能叫停；场景不对有确定性拒绝。
2. 循环在**机器人线程**执行（不得从 UI 线程碰 env）；有界记录。
3. **每件处理完即时可见**（单测证明记录递增），面板计数因此实时跳。
4. 脚本仍可独立跑（薄壳复用同一模块）。
5. `uv run pytest -q` 全绿；未碰 Timer/queue/帧率/布局；未改 desk/conveyor。

## 交付段（Cursor 回写）

- 触发链路（用户说什么 → 哪个确定性判据 → 编排器哪个入口 → 机器人线程怎么跑）：
  - `DialogueManager._handle_package_process_intent` 新增了“口述工序”确定性解析：句子命中质检语义词（如 `逐个/一个个/挨个/质检/检查/拍照记录/直接分`）后，解析为结构化工序：
    - `{"staging": <None|inspect_platform_01>, "each": true, "inspect": <photo|none>, "route": {"ng": <container_id>, "default": <container_id>}}`
  - 解析结果封装到 `StandingRule(mode="package_qc", process=...)`，沿用既有 `standing_rules` 提交链路（无需新增 UI 按钮/入口）。
  - `Orchestrator.start_standing` 识别 `mode=="package_qc"` 后走 `_start_package_qc`，并在 `_run_package_qc` 线程里调用运行时循环；该线程设置 `self._owner_tid`，所有动作都在机器人所有者线程执行，UI 线程不碰 `env` / RGBD。
  - 场景守卫：非 `package` 场景触发同样话术会确定性拒绝（明确回复“当前不是成品包装质检场景”）。
  - 停止守卫：`停/停止质检` 复用既有 `control.cancel` → `checkpoint` 取消链路。
- 逐件记录写入点与有界策略（属性名、maxlen）：
  - 运行时模块新增 `src/lingxi/execution/package_runtime.py`，`run_package_qc_cycle(...)` 抽出了脚本逐件流程，支持编排器复用。
  - 每件完成后立即执行 `trace_append(dict(row["trace_row"]))`（实时，不批量）。
  - 编排器侧 `_append_package_trace_record` 把记录写入 `package_trace_records: deque(maxlen=64)`，并同步镜像到 `trace_records` / `package_trace_rows`（对齐面板读取字段）。
  - `_status_from_orch` 扩展为接受 `deque`，确保面板可直接读有界缓存。
- 与流水线常驻范式的复用点/差异：
  - 复用点：入口仍是“对话产出 standing 规则 → orchestrator 入口 → 机器人线程执行”；取消/状态机沿用既有控制面。
  - 差异点：`package_qc` 不是“监控+匹配触发”的持续分拣规则，而是“单次启动后逐件批处理”的固定循环；因此 `start_standing` 在该模式下直接启动专用执行线程 `_run_package_qc`，不进入 `_standing_loop` 规则匹配。
- 单测结果（含"记录递增"那条）+ `uv run pytest -q`：
  - 新增 `tests/unit/test_package_qc_trigger.py`：
    - 同一工序 3 种说法解析为等价结构（平台中转 + 拍照 + NG 路由）。
    - `"逐个质检"` 解析为 `staging=None`。
    - `"NG 放左边那个盒"` 能把 `route.ng` 解析为 `ok_bin_01`（经 resolver）。
    - `"NG 放桌子上"` 触发确定性澄清/拒绝，不静默默认。
    - 非 package 场景确定性拒绝。
  - 新增 `tests/unit/test_package_runtime_records.py`：
    - 模拟 3 件处理时回调计数递增 `1→2→3`（证明逐件实时写入）。
    - `staging=None` 路径断言不调用平台中转逻辑（执行路径不经平台）。
    - 编排器有界缓存断言：超过 64 后长度保持 64，并同步到 `trace_records/package_trace_rows`。
  - 更新 `tests/unit/test_package_panel.py`：新增从 `package_trace_records`（deque）读取展示断言。
  - 全量回归：`uv run pytest -q` 结果 `396 passed, 58 deselected`。
- UI 可复现说明（启动/停止各说哪句）：
  - 说法 1：`把包装盒放到中间平台，逐个质检，NG 放 NG 盒`  
    效果：`staging=inspect_platform_01, inspect=photo, route.ng=ng_bin_01`。
  - 说法 2：`逐个质检`  
    效果：`staging=None`（无平台中转，抓起后手持拍照再直接路由）。
  - 说法 3：`逐个质检，不用拍照直接分，NG 放左边那个盒`  
    效果：`inspect=none, route.ng=ok_bin_01`。
  - 停止：`停` / `停止质检`。
- 遗留/待 Fable5 决策：
  - 当前“口述工序”解析为保证确定性，采用规则解析 + resolver 目标消解；若后续要扩大语言覆盖（更复杂从句/跨句省略），建议决定是否引入“LLM 仅翻译结构化工序 JSON + 确定性校验器”的双层机制。

---

## 用户追加（2026-07-25）——触发口径升级：**口述工序**，不是固定命令词

> 用户原话："我可以说'**把包装盒放到中间平台，逐个质检，NG 放 NG 盒**'，它就能识别到
> '放中间平台'、'质检'（拍照）、分类。"

**这比固定短语「开始质检」更强，是本卡应达到的口径**：用户**口述一整套工序**，系统从一句话里解析出：
1. **中转位** = 中间平台（`inspect_platform_01`）；
2. **逐个** = 对全部 6 件循环处理（常驻/批处理语义）；
3. **质检** = 在平台上腕拍留档（+ NG 叠标）；
4. **分类路由** = NG → NG 盒，其余 → OK 盒。

**要求**
- 仍守"LLM 只翻译"：LLM 把这句话译成**结构化工序意图**（中转位/是否逐个/是否拍照/路由规则），
  **判定与执行一律确定性代码**。
- **不要写死整句匹配**。同义表达要能吃下（如"逐个/一个个/挨个"、"质检/检查/拍照记录"、
  "NG 放 NG 盒/次品放灰盒"）。做不到全覆盖没关系，**但不得退化成只认一条硬编码句子**。
- **参数可变才是卖点**：至少支持**路由目标可换**（"NG 放左边那个盒"）与**是否拍照可选**
  （"不用拍照，直接分"）。实现不了的变体要**确定性拒绝或澄清**，不得静默按默认跑。
- 结构化意图建议形态（可调，但要能表达上述四要素）：
  ```
  {staging: inspect_platform_01, each: true, inspect: photo, route: {ng: ng_bin_01, default: ok_bin_01}}
  ```
- 单测相应加：**同一工序的 2–3 种说法**都能解析成等价结构；**换路由目标**能反映到结构里；
  无法支持的变体给确定性澄清/拒绝。

### 追加二（同日）——**每个要素都可省略/可指定**

> 用户原话："我也可以直接说'**逐个质检**'（不再放中间平台），指定 **NG 放任意盒**。"

这条明确了上面结构化意图的**每个字段都是独立可变的**，不是一个整包命令：

| 要素 | 省略时（默认） | 可被用户指定 |
|------|----------------|--------------|
| `staging` 中转位 | **无中转**：直接 pick → 拍照 → 路由（"逐个质检"即此） | "放到中间平台"→ `inspect_platform_01` |
| `each` 逐个 | — | "逐个/一个个/挨个" |
| `inspect` 质检动作 | 拍照留档（+NG 叠标） | "不用拍照，直接分" → 不拍 |
| `route.ng` NG 去处 | `ng_bin_01` | **任意容器**："NG 放左边那个盒/放 OK 盒旁边那个" |
| `route.default` 其余去处 | `ok_bin_01` | 可指定 |

**要求**
- **无中转位路径必须真的可跑**："逐个质检"= 抓起 → **就地/在手上**完成腕拍 → 直接 `place_in` 目标盒，
  **不经平台**。若腕拍在"手持状态"下取景不佳，可退为"抓起后移到固定拍照位再拍"，
  **但不得偷偷放到平台上**（那就违背用户这句话了）。实现选择写进交付段。
- **NG 去处解析走既有确定性容器解析**（复用 resolver 的容器匹配，别为此写死映射表）；
  指到不存在/不是容器的目标 → **确定性澄清或拒绝**。
- 单测补：**"逐个质检"（无 staging）** 解析出 `staging=None` 且执行路径不经平台；
  **"NG 放<另一个盒>"** 能把 `route.ng` 解析成该容器 id。
