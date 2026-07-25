# PACKAGE-05｜把「质检」降为一等动作原语，拆掉专用模式（Cursor 执行卡）

> 归属会话：**「场景/仿真」类会话**（`--resume` 复用）。这是一张**架构纠偏卡**。
> 用户原话："所有的元素都要符合第一性原理……'质检'跟其他动作一样，也是一个具体的动作；
> 所有指令都要能分解到底层，而不是额外新增各种规则。"

## 背景：PACKAGE-04 的做法是错的（本卡纠正）

PACKAGE-04 给质检造了**一套专用旁路**：`TaskSpec.process` 定制字典
（`{staging, each, inspect, route}`）+ `mode="package_qc"` + `_handle_package_process_intent`
专用意图分支 + `_PACKAGE_QC_*` 关键词表 + 编排器专用启动路径。

**这违反第一性原理**——它把一个动作包装成了"模式"。后果就是用户报的三个问题：
- 说"逐个质检"却**被放进盒子**（因为路由被焊死在专用流程里）；
- **"不用拍照"这个开关本身是多余的**（拍照就是质检这个动作，不是它的参数）；
- 换个说法就得改规则表。

## 目标：`inspect` 成为与 pick/place 平级的动作

### 1. 加一个动作原语（替代整套专用模式）

`ActionType` 加 **`INSPECT = "inspect"`**，语义**只有一件事**：

> **对目标物体做腕拍留档**（拍照 + NG 叠标 + 写一条追溯记录）。
> **不含**移动到平台、**不含**放进任何盒子、**不含**路由判断。

配套一个 `inspect` 技能，与 `pick`/`place_in` 同一层注册与派发（找到现有
`ActionType → 技能函数` 的派发点，照抄同样的方式挂进去，**不要另开分支**）。
技能内部复用已有的 `package_photo`（腕拍/叠标/存图）与 `package_trace`（追溯记录）。

### 2. 删掉旁路（务必删净，不是留着不用）

- `schemas.py`：删 `TaskSpec.process` 字段与相关注释；
- `manager.py`：删 `_handle_package_process_intent`、`_looks_like_package_qc_phrase`、
  `_PACKAGE_QC_TRIGGER/EACH/STAGING/NO_PHOTO_MARKERS` 四张表、`mode="package_qc"` 的构造；
- `orchestrator.py`：删 `_start_package_qc` / `_run_package_qc` 专用启动路径与 `mode=="package_qc"` 分派
  （质检改由**常规计划执行**走，和别的动作一样）；
- `package_runtime.py`：**保留可复用的单件处理函数**（拍照/记录），但**删掉"整套流程编排"**那部分——
  编排现在由通用计划器 + 多任务组合完成。`scripts/package_full_sort_demo.py` 相应改为**组合原语**的薄壳。

### 3. 靠既有组合能力表达工序（不新增语法）

| 用户说 | 应分解为 |
|--------|----------|
| **逐个质检** | `TaskSpec(action=inspect, all_matching=true)` —— **就这一步，绝不放盒** |
| 质检这个包装 | `TaskSpec(action=inspect, object_query=...)` |
| 把包装盒放到中间平台，逐个质检，NG 放 NG 盒 | 多任务组合：`place_on(平台)` + `inspect` + 条件 `place_in`（用既有多任务/常驻机制表达） |
| ~~不用拍照~~ | **该概念取消**——拍照即质检；不想拍照就别说"质检" |

- **"逐个" 用既有的 `all_matching`**（`schemas.py:73` 已存在），**不要新造 `each` 字段**。
- **没说放盒就不放**：`inspect` 单独出现时，计划里**不得**自动附加任何 place。这是本卡最重要的验收点。
- 条件路由（NG→某盒）若一句话表达不了，**宁可让用户分两句说**，也不要为它新造专用语法；
  若能用既有多任务/规则机制表达就用既有的。做不到的部分**在交付段说明**，交回 Fable5，别硬造。

## 测试（纯单测，必须）

- **`inspect` 是独立动作**：`TaskSpec(action=inspect)` 产出的计划**只含质检一步**，
  **断言不含任何 place/pick-into-bin 目标**（针对用户报的 bug）。
- **`逐个质检` → `all_matching=true` 且不放盒**。
- **旁路已删净**：`grep` 断言或导入断言——`TaskSpec` 无 `process` 字段、`manager` 无
  `_PACKAGE_QC_*`、`orchestrator` 无 `package_qc` 分支。
- **组合工序**仍可表达（放平台 + 质检 + 路由），或在交付段说明哪部分需分两句。
- 逐件记录仍**实时**写入有界 deque（保留 PACKAGE-04 的这一优点，别退回批量写）。
- `uv run pytest -q` 全绿；不回退既有（`test_ui_*` / `test_package_*` / 对话与流水线测试）。
  **PACKAGE-04 遗留的、与专用模式绑定的测试该删就删**（它们测的是要被拆掉的东西），
  但**用户可见行为的测试要保留并改写**。

## 边界

不 commit、不改 handoff 正文、不放宽 `numpy<2`、不碰 torch 源、不改 desk/conveyor/模型/相机。
**本卡不碰 `ui/app.py`**（UI 问题由 PACKAGE-06 处理）。线程铁律不变：执行走机器人所有者线程。

## 交付段（Cursor 回写）

- `inspect` 技能的注册/派发点（与 pick/place 同一处的证据）：
- 删除清单（逐项确认旁路已删净）：
- "逐个质检" 的实际分解结果（贴计划结构，证明不含 place）：
- 组合工序怎么表达的；哪部分需要用户分两句说：
- 单测结果 + `uv run pytest -q`：
- 遗留/待 Fable5 决策：
