# DIALOG-04｜低置信先确认、再升级 OVD（且不重复问已否决候选）（Cursor 执行卡）

> 归属会话：**「对话/世界状态」类 Cursor 会话**（`--resume` 复用 DIALOG-01/02 的会话）。
> 需求出处：需求池 **REQ-11**。
> 注：`DIALOG-03`（"返回原处"执行链路）编号已预留给需要仿真验证、待用户在场的那张卡；本卡先行。

## 角色与边界

写代码 + 单元测试 + 出证据，回写「交付段」。**不 commit、不改 `docs/handoff.md` 正文。**
不放宽 `numpy<2`、不碰 torch 源、不改场景相机/布局/模型。跨任务架构决策交回 Fable5。

**铁律**：确认层的**触发判据、已否决去重、话术全部是确定性代码**；parser/LLM 不参与判断（LLM 只翻译）。
线程模型不变：对话侧只读带锁快照。

## 现状（已排查，勿重复）

- `perception/model_detector.py`：已按两档阈值分流——`conf >= CONF_EXEC` 进正常检测；
  `CONF_LOW_MIN <= conf < CONF_EXEC` 进 **`last_low_conf`** 低置信列表。**低置信数据已具备。**
- `dialogue/manager.py`：已有 **`WAITING_OVD_CONFIRM` + `_ovd_candidates` / `_ovd_index` +
  最多三次 yes/no + `clear_ovd`**，以及 UI 只读通道 **`ovd_ui`**。"一个个询问"的循环**已建好**。
- `perception/world.py`：`confidence` 已进检测/快照结构。
- `dialogue/target_guard.py`：既有歧义澄清——**不要与之打架**。

## 已定（用户 2026-07-24 拍板）

1. **阈值复用现有 `CONF_EXEC` / `CONF_LOW_MIN`，不新造阈值。**
   **第一步先核实这两个常量的实际值并写进交付段**，确认用户举例的 **0.60 确实落在 `[CONF_LOW_MIN, CONF_EXEC)`**。
   **若不落在 → 停下、报告 Fable5，不要擅自改常量。**
2. **已否决候选：本次解析回合内排除；新指令重置**（允许用户改主意）。
3. **确认预算：低置信确认单独一次，不计入** OVD 既有"最多三次"额度。
4. **UI 必须高亮**：发问时通过既有 `ovd_ui` 只读通道把该低置信候选框出/标出，否则用户无法回答"哪个"。

## 目标：确定性升级阶梯

用户指令的目标类目，在当前场景按下列**确定性**顺序处理：

| 情况 | 行为 |
|------|------|
| 有高置信命中（`conf >= CONF_EXEC`） | **照常执行**（现状不变），不进确认层、不调 OVD |
| **无高置信、但有低置信命中**（`CONF_LOW_MIN <= conf < CONF_EXEC`） | **新增确认层**：确定性发问"我不太确定，那个是<类目>吗？" + `ovd_ui` 高亮该候选。**绝不调 OVD** |
| ↑ 用户答"是" | 按该低置信候选执行，产出正确 goal |
| ↑ 用户答"不是" | 把它加入本回合 `rejected` → **再升级 OVD**，枚举时**排除 rejected**，逐个 yes/no（沿用既有循环与三次额度）|
| 高、低都无命中 | **维持现状**：直接上 OVD（不变）|

## 期望的数据结构

```python
@dataclass
class LowConfCandidate:
    object_id: str | None                       # 能绑定到已知实体时给出
    category: str
    confidence: float
    bbox: tuple[float, float, float, float]

# 本回合已否决集合（新指令重置）；去重按 object_id，无 id 时按 bbox IoU
rejected: set[str]
```

- **去重判据**：优先 `object_id` 相等；无 id 时用 **bbox IoU ≥ 阈值**（如 0.5）判为同一候选。

## 测试用例（新增 `tests/unit/test_low_conf_confirm.py`，必须全覆盖）

| # | 场景 | 期望 |
|---|------|------|
| C1 | 类目有高置信命中（≥ `CONF_EXEC`） | 照常执行；**不进确认层、OVD 零调用**（mock 断言 0 次）|
| C2 | 无高置信、有低置信（0.60） | 进确认层：状态=等待低置信确认；话术含"不太确定"+类目；**OVD 零调用**；`ovd_ui` 带该候选高亮 |
| C3 | C2 后用户答"是/就是它" | 按该低置信候选执行，产出正确 goal |
| C4 | C2 后用户答"不是" | 升级 OVD（mock 被调用 **1** 次）；枚举候选**不含**已否决那个 |
| C5 | C4 的 OVD 候选中含与已否决候选高度重叠的框 | 该候选被排除（**IoU 去重生效**）|
| C6 | 高、低都无命中 | 维持现状：直接 OVD，**不经确认层** |
| C7 | 确认预算 | 低置信确认**不消耗** OVD 三次额度（进入 OVD 后仍有完整 3 次）|
| C8 | 新指令重置 | 换一条新指令后 `rejected` 清空（同一候选可再次被问）|
| C9 | 确定性 | 相同状态重复调用结果完全一致 |

> **OVD 在测试中必须 mock**（不真调 YOLOE，避免权重/GPU 依赖）；断言"调用次数"是 C1/C2/C4/C6 的核心。

## 实现要求

- 复用 `last_low_conf`、既有 OVD 确认循环、`ovd_ui`，**不另造平行机制**。
- 把低置信候选从感知层暴露到对话层（`world.py` / `model_detector.py` 侧的只读通道即可）。
- **不破坏** `target_guard` 既有歧义澄清与既有 OVD 流程——相关回归测试必须保持绿。

## 涉及文件（预估）

`dialogue/manager.py`（确认层状态 + rejected 集合）、`perception/world.py` 或 `model_detector.py`
（低置信候选只读暴露）、可能 `dialogue/resolver.py`；新增 `tests/unit/test_low_conf_confirm.py`。

## 验收标准

1. `CONF_EXEC` / `CONF_LOW_MIN` 实际值已核实并写入交付段；0.60 落在确认带内（否则**停下报告**）。
2. C1–C9 全部有单测且通过。
3. 低置信路径下 **OVD 零调用**（mock 断言）。
4. `rejected` 本回合排除 + 新指令重置，含 IoU 去重。
5. 确认时 `ovd_ui` 输出该候选的高亮信息。
6. `uv run pytest -q` 全绿，不回退既有 OVD / target_guard 测试。

## 交付段（Cursor 回写）

- `CONF_EXEC` / `CONF_LOW_MIN` 实际值（及 0.60 是否落在带内）：
  - 代码实值（`src/lingxi/perception/model_detector.py`）：`CONF_EXEC = 0.4`，`CONF_LOW_MIN = 0.12`。
  - 区间为 `[0.12, 0.4)`，**0.60 不在该区间内**。
  - 按本卡「已定」第 1 条：遇到不落带情况必须停下报告，不得擅自改常量；已执行停下。
- 实现摘要 / 实际涉及文件：
  - 本次仅完成阈值核实与交付回写，未进入功能实现阶段（未修改业务代码/测试代码）。
  - 实际涉及文件：`docs/tasks/DIALOG-04-CURSOR.md`（本交付段回写）。
- 测试结果（新增 C1–C9 + 回归）：
  - 未执行。依据卡内硬约束，阈值不满足示例带宽条件时需先停下报告再等待 Fable5/用户决策。
- 遗留/待 Fable5 决策：
  - 需先明确阈值策略再继续本卡：  
    1) 保持现有阈值（`0.4/0.12`）并更新卡内“0.60 落在确认带”示例；或  
    2) 调整阈值常量使 0.60 落入低置信确认带（此选项需显式批准后再做）。  
  - 在决策前，不应继续 C1–C9 功能与测试实现。
