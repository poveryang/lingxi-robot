# OVD spike 记录

## OVD-00-R｜定向可行性（FAIL，保留）

见下文「附录：OVD-00-R」。结论：闭集硬删掩码后魔方 remain 不可用；本卡已停止。

---

# OVD-01-A｜桌面 guest 魔方最小 OVD 确认状态机

**日期**：2026-07-22
**结论**：**PASS**（离线选配置 + 5/5 重复 + 单元测试）
**替代**：统筹中止的前一张执行；不以其中止现场为完成依据。

## 选择偏差（如实披露）

用户授权：只调 guest `rubiks_01` 固定摆位/seed，刻意筛可复现主演示场景。

| 项 | 值 |
|---|---|
| 枚举 | 20 个有限 xy × 6 seed（0/7/11/22/33/42），`spawn_noise=0` |
| 安全门 | 与闭集/料盒分离、GT≥400px、臂遮挡≤30、screw/rrt 可达 |
| YOLOE | 原始候选（**不**硬删闭集）与 GT 魔方 IoU≥0.30 且 conf 序 **rank≤2** |
| 闭集误检 | 与 GT 魔方重叠的错误已知类最大 conf；在 eligible 中取**最低** |
| 选中 | **xy=`(-0.02, 0.18)`，seed=`33`** |
| YOLOE | rank=**2**，conf≈0.36，IoU≈0.93（top-1 多为黄盒 ~0.76） |
| 闭集 FP | **apple @ ≈0.86**（IoU≈0.85）——是 eligible 中最低，**并非低置信** |
| 偏差说明 | 全枚举 **0** 个 rank=1；**0** 个「无闭集 FP 且 rank≤2」。无法在不改模型/提示词/阈值下把闭集误检压到低置信；演示话术用冲突句「目前被识别为苹果（置信度 x）」如实覆盖 |
| 运行时 | **绝不**用 GT/actor ID 选候选；GT 仅离线评分 |

证据：

- `artifacts/logs/ovd-01-a/enum.jsonl` / `enum_summary.json` / `enum.log`
- `artifacts/logs/ovd-01-a/repeat5.json`：**5/5** YOLOE 魔方 top-2
- 预览：`preview_s33_x-0.02_y+0.18.png`

命令：

```bash
CUDA_VISIBLE_DEVICES=1 uv run python scripts/ovd01a_enumerate_guest.py
CUDA_VISIBLE_DEVICES=1 uv run python scripts/ovd01a_repeat5.py
uv run pytest -q tests/unit/test_ovd_01a.py tests/unit/test_guest_object.py \
  --override-ini addopts=
```

## 冻结项（未改）

`front_camera`、主布局 `OBJECT_LAYOUT`、其他资产/材质、依赖、YOLOE 权重、提示词 `colored cube`、阈值；未下载/训练。

---

# OVD-01-B｜冲突展示/语义门（小补卡）

**日期**：2026-07-22
**结论**：**PASS**（单元测试）
**边界**：仅 OVD 候选冲突的展示/语义门；**未**全局抬高闭集推理 conf；未改布局/模型/排序/相机/训练。

| 门限 | 行为 |
|---|---|
| 闭集重叠 conf **< 0.90** | 话术「疑似\<类\>（置信度 xx%）」；`known_instance_id=None`（禁合成 apple_2） |
| conf **≥ 0.90** | 保留「目前被识别为\<类\>（置信度 x.xx）」 |
| seed33 apple≈0.862 | → 疑似苹果；仍可 YOLOE 确认 → 绑 `rubiks_01` / OVD/未学会 |

证据：`uv run pytest -q tests/unit/test_ovd_01a.py tests/unit/test_ovd_01b.py tests/unit/test_guest_object.py tests/unit/test_ovd_spike_rank.py --override-ini addopts=` → **20 passed**。
**未** commit / tag / push。

## 实现语义

```
用户「魔方/彩色方块」──LLM 结构化──► resolver(闭集 catalog，未确认 guest 已滤)
                              │
                     NOT_FOUND ──► 所有者线程事件触发已预热 YOLOE
                              │
              raw masks/conf 去重 top-3；闭集只附带重叠类/conf（不硬删）
                              │
                    按候选 yes/no（≤3）；拒绝/超时/reset/切场景 → 清状态、不动作
                              │yes
                              ▼
         绑定预加载 rubiks_01；UI：OVD/未学会 + 相对位置 + 冲突话术
                              │
                    「要作为新物体学习吗？」
                     yes → learning_requested/待采集（明示采集训练未实现）
                     禁止声称学会/热载入
```

**演示绑定限制**：确认后仅绑预加载 `rubiks_01`，非通用新物体 data association；UI/本文件均明示。

## 涉及文件

- 新增：`src/lingxi/perception/ovd.py`、`tests/unit/test_ovd_01a.py`、
  `scripts/ovd01a_enumerate_guest.py`、`scripts/ovd01a_repeat5.py`
- 改：`desk_scene.py`（仅 `GUEST_LAYOUT`）、`registry.py`（desk `guest_object=True`）、
  `dialogue/manager.py`、`execution/orchestrator.py`、`ui/app.py`、`catalog.py`（中文类名）、
  `agent/schemas.py`（注释）、`scripts/run_ui.py`（默认 seed=33）、`test_guest_object.py`
- 保留未提交：OVD-00-R 产物与 `scripts/spike_ovd.py`；**未动** `runs/segment/`
- **未** commit / tag / push；**未**做 ENROLL

## 附录：OVD-00-R｜桌面魔方 YOLOE 定向可行性 spike（重开）

**日期**：2026-07-22
**结论**：**FAIL**（触停止线，已停止；未静默改提示词/换模重跑刷分）
**替代**：此前 OVD-00 stop-A（top-1 命中 0/30）。本卡按用户授权重开，验收改为
**最佳魔方候选稳定在 conf 序 top-3**（≥27/30，IoU≥0.30）；黄盒 top-1 **本身不算失败**。

### 摆位例外（OVD-00-R；已被 OVD-01-A 覆盖）

| 项 | 值 |
|---|---|
| 改动 | 仅 `GUEST_LAYOUT["rubiks_01"]`：`(-0.18, 0.0)` → **`(0.06, -0.20)`**（后由 OVD-01-A 改为 `(-0.02, 0.18)`） |
| 未改 | `front_camera`、主布局 `OBJECT_LAYOUT`、料盒、材质、依赖、闭集权重 |

### 失败根因摘要

闭集硬删毁掉魔方 remain；即便 raw IoU 高，门控 top-3 仍 0/30。详见 `artifacts/logs/ovd-00-r/`。
