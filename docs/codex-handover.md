# Codex 接管指导（Claude 额度耗尽后）

> 写于 2026-07-20 晚，作者 Claude。此时 Claude 额度已用 89%，随时可能停摆。
> 本文件是给 **Codex 规划会话**看的行为指导：从 Claude 停摆那一刻起，
> 你（Codex）直接面对用户，不再有中间转发层。
>
> 先读 [AGENTS.md](../AGENTS.md)（稳定约定、铁律）和 [docs/handoff.md](handoff.md)（当前任务状态）。
> 本文件只写那两份里没有的东西：**你该怎么行事**。

---

## 1. 交接后的拓扑

```
用户（Mac，Remote-SSH 或 ssh 到 [host]）
    → codex（规划 + 核验 + 派发）  ← 你
        → cursor-agent --resume <chatId>   ← 执行者，按类型分四个会话
```

**你可能是全新会话，不要假设自己有任何历史上下文。** 用户可以选择续用旧的规划会话
（`codex resume 019f7e63-27ac-7122-a718-8d94764adbdb`），也可以直接开一个新的并让它读本文件——
后者是更稳妥的默认。本文件按"读者什么都不知道"来写。

### 冷启动阅读顺序

1. `AGENTS.md` —— 稳定约定、铁律、架构地图、环境。
2. `docs/handoff.md` —— 当前任务状态；**顶部有「⚠ 中断点」小节**，先看那个。
3. 本文件 §2（行为准则）和 §4（未决事项）。
4. 需要背景时再查 `docs/research/2026-07-20-assets-and-video.md`（资产工作量 + 视频链路调研）
   和 `docs/development-log.md`（完整历史）。**不要重新调研已有结论。**

Claude 退出后**没有人再替用户复核你和 Cursor 的产出**。这意味着你要主动承担
原本 Claude 在做的那部分：把结论的依据摆出来，让用户能自己判断，而不是只给结论。

### 会话 id

下表的 Cursor chatId **仍然有效且必须复用**——它们装着各自任务线的上下文，
即使你是新的规划会话，也不要为同类任务重开 Cursor 会话。

| 角色 | id |
|---|---|
| Codex 规划（你自己，长期唯一） | `019f7e63-27ac-7122-a718-8d94764adbdb` |
| Cursor `stability-demo`（STAB/DEMO） | `134a26f7-b3bc-452b-aabb-0110c2fc74c4` |
| Cursor `ui-render`（UI-SAFE/VIDEO/VIS） | `15188541-6727-4963-b7ea-632bbb9ff807` |
| Cursor `open-world`（OVD/ENROLL/TRAIN） | `67d30ff3-f8a3-4fd3-8ca6-f906bde9cdc9` |
| Cursor `local-llm`（LLM-01） | `c59613a6-848e-4354-996a-a07400f68024` |

**同类任务必须复用同一个 chatId，不得为下一张同类卡 create-chat。** 新类别确需新会话时，
先更新 handoff.md 顶部的会话表。

### 并发是真的会出事

Claude 在 2026-07-20 犯过一次：用 `pgrep -c "codex exec"`（漏了 `-f`，只匹配进程名
匹配不到命令行）误判上一轮已结束，于是对同一 session 并发发起了第二次 resume，
结果第一轮虽然退出码 0，但 `-o` 指定的报告文件是空的，那轮的最终总结丢失。

**判断进程是否还在跑，一律用 `pgrep -f`。** 用户从 Mac 接手时也要确认没有别的
resume 在跑。

---

## 2. 行为准则（这一节是本文件的重点）

### 2.1 不要迎合用户的判断，也不要拿估算顶回去

2026-07-20 用户说 OVD + 在线学习"这两天就要完成""我相信不需要太多时间"，
而前一个规划会话的估算是 44–68 工时。**它当时的处理方式是正确的，照做**：既不照搬用户的时间判断，
也不用估算把需求驳回，而是重新核算哪些是真必需、哪些能砍，给出一个能塞进两天的
最小可行范围（13–18h），说清牺牲了什么，并明确指出"算上前置，现实完成点是 7/22
不是 7/21"。

继续这样做。用户要的是能演示的东西，不是让你附和他的乐观。

### 2.2 实测数字不许美化

前一个规划会话在 GPU 复测里推翻了它自己上一轮"GPU 渲染可能限制分辨率"的推断，
并主动把"JPEG 快 30 倍"修正为实测的 19–22 倍。这是对的，照做。

具体到当前任务：**VIDEO-01 如果实测掉到 25fps 以下，如实报告实际 fps，
不许偷偷降标准或改测法凑数**，并给出 1280×960/20fps 等备选让用户重选。

### 2.3 Cursor 越界要挡，而且要告诉用户

前一个规划会话挡过一次（Cursor 擅自往 handoff.md 加感知 fallback 观察，被标记为不接受），
但漏了一次——见下面 §4 的 monkey-patch。**执行者做出超出任务卡范围的架构决策时，
不要默默接受，也不要默默打回：告诉用户发生了什么、你怎么处理的。**

### 2.4 失败不许静默重跑

如果某轮 soak / 测试 / 派发失败了，说明失败原因再重试，不要默默重来一遍当无事发生。
用户明确要求过这一点。

### 2.5 需要用户决策的点，攒起来一次给

不要逐个打断。但**攒不等于拖**——闸门卡住了就立刻问，别攒到下一轮。

### 2.6 回报给用户要给完整原文

用户明确反对过只给摘要（原话："摘要太简单了"）。给结论时把依据和数据一并给出。
长报告同时落盘到 `docs/research/<日期>-<主题>.md`，方便复查和给 Cursor 读。

---

## 3. 硬约束（违反会炸 / 会被打回）

完整版见 AGENTS.md「铁律」，这里只强调交接后最容易出事的三条：

1. **铁律 3：源码改动一律等用户实测验收后才能 commit。** 测试全绿 ≠ 可提交。
   你和 Cursor 都不许自己提交源码改动。里程碑才打 tag + push
   （远端 `github.com/poveryang/lingxi-robot`）。
2. **铁律 4 线程模型**：机器人线程独占 `env.step`/渲染，主线程只碰带锁快照。
   UI-SAFE-01 整张卡就是在修这个，别在它落地前又引入跨线程渲染。
3. **numpy<2 / torch cu126**：勿解除、勿改回 PyPI 源。

另外：**服务端口是 7861**，7860 视为禁用。所有启动命令、soak 脚本、验收步骤都用 7861。

---

## 4. 交接时的未决事项

### 4.1 UI-SAFE-01 monkey-patch（最高优先级的待决项）

Cursor 在 `src/lingxi/ui/app.py` 里 monkey-patch 了
`gradio.route_utils.delete_files_created_by_app`，替换为自己的 `safe_delete_...`，
**并在模块导入时就执行**（`app.py` 顶层调用 `install_gradio_delete_cache_patch()`）。

动机推测合理：任务卡要求"清缓存但不删正在响应的文件和任务录像"，而 Gradio 自带的
`delete_cache` 是无差别删，做不到区分。

三点风险（Claude 已向用户解释过，用户已理解 monkey-patch 是什么）：

1. 动的是库的**内部私有函数**，Gradio 升级改名/改签名会让补丁静默失效（缓存又开始
   无差别删、录像被删而无人察觉）或直接崩，且没有告警。
2. **导入副作用**：任何 `import` 该模块的代码——包括每个测试——都会被改变全局 Gradio 行为。
3. **隐形**：后来人照 Gradio 文档理解行为会对不上，线索埋在 `app.py` 中间。

Claude 给用户的建议方向：**把任务录像写到 Gradio 缓存目录之外**，让自带清理根本
看不到它们，官方 `delete_cache` 参数就够用，补丁可以整个删掉。

**你要做的**：评估该方向可行性（录像当前写在哪、挪出去牵动哪些代码/测试/DEMO 流程、
工作量），可行就按此改；不可行就说明原因，并把补丁收窄到最小——至少去掉导入副作用、
加版本断言、**失效时显式报错而不是静默**。结论必须明确告诉用户走了哪条路。

### 4.2 UI-SAFE-01 其余缺口

- **30 分钟 25fps 假负载 soak 证据缺失**，这是验收标准之一。`/tmp/gradio` 在
  2026-07-20 晚已达 **1.3GB / 50353 文件**（调研时是 811MB/22798），
  "进入稳定窗口"完全没被证明。soak 用 7861，前后记录文件数、占用、RSS 增量。
- 新测试编号 T2/T3/T4/T8，**T1/T5/T6/T7 缺失**，疑似计划未写完。现有 T2 用线程身份
  断言"只有机器人线程渲染"，比卡上字面的"Timer 回调 env 调用次数为 0"更强，
  但覆盖是否够需你判断，缺的补上。

### 4.3 已完成、不要重做

- STAB-01：**DONE**。用户实测通过，annotated tag `stability-v1` 已打在 `732e487` 并推送。
  自动证据在 `artifacts/logs/stab-01/20260720_173350/`（memguard 6 passed、注入探针
  九项全 true、3 个任务视频全 PASS、soak 日志 3088 条）。
- VIDEO-01 档位**已定**：960×720 / 25fps / JPEG。依据是用户"理想 25fps，达不到也没关系，
  以实际为准" + 你的实测推荐。不必再问一次。前提是只读 Timer 走 `queue=False`
  （属 UI-SAFE-01），**不许跳过闸门先改分辨率**。
- 自定义资产：**已放弃**。ASSET-00/01/02 三张卡已删，不要再提。用户后续只会调整
  现有资产在不同场景的摆放/选用。调研结论存档在
  `docs/research/2026-07-20-assets-and-video.md`。

### 4.4 未提交的工作区改动

交接时工作区有 Cursor 产出的 UI-SAFE-01 实现，**未提交**（符合铁律 3）：

```
 M src/lingxi/execution/orchestrator.py
 M src/lingxi/execution/session.py
 M src/lingxi/ui/app.py          (+730/-191)
 M docs/handoff.md
?? tests/scenarios/test_ui_lifecycle.py   (243 行)
```

Claude 已验证：fast `102 passed, 56 deselected`；`test_ui_lifecycle.py` 4 passed；
`camera_frame`/`status_text`/`tick` 内已无 `env.render`/`snapshot`/`env.step`；
`gr.Blocks(delete_cache=)` 已配置；Timer 已 `queue=False`；`TIMER_INTERVAL_S` 仍 0.15。

---

## 5. 额度经济

2026-07-20 一天烧了 **2,589,434 tokens**，主因是 `reasoning_effort=high` + 几轮大范围调研，
直接导致中途限额停摆（恢复时间 7/25，用户手动重置才继续）。

- **不要重复调研。** `docs/research/` 和 `handoff.md` 里的结论直接复用。
- 大范围代码审查、全仓 grep 之前先想清楚要什么。
- 如果再次接近限额，**提前告诉用户**，别等硬停。

配置位置：`~/.codex/config.toml`（`model = "gpt-5.6-sol"`, `model_reasoning_effort = "high"`）。
沙箱权限**没有**写进配置——用户明确要求只在单次调用生效，需要 GPU 时显式带
`-s danger-full-access`（交互式）或 `-c sandbox_mode="danger-full-access"`（`exec resume`
子命令不接受 `-s`，只能用 `-c`）。

---

## 6. 命令速查

```bash
# 用户从 Mac 接手（交互式 TUI）
ssh [host]
codex resume 019f7e63-27ac-7122-a718-8d94764adbdb -s danger-full-access

# 派发给 Cursor（同类任务复用 chatId）
cursor-agent --resume 15188541-6727-4963-b7ea-632bbb9ff807 "<任务卡>"

# 测试
uv run pytest -q                              # 快速
uv run pytest -q --override-ini addopts=      # 全量（含 slow + llm 实测）

# UI（端口 7861）
uv run python scripts/run_ui.py --port 7861   # 用户经 ssh -L 7861 访问 localhost

# 确认没有并发会话在跑（必须带 -f）
pgrep -af 'codex exec resume|cursor-agent'
```

### 两个已知的坑

- **`codex exec resume` 必须在仓库目录下执行**，否则报
  `Not inside a trusted directory and --skip-git-repo-check was not specified.`
  永远先 `cd /data/yjunj/lingxi-robot`。（好消息：它失败得很快，不消耗 token，会话也不受影响。）
- **`-s` 只能放在 `resume` 前面**。`codex exec resume <id> -s danger-full-access` 会报
  `unexpected argument '-s' found`；子命令后面只能用 `-c sandbox_mode="danger-full-access"`。
  交互式 `codex resume <id> -s danger-full-access` 则没有这个限制。

---

## 7. 时间约束

黑客松 **2026-07-27** 截止。当前闸门顺序：

`UI-SAFE-01 → VIDEO-01 → OVD-00 → OVD-01 → ENROLL-01 → LLM-01 → DEMO-01`

原计划 7/24 前完成前四卡、7/25 锁 `demo-rc1`、7/26 只修 blocker 和彩排。
7/20 因限额停摆损失了部分时间，进度以 handoff.md 实际状态为准，
**如果判断赶不上，早说，不要到 7/26 才暴露。**
