# DEMO-01-A｜成片前彩排、shot list 与证据门（Cursor 执行卡）

## 目标

在不继续打磨 UI 的前提下，把现有功能整理成可重复执行的 5–7 分钟成片流程，并完成正式录制前
的阻断项检查。Cursor 负责机械性的代码/日志核对、彩排脚本和文档整理；Codex 负责验收，用户负责
最终话术与 take 选择。

## 必读与边界

先完整阅读 `AGENTS.md`、`docs/handoff.md` 的 DEMO-01/TRAIN-LITE-01 小节、
`docs/planner-onboarding.md` §3、现有 `docs/demo-runbook.md` 和 `docs/showcase.md`。

- 不修改已冻结的相机、场景布局、对象模型、训练模型和依赖锁。
- 不 commit、不 push、不删除任何现有未跟踪训练/录像/日志产物。
- 不把 GT fallback 剪成模型成功；不美化实测数字；失败立即保留原文，不静默重跑。
- 不录制或决定最终 take；本卡只做彩排资产、自动预检和一次明确记录的验证。
- 服务端口只用 7861；机器人线程独占 env，预检不得从 UI 线程直接调用 env/render/step。

## 工作包 A：可执行 shot list

重写/收紧 `docs/demo-runbook.md`，总目标 5–7 分钟，明确每段：预计时长、用户原话、UI 预期、
机器人动作、开始/停止录像点、take 文件名、通过条件、失败后停止点。固定包含：

1. 桌面自然语言指令 + “红色东西”歧义澄清。
2. 罐头较重、盘子易碎的安全拒绝与替代放置。
3. 魔方从未知对象 → OVD 候选确认 → 采集点云/翻面 → 小规模增量微调 → 重置加载 → 用“魔方”执行。
4. 五金流水线连续分拣。
5. 一句话把流水线规则从挂锁/灰盒切到夹钳/黄盒。

训练 221.16s 的等待应设计成明确标注倍速的剪辑段；不得暗示瞬时学习。把所有会在画面出现的
模型/真值状态、倍速、失败提示列入拍摄前检查表。

## 工作包 B：只读/低风险预检

新增一个轻量预检脚本（建议 `scripts/demo_preflight.py`）及纯单元测试。脚本只检查，不启动长期
动作：

- 当前 Git 提交、所需场景/模型/增量训练 manifest/录像目录是否存在；不得把 `.pt` 纳入 Git。
- 服务启动默认仍是 `desk_v4`，增量模型只允许会话内重置激活。
- 录像配置为服务端 25fps，成片硬上限 7 分钟在 runbook 中有明确门禁。
- 两场景检测模型可加载的静态配置、YOLOE 预热入口、ASR/TTS 可用性采用现有公开接口检查；
  不访问或打印密钥。
- 输出结构化 `artifacts/logs/demo-01-a/preflight.json`，状态只能为 `passed|failed|blocked`，每项有
  `name/status/evidence`，失败返回非零。

## 工作包 C：训练后魔方执行门

先查找现有测试/脚本能否在**不改生产逻辑**的情况下执行“训练后模型识别魔方并按名称完成放置”
的 5 次独立彩排。优先复用现有 UI/编排公开入口，不得用 GT 伪造检测成功。

- 若当前自动化入口足够：固定条件执行 5 次，逐次保留识别类别/置信度、是否 GT fallback、规划与
  放置结果，写 `artifacts/logs/demo-01-a/rubiks_5_trials.json`。
- 若入口不足或必须由用户语音/UI 触发：不要扩大范围开发；在 runbook 中给出 5 次人工彩排表格，
  将本项标为 `blocked_manual_rehearsal`，清楚说明阻断点。
- 通过门：成功 ≥4/5，且成功 take 的魔方检测不依赖 GT fallback。未通过时立即停止，不自动补采/
  重训；把原始失败交给 Codex 判断是否触发一次 ENROLL 补采。

## 测试与交付

- 运行新增专项测试和与录像/UI 线程安全直接相关的现有快速测试；不要跑 slow 仿真全量。
- `git diff --check` 必须通过。
- 写 `artifacts/logs/demo-01-a/summary.json`：`status, changed_files, tests, preflight,
  rubiks_gate, blockers, next_manual_steps`。
- 最终回复只报告：改动文件、原始测试结果、预检结果、魔方门结果/阻断、需要 Codex 核验的点。

