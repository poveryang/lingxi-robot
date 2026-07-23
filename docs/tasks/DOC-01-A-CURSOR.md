# DOC-01-A｜提交文档事实核对与 5 页初稿（Cursor 执行卡）

## 目标

把 `docs/submission/project-doc.md` 从骨架整理为可导出、**不超过 5 页**的项目说明初稿；同步将
`docs/demo-runbook.md` 的 S3 改为“训练前后静态识别对照”，不再要求训练后操作魔方。

## 证据优先级（必须遵守）

1. `docs/handoff.md` 当前 checkpoint 与 ENROLL/TRAIN-LITE 实测小节；
2. `artifacts/models/desk_v4_rubiks/result.json`、`artifacts/logs/train-lite-01/`；
3. `artifacts/logs/ui_1784775304.jsonl`（仅作为一次实际 UI 交互记录）；
4. 当前源码/已有文档。

证据缺失则写“待补图/待验证”，不得填合理猜测。禁止将仿真真值、几何重建标注、闭集检测或
GT fallback 的关系写得更强；以 handoff 的表述为准。训练统一表述为**小规模增量微调**，不使用
“自主进化”“无监督学习”“瞬时学习”等说法。

## 工作包 A：项目说明文档

修改 `docs/submission/project-doc.md`：

- 保持中文、结构清晰，目标导出后 ≤5 页；删减 FAQ 的过深技术细节或移动为附录，不挤占正文。
- 用“解决的问题 / AI 技术与工程实现 / 业务价值 / 实测证据 / 开源引用”组织；可用 1 张指标表，
  不引入未实测性能承诺。
- 明确实测：采集有效帧 60 + holdout 20，recon IoU mean 0.964/p10 0.958、面覆盖仅 1；训练
  221.16s；rubiks holdout 检出率 1.000；旧类 mAP50 0.995。对视频训练等待明确要求倍速标注。
- 对“演示数据标注来源”和“感知 GT fallback”如实披露，勿把仿真真值当现实世界自动标注。
- 移除任何“训练后魔方抓取放入盒子已验证”的暗示；在线学习展示结果为**训练前后静态前置相机
  检测标签变化**，实际拍摄时仍需无 fallback 的干净画面。
- 保留 GitLab 地址、战队名、队长名待用户填写占位；不编造。

## 工作包 B：runbook 的最小修订

只改 S3：训练后点击重置、静止展示 3–5 秒“魔方”闭集检测标签/场景对象；不再包含训练后抓放
或 5 次抓放门。训练前“疑似苹果”与 OVD 确认、采集、训练、重置保留。增加“若仍显示黄色低
置信度苹果或出现 fallback，停录重置”的明确停止条件。

## 边界与测试

- 只修改上述两个 Markdown 文档及本卡需要的纯文档检查测试（确有必要才加）。不改产品代码、
  UI、模型、场景或配置；不录制视频；不提交/推送。
- 运行 `git diff --check`；若存在可用 Markdown/PDF 预览工具，可用它检查页数/溢出；没有则说明
  页数待最终导出核验，不要安装新依赖。
- 写 `artifacts/logs/doc-01-a/summary.json`：`status(done|failed|blocked), changed_files,
  evidence_used, facts_inserted, claims_removed, validation, remaining_user_fields`。
- 最终回复只列改动、事实依据、验证结果、待用户填写项。
