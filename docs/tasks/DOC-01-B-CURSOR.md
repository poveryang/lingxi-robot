# DOC-01-B｜项目说明 PDF 渲染与页数核验（Cursor 执行卡）

## 目标

将当前 `docs/submission/project-doc.md` 渲染为可交付的中文 PDF 初稿，验证 **≤5 页**、中文不乱码、
表格不截断、待用户填写字段明显可见。该 PDF 是可更新的提交候选，不是最终提交（战队/GitLab 信息
尚缺）。

## 边界

- 只处理文档渲染/轻量排版；不得改产品源码、UI、模型、场景、训练或 runbook 事实口径。
- 不安装系统级依赖，不联网，不提交/推送；不删除既有产物。
- 优先复用环境已有工具（pandoc/weasyprint/playwright/chromium 等）。若没有可用工具，明确 blocked，
  不用临时大依赖绕过。

## 要求

1. 先发现环境可用的 Markdown→HTML/PDF 工具与中文字体。
2. 必要时仅新增 `docs/submission/project-doc.css` 或同目录轻量渲染脚本；正文事实仅在排版确有必要
   时做极小调整，不得新增/改写技术结论。
3. 输出到 `artifacts/submission/灵犀万象-项目说明-草案.pdf`（不入 Git）；输出的 HTML/CSS/脚本若有
   价值可留在 `docs/submission/`。
4. 以可用工具核对：页数、每页截图/渲染、中文字符、标题/表格无明显越界；报告任何不能自动核验的项。
5. 在文档首页或末尾保留明确待填项：战队名、队长名、GitLab Hackathon 组地址。

## 交付

写 `artifacts/logs/doc-01-b/summary.json`：`status(done|failed|blocked), renderer, output_pdf,
page_count, font_check, overflow_check, changed_files, remaining_user_fields, validation`。

最终回复只报告所用工具、PDF 路径、页数与视觉核验结论、待填写项。不得提交。
