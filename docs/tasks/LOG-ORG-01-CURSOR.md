# LOG-ORG-01｜会话日志归入独立文件夹（Cursor 执行卡）

> 归属会话：**「基础设施/chore」类 Cursor 会话（首卡）**。建会话后把 session 标识回报 Fable5，登记到
> `docs/handoff.md` 的「Cursor 会话登记」表。需求出处：需求池 REQ-04a。

## 角色与边界

写代码 + 单元测试 + 出证据，做完回写「交付段」。**不 commit、不改 `docs/handoff.md` 正文。**
不放宽 `numpy<2`、不碰 torch 源。跨任务架构决策交回 Fable5。

## 背景（避免重复排查）

- `src/lingxi/obs.py` 是统一 JSONL 观测器：`new_session_logger(prefix="session")` 当前把文件写到
  `artifacts/logs/{prefix}_{int(time.time())}.jsonl`——**直接倒进 `artifacts/logs/` 根**。
- UI 用 `prefix="ui"`，于是 `ui_*.jsonl` 与十几个任务证据子目录（conv-01-train、desk-safe-01…）混在根目录，零散难找。
- `artifacts/logs/` 已被 gitignore（散落文件是未跟踪的运行产物）。

## 目标

把会话日志收进**独立子目录** `artifacts/logs/sessions/`，文件名用**可读时间戳 + 唯一后缀**，
并提供一个**幂等迁移**把现有散落的 legacy 文件挪进去。**不改动 JSONL 记录格式、不动其它模块的日志。**

## 期望行为 / 结构

- 默认写入 `artifacts/logs/sessions/{prefix}_{YYYYMMDD_HHMMSS}_{uid}.jsonl`（`uid` = 4~6 位随机 hex 或 pid，
  防同秒创建的文件名碰撞）。
- `new_session_logger` 增加**可注入的** `base_dir: Path | None = None` 参数（默认 `LOG_DIR / "sessions"`），
  便于单测用 `tmp_path`，不污染真实 `artifacts/`。
- 新增幂等迁移函数，如 `migrate_legacy_session_logs(root: Path, dest: Path) -> int`：把 `root` 下匹配
  `ui_*.jsonl` / `session_*.jsonl` 的**顶层散落文件**移动到 `dest`，返回迁移条数；已在 `dest` 的不重复移动、
  可安全重复调用。是否在服务启动时自动调一次由实现决定（若自动调，必须 try/except 不阻断启动）。
- **JSONL 记录格式（`{ts, source, kind, ...}`）保持不变**；`JsonlLogger` 行为不变。
- **不破坏现有调用方**：`ui/app.py` 等对 `new_session_logger` 的调用签名保持兼容（新增参数带默认值）。

## 测试用例（tests/unit/test_obs_sessions.py，新增）

| # | 用例 | 断言 |
|---|------|------|
| T1 | `new_session_logger(base_dir=tmp)` | 返回 logger，其 `path` 位于 `tmp` 下，父目录已建；文件名匹配 `session_YYYYMMDD_HHMMSS_*.jsonl`（可读时间戳）|
| T2 | logger.log("ui","click",x=1) 后 close | 文件含 1 行合法 JSON，字段含 `ts/source="ui"/kind="click"/x=1` |
| T3 | 同一 `base_dir` 连开两个 logger | 两文件名**不相同**（唯一后缀生效）|
| T4 | 迁移：tmp root 放 `ui_a.jsonl`/`session_b.jsonl` + 一个无关 `notes.txt`，调 `migrate_legacy_session_logs(root, dest)` | 两个日志被移入 `dest`、`notes.txt` 未动、返回 2；**再调一次返回 0**（幂等）|
| T5 | 默认 base_dir | 不传 base_dir 时路径位于 `LOG_DIR/"sessions"` 下（可 monkeypatch `obs.LOG_DIR` 到 tmp 验证，避免写真实目录）|

## 涉及文件

`src/lingxi/obs.py`；如有必要微调 `src/lingxi/ui/app.py` 调用处（仅兼容性，不改 UI 逻辑）；
新增 `tests/unit/test_obs_sessions.py`。

## 验收标准

1. 会话日志默认落在 `artifacts/logs/sessions/`，可读时间戳 + 唯一后缀；`base_dir` 可注入。
2. 记录格式与既有调用方不回退。
3. 幂等迁移函数正确、可重复调用。
4. `uv run pytest -q` 全绿（新增 T1–T5 并入，不回退既有）。

## 交付段（Cursor 回写）

- 实现摘要 / 实际涉及文件：
- `src/lingxi/obs.py`：`new_session_logger` 改为默认写入 `LOG_DIR/"sessions"`，新增 `base_dir: Path | None = None` 注入参数；文件名改为 `{prefix}_{YYYYMMDD_HHMMSS}_{uid}.jsonl`（`uid` 为 6 位 hex），保持 `JsonlLogger` 与 JSONL 记录结构不变。
- `src/lingxi/obs.py`：新增 `migrate_legacy_session_logs(root, dest) -> int`，仅迁移 `root` 顶层 `ui_*.jsonl` / `session_*.jsonl` 到 `dest`，已存在目标文件时跳过，支持重复调用（幂等）。
- `tests/unit/test_obs_sessions.py`（新增）：覆盖 T1-T5（注入目录、JSONL 字段兼容、同目录多实例唯一命名、legacy 迁移幂等、默认目录落点）。
- 测试结果（新增 + 回归）：
- `uv run pytest -q tests/unit/test_obs_sessions.py`：`5 passed`。
- `uv run pytest -q`：`351 passed, 56 deselected`（全绿）。
- 遗留/待 Fable5 决策：
- 无。当前未在启动流程自动触发迁移函数；如需“启动即迁移（失败不阻断）”可由后续任务明确接入点。
