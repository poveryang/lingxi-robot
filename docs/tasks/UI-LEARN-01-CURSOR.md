# UI-LEARN-01-BACKEND｜双相机缓存 + 在线学习状态（Cursor 执行卡）

## 边界

只实现后台接口和单元测试，**禁止修改 `src/lingxi/ui/app.py`、CSS、Gradio 组件、场景布局、
相机参数、模型权重、依赖和锁文件**。不运行长时仿真/GPU 训练，不 commit，不删除或覆盖
工作区已有改动与 `runs/segment/*`。线程铁律：只有机器人所有者线程读取传感器；UI 只能读
带锁快照。

## A. 腕部相机真实数据源

在 `RobotSession` 增加腕部 RGB latest-frame 缓存，与主画面相同地绑定
`scene_generation`：

- `capture_frame()` 仍由所有者线程调用；桌面场景存在 `hand_camera` 时，同时读取其原始 RGB
  并发布，禁止调用 YOLO/OVD/分割模型，禁止叠加框或文字。
- 复用或抽取 `perception.enrollment._capture_hand_rgbd_seg` 中的安全传感器读取逻辑，但普通
  预览只请求 RGB，不能复制整套采集流程。
- 无 `hand_camera` 的场景返回 `None`，不得报错或真值兜底。
- 提供任意线程只读接口 `get_wrist_frame_view() -> (frame, generation)`；场景 reset/switch
  必须清空旧腕部帧，防串场。
- 不增加独立 step/render/轮询线程；随既有仿真步进和 `capture_frame()` 更新，静止时画面静止。

测试必须证明：读接口不访问 env；传感器读取发生在 capture 路径；无检测模型调用；
generation/reset 清帧；无腕相机场景安全返回空。

## B. 在线学习状态纯模块

新增 `src/lingxi/ui/learning_state.py`（不得 import Gradio/ManiSkill），提供确定性状态聚合：

- 顶层阶段：`empty | target_ready | capturing | dataset_ready | training | passed | failed`。
- 输入仅为普通 dict/path：当前 OVD/学习状态、enrollment progress、training snapshot、数据根。
- `empty`：当前场景未确认具体 guest，即便磁盘已有历史 rubiks 数据也不能直接显示训练按钮。
- `target_ready`：已确认具体对象且请求学习，但本次/对应 slug 没有达标数据。
- `capturing`：enrollment 为 running/cancelling。
- `dataset_ready`：确认对象对应 `enroll_<slug>/manifest.json` 存在且 `valid_frames>=60`、
  `holdout_frames>=20`、`training_label_source` 非空、recon quality pass；不得只凭目录存在。
- training/passed/failed 以本服务 `TrainingJobController.snapshot()` 为准，继续遵守遗留成功结果
  不自动激活。
- 返回 dataclass 或 TypedDict，至少含 `phase,target_name,slug,message,collect_visible,
  cancel_visible,train_visible,valid_frames,holdout_frames,views_done,views_total,faces_seen,
  coverage_ratio`。
- `coverage_ratio` 只按实际完成视点计算：已完成有效 view / 计划总 view，范围 0..1；禁止按墙钟
  或帧数伪造空间覆盖。面覆盖单列如实输出。

测试覆盖全部状态优先级、历史数据无当前 target 仍 empty、manifest 损坏/质量不达标、采集中
实际视点覆盖、failed 不伪装 passed。

## 完成输出

运行新增测试以及 enrollment/session/UI-thread-safety 相关快速回归。最终回复给出改动文件、原始
测试结果、未做项；不得修改本卡、handoff 或 UI，不得提交。
