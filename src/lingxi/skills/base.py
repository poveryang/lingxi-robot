"""技能层基础设施：结构化结果、错误类型、执行控制句柄。

设计要点（阶段 B 全盘审查的结论）：
- 技能返回结构化 SkillResult，错误类型枚举化——这是阶段 D 里
  LLM 决定"重试还是重规划"的输入；
- ControlHandle 在每个仿真步之间被检查（控制点），
  暂停/取消不打断当前 sim 步，但能在步间立即生效——
  这是 P0 #14-16"执行中打断"的地基，阶段 B 先以同步方式使用。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class SkillErrorCode(str, Enum):
    PRECONDITION_FAILED = "precondition_failed"  # 前置条件不满足，执行前即拒绝
    PLAN_FAILED = "plan_failed"                  # 运动规划无解，重试通常无用
    GRASP_MISSED = "grasp_missed"                # 夹空，原地重试有意义
    OBJECT_DROPPED = "object_dropped"            # 移动途中掉落，需重新 pick
    VERIFY_FAILED = "verify_failed"              # 结果验证不通过
    CANCELLED = "cancelled"                      # 用户取消


@dataclass
class SkillResult:
    skill: str
    success: bool
    phase: str = ""                # 结束时所处阶段（失败定位用）
    error_code: Optional[SkillErrorCode] = None
    message: str = ""
    steps: int = 0                 # 消耗的仿真步数

    def to_dict(self) -> dict:
        return {
            "skill": self.skill,
            "success": self.success,
            "phase": self.phase,
            "error_code": self.error_code.value if self.error_code else None,
            "message": self.message,
            "steps": self.steps,
        }


class SkillCancelled(Exception):
    """在控制点检测到取消请求时抛出，由技能入口统一转换为 SkillResult。"""


class ControlHandle:
    """步间控制点。pause 阻塞执行（可恢复），cancel 终止当前技能。"""

    def __init__(self):
        self._pause = threading.Event()
        self._cancel = threading.Event()
        self._resume = threading.Event()
        self._resume.set()

    def request_pause(self):
        self._resume.clear()
        self._pause.set()

    def resume(self):
        self._pause.clear()
        self._resume.set()

    def request_cancel(self):
        self._cancel.set()
        self._resume.set()  # 若正暂停中，放行以便尽快走到取消分支

    def reset(self):
        self._pause.clear()
        self._cancel.clear()
        self._resume.set()

    @property
    def paused(self) -> bool:
        return self._pause.is_set()

    def checkpoint(self, timeout_per_wait: float = 0.1):
        """技能执行器在每个仿真步之间调用。"""
        if self._cancel.is_set():
            raise SkillCancelled()
        while self._pause.is_set():
            self._resume.wait(timeout=timeout_per_wait)
            if self._cancel.is_set():
                raise SkillCancelled()
