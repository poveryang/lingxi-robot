"""结构化意图 Schema：LLM 输出的唯一合法形态。

设计原则（规划书 6.3/6.4）：LLM 只把自然语言翻译成"查询条件"，
不直接挑选对象——匹配和歧义判定由程序完成。
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class IntentType(str, Enum):
    TASK = "task"                      # 新任务：抓取/放置类
    CLARIFY_ANSWER = "clarify_answer"  # 对澄清问题的回答（含 OVD yes/no；运行时优先关键词）
    CONTROL = "control"                # 暂停/继续/取消/修改
    TEACH = "teach"                    # 教属性（"这个盘子很脆弱"）
    CORRECT = "correct"                # 纠错（"那个不是苹果/你认错了"）
    CHITCHAT = "chitchat"              # 问候、闲聊、询问能力
    UNSUPPORTED = "unsupported"        # 超出能力范围的请求


class ActionType(str, Enum):
    PICK = "pick"                      # 只抓起
    PLACE_IN = "place_in"              # 抓起并放入容器
    PLACE_ON = "place_on"              # 抓起并叠放到另一个物体上
    PLACE_NEXT_TO = "place_next_to"    # 抓起并放到某物体旁边
    PLACE_ON_TABLE = "place_on_table"  # 抓起并放回桌面（"从盒子里拿出来放桌上"）
    INSPECT = "inspect"                # 腕拍留档（拍照+NG叠标+追溯记录）


class ObjectQuery(BaseModel):
    """对物体/参照物的描述条件（全部可选，程序按交集匹配）。"""
    color: Optional[Literal["red", "blue", "gray", "yellow", "green"]] = None
    shape: Optional[Literal[
        "box", "banana", "apple", "rubiks", "cup", "ball",
        "padlock", "foam_brick", "wrench",
        "cube", "cylinder", "can", "plate", "marker", "clamp",
        "platform",
    ]] = None
    # 真实物品优先用类别描述
    category: Optional[Literal[
        "box", "banana", "apple", "cube", "cup", "ball", "can", "plate",
        "padlock", "foam_brick", "clamp", "part", "platform",
    ]] = None
    object_id: Optional[str] = None
    # 状态条件："桌上剩下的/最后一个"→ on_table=true；"盒子里的"→ on_table=false
    on_table: Optional[bool] = None
    # 质检分流："NG/不合格"→ true；"OK/合格"→ false（程序按 catalog.is_ng 匹配）
    is_ng: Optional[bool] = None


class TargetQuery(BaseModel):
    """对目标容器的描述条件。"""
    position_hint: Optional[Literal["left", "right"]] = None
    color: Optional[Literal["gray", "yellow"]] = None
    target_id: Optional[str] = None


class ControlType(str, Enum):
    PAUSE = "pause"
    RESUME = "resume"
    CANCEL = "cancel"
    MODIFY = "modify"
    STOP_RULE = "stop_rule"   # 停止某一条常驻规则（object_query 指明哪一类），其余规则继续


class TaskSpec(BaseModel):
    """单个子任务：一句话可以包含多个（按执行顺序排列）。"""
    action: ActionType
    object_query: ObjectQuery
    target_query: Optional[TargetQuery] = None          # place_in 的容器
    reference_query: Optional[ObjectQuery] = None       # place_on/place_next_to 的参照物体
    # 用户明确说"所有/全部/每个"时置 true：匹配到的所有物体都执行
    all_matching: bool = False
    # 常驻任务：持续监控场景，之后新出现的匹配物体也执行（流水线"来一个处理一个"）
    standing: bool = False


class TaughtAttributes(BaseModel):
    """对话中教给机器人的物理属性（全部可选）。"""
    fragile: Optional[bool] = None       # 易碎（如陶瓷盘）
    breakable: Optional[bool] = None     # 易破（如果冻/香蕉）
    weight: Optional[Literal["light", "heavy"]] = None
    material: Optional[Literal["glass", "ceramic", "metal", "wood", "plastic"]] = None
    stackable: Optional[bool] = None


class StandingRule(BaseModel):
    """常驻指令：程序侧持久化的分拣规则（LLM 只负责翻译出它，匹配与触发全部确定性）。"""
    action: ActionType
    object_query: ObjectQuery
    target_id: str
    description: str = ""            # 播报用（"红色零件 → 废料盒"）
    # 拾取区矩形（键：x_min/x_max/y_min/y_max，均可省略）；None = 不限区域
    zone: Optional[dict] = None


class UserIntent(BaseModel):
    """LLM 意图解析的输出 Schema。"""
    intent: IntentType
    # intent=task 时：任务列表（复合指令按顺序全部列出）
    tasks: list[TaskSpec] = Field(default_factory=list)
    # intent=clarify_answer 时：用户的选择（查询条件），或 select_all=true 表示"都要"
    object_query: Optional[ObjectQuery] = None
    target_query: Optional[TargetQuery] = None
    reference_query: Optional[ObjectQuery] = None
    select_all: bool = False
    control: Optional[ControlType] = None
    # intent=teach 时：object_query 指明对象，taught 给出属性补丁（None 键忽略）
    taught: Optional[TaughtAttributes] = None
    # intent=correct：object_query=被指认的对象；correct_label=用户给出的正确名称（可空）
    correct_label: Optional[str] = None
    # standing 任务更新方式：append=热追加（默认）；replace=原子替换整套规则
    standing_mode: Optional[Literal["append", "replace"]] = None
    # 仅做标记：句子里出现了单数代词（它/这个/那个），真正指代消解由确定性代码完成
    contains_pronoun: bool = False
    # 仅做标记：出现复数代词（它们/这些/那些/那两个等），由确定性代码做降级澄清
    contains_plural_pronoun: bool = False
    reply_text: str = Field(default="", description="给用户的自然语言答复（chitchat/unsupported 时必填）")


def intent_json_schema() -> dict:
    """给 prompt 用的 JSON Schema。"""
    return UserIntent.model_json_schema()
