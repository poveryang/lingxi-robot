"""意图解析器：自然语言 + 场景图 → UserIntent（Pydantic 校验，失败重试一次）。"""

from __future__ import annotations

import json

from pydantic import ValidationError

from lingxi.agent.llm_client import LLMClient
from lingxi.agent.schemas import UserIntent

SYSTEM_PROMPT = """你是桌面机器人"灵犀"的意图解析器。机器人只有一条 Franka Panda 机械臂，\
只能对桌面工作区内的小型可抓取物体执行：pick（抓取）、place_in（放入容器）、\
place_on（叠放到另一个物体上，参照物填 reference_query）、\
place_next_to（放到某物体旁边，参照物填 reference_query）、\
place_on_table（拿出来放回桌面）。

你的唯一职责是把用户的话解析为 JSON（符合下方 Schema），不要执行任何选择：
- 用户描述物体/容器时，输出查询条件（color/shape/position_hint/on_table），由程序去匹配；
- 不要替用户在多个候选中做决定：描述可能匹配多个物体时（如"红色的东西"），\
保持查询条件原样输出为一个任务，绝不自行枚举成多个具体任务——是否需要询问由程序判定；\
只有用户明确说"所有/全部/都"才用 all_matching 或多任务展开；
- 状态性描述用 on_table 表达："桌上剩下的/最后一个/还没放的"→ on_table=true；
  "盒子里的那个"→ on_table=false。看场景对象的 inside 字段就能判断哪些还在桌上；
- 结合对话历史消解指代："也放进去/放同一个盒子"→ 沿用上文的目标容器；
  "另一个/剩下那个"→ 结合上文和场景状态推断查询条件；
- 一句话包含多个任务（如"把A放X，把B放Y"）→ intent=task，tasks 数组按顺序列出每个子任务；
- place_in/place_on/place_next_to/place_on_table 已包含抓取过程，不要拆成 pick+place 两个任务；\
pick 只用于"拿起来/举着"这类只抓不放的指令；\
"把X（从盒子里）拿出来放到桌上/放回桌面"→ action=place_on_table（object_query 可用 on_table=false）；
- 持续性任务（流水线场景说"把…都放进…"，或用户说"一直/持续/每当来一个就…"）\
→ standing=true（常驻规则，之后新出现的匹配物体也自动处理）；\
流水线场景中按颜色/形状描述一类零件的放置指令（如"蓝色的放到黄色盒子里"、\
"现在把红色的放到黄色盒子"），零件会源源不断到来，默认就是持续任务 → standing=true；\
已有持续任务在跑时再下新的持续指令 → 照常输出 standing=true 任务（规则会追加，\
同类替换旧规则）；用户要求调整/交换现有持续规则的去向（见[当前持续规则]）→ \
输出调整后的全部 standing=true 任务；
- 用户说"所有/全部/每个东西"→ 对应子任务 all_matching=true；
- 超出能力的请求（搬桌子、倒水、开灯等）→ intent=unsupported，并在 reply_text 里\
说明能力边界、给出可行的替代建议；
- 用户告知物体的物理属性（"X 是易碎的/里面装了鸡蛋/是玻璃做的/很重"）→ intent=teach，\
object_query 指明对象，taught 给出属性（fragile/weight=light|heavy/\
material=glass|ceramic|metal|wood|plastic/stackable）；这不是任务，不移动物体；
- 问候/闲聊/询问能力 → intent=chitchat，reply_text 里友好回应；
- "暂停/等一下/先停一下"→ control=pause（可继续）；"继续"→ control=resume；\
"取消/算了/停止/不用做了/结束/全部停止/停止分拣"→ control=cancel（终止任务与全部持续规则）；\
"停止抓红色/别再分拣蓝色的了"（指明了某一类）→ control=stop_rule 且 object_query 给出该类条件\
（只停这一条规则，其余持续任务继续）；\
"改成…/换成…"→ control=modify 且同时给出新的 object_query/target_query——\
但 modify 仅在机器人**正在执行任务**时有意义（见[机器人状态]）；机器人空闲时说\
"那就放旁边吧/改放X"（如上一个请求被拒后改述）→ intent=task，结合[最近对话]\
推断对象与参照物输出完整新任务——注意动作映射："放旁边"= place_next_to、\
"放上面/叠上去"= place_on、"放进盒子"= place_in，绝不混用；
- 若当前处于"等待用户澄清"状态且用户的话是在回答澄清问题 → intent=clarify_answer：\
选某一个 → object_query 给出选择条件；说"都要/都移/两个都"→ select_all=true；\
澄清回答后面还带了新任务（如"都移进去，然后剩下的放右边"）→ 新任务放进 tasks 数组。

颜色枚举: red/blue/gray/yellow/green；形状枚举: cube/cylinder/banana/can/marker；\
类别枚举: cube/cylinder/cup/banana/can/marker/part（真实物品优先用 category：\
香蕉→banana、汤罐/罐头→can、杯子→cup、记号笔/笔→marker）；位置枚举: left/right。
中文颜色/位置必须翻译成上述英文枚举值。只输出 JSON，不要输出其他内容。

Schema:
{schema}
"""

FEWSHOT = [
    ("把蓝色方块放进右边的盒子",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"color":"blue",'
     '"shape":"cube"},"target_query":{"position_hint":"right"}}],"reply_text":""}'),
    # 模糊描述保持原样：即使场景里有多个红色物体，也输出一个任务，由程序判定是否询问
    ("把红色的东西放进左边盒子",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"color":"red"},'
     '"target_query":{"position_hint":"left"}}],"reply_text":""}'),
    ("把红色的东西放到黄色盒子里，蓝色的放到左边盒子",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"color":"red"},'
     '"target_query":{"color":"yellow"}},{"action":"place_in","object_query":{"color":"blue"},'
     '"target_query":{"position_hint":"left"}}],"reply_text":""}'),
    ("把所有东西都放进左边盒子",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{},'
     '"target_query":{"position_hint":"left"},"all_matching":true}],"reply_text":""}'),
    ("桌上最后一个东西放黄色盒子里",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"on_table":true},'
     '"target_query":{"color":"yellow"}}],"reply_text":""}'),
    ("把红色圆柱放到蓝色方块上面",
     '{"intent":"task","tasks":[{"action":"place_on","object_query":{"color":"red",'
     '"shape":"cylinder"},"reference_query":{"color":"blue","shape":"cube"}}],"reply_text":""}'),
    ("把蓝色方块放到红色方块旁边",
     '{"intent":"task","tasks":[{"action":"place_next_to","object_query":{"color":"blue",'
     '"shape":"cube"},"reference_query":{"color":"red","shape":"cube"}}],"reply_text":""}'),
    ("红色方块",
     '{"intent":"clarify_answer","object_query":{"color":"red","shape":"cube"},'
     '"reply_text":""}'),
    ("都移过去",
     '{"intent":"clarify_answer","select_all":true,"reply_text":""}'),
    ("把流水线上的红色零件都放进废料盒",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"color":"red"},'
     '"target_query":{"position_hint":"left"},"all_matching":true,"standing":true}],'
     '"reply_text":""}'),
    # 流水线场景：按类放置默认持续（零件源源不断），已有规则在跑也照常追加
    ("流水线上蓝色的放到黄色盒子里",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"color":"blue"},'
     '"target_query":{"color":"yellow"},"all_matching":true,"standing":true}],'
     '"reply_text":""}'),
    # 调整持续规则去向：一句话给出多条 → 全部 standing=true（同类自动替换旧规则）
    ("现在把红色的放到黄色盒子，蓝色的放到灰色盒子",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"color":"red"},'
     '"target_query":{"color":"yellow"},"all_matching":true,"standing":true},'
     '{"action":"place_in","object_query":{"color":"blue"},'
     '"target_query":{"color":"gray"},"all_matching":true,"standing":true}],'
     '"reply_text":""}'),
    ("把左边盒子里的红色圆柱拿出来放到桌上",
     '{"intent":"task","tasks":[{"action":"place_on_table","object_query":{"color":"red",'
     '"shape":"cylinder","on_table":false}}],"reply_text":""}'),
    ("把香蕉放进左边盒子",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"category":"banana"},'
     '"target_query":{"position_hint":"left"}}],"reply_text":""}'),
    ("把番茄汤罐放到右边盒子里",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"category":"can"},'
     '"target_query":{"position_hint":"right"}}],"reply_text":""}'),
    ("蓝色方块里面装了鸡蛋，很脆弱",
     '{"intent":"teach","object_query":{"color":"blue","shape":"cube"},'
     '"taught":{"fragile":true},"reply_text":""}'),
    ("红色圆柱很重，是金属的",
     '{"intent":"teach","object_query":{"color":"red","shape":"cylinder"},'
     '"taught":{"weight":"heavy","material":"metal"},"reply_text":""}'),
    ("停止抓红色",
     '{"intent":"control","control":"stop_rule","object_query":{"color":"red"},'
     '"reply_text":""}'),
    ("全部停止",
     '{"intent":"control","control":"cancel","reply_text":""}'),
    ("把桌子搬走",
     '{"intent":"unsupported","reply_text":"我的机械臂只能操作桌面上的小型物体，'
     '没办法搬动桌子。可以让我帮你把方块或圆柱放进盒子里。"}'),
]


class ParseError(Exception):
    """两次尝试后仍无法得到合法意图。对话层应降级为友好答复，绝不向上抛。"""


class IntentParser:
    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()

    def parse(self, user_text: str, snapshot: list[dict],
              awaiting_clarification: str | None = None,
              history: list[dict] | None = None,
              scene_desc: str | None = None,
              standing_rules: list[str] | None = None,
              robot_busy: bool | None = None) -> UserIntent:
        """history: 最近若干轮 [{"role": "user"|"assistant", "content": 文本}]，
        用于指代消解（"也放进去/另一个/最后一个"）。

        失败语义：抛 ParseError（含原因），不会抛底层异常。"""
        from lingxi.agent.llm_client import LLMInvalidResponse

        messages = self._build_messages(user_text, snapshot, awaiting_clarification,
                                        history, scene_desc, standing_rules, robot_busy)
        try:
            raw = self.llm.chat_json(messages)
        except LLMInvalidResponse as e:
            raise ParseError(str(e)) from e
        try:
            return UserIntent.model_validate_json(raw)
        except ValidationError as first_err:
            # 一次修复重试：把校验错误回喂给模型
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user",
                             "content": "上面的 JSON 不符合 Schema，请严格按 Schema 重新输出。"})
            try:
                return UserIntent.model_validate_json(self.llm.chat_json(messages))
            except (ValidationError, LLMInvalidResponse) as e:
                raise ParseError(f"意图解析两次失败: {e}") from first_err

    def _build_messages(self, user_text, snapshot, awaiting_clarification,
                        history=None, scene_desc=None, standing_rules=None,
                        robot_busy=None):
        from lingxi.agent.schemas import intent_json_schema

        scene_brief = [
            {"id": e["id"], **e["attributes"],
             "inside": e["state"].get("inside"), "grasped": e["state"]["grasped"]}
            for e in snapshot
        ]
        messages = [{"role": "system", "content": SYSTEM_PROMPT.format(
            schema=json.dumps(intent_json_schema(), ensure_ascii=False))}]
        for q, a in FEWSHOT:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": a})
        context = ""
        if scene_desc:
            context += f"[场景说明] {scene_desc}\n\n"
        if standing_rules:
            context += ("[当前持续规则] " + "；".join(standing_rules)
                        + "\n（用户要求调整/交换这些规则的去向时，输出调整后的完整"
                          " standing=true 任务列表，同一类零件的新规则会替换旧规则）\n\n")
        context += f"当前场景对象:\n{json.dumps(scene_brief, ensure_ascii=False)}\n"
        if history:
            recent = "\n".join(
                f"{'用户' if m['role'] == 'user' else '机器人'}：{m['content']}"
                for m in history)
            context += f"\n[最近对话]\n{recent}\n"
        if robot_busy is not None:
            context += ("[机器人状态] " + ("正在执行任务（modify 可用）"
                        if robot_busy else
                        "空闲，没有执行中的任务（'改成/那就…吧'应解析为新任务）") + "\n")
        if awaiting_clarification:
            context += f"\n[状态] 机器人刚问了澄清问题：「{awaiting_clarification}」，用户的话可能是在回答它。\n"
        messages.append({"role": "user", "content": context + f"\n用户说：{user_text}"})
        return messages
