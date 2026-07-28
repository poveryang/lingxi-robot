"""意图解析器：自然语言 + 场景图 → UserIntent（Pydantic 校验，失败重试一次）。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from lingxi.agent.json_decode import DuplicateKeyInfo, loads_preserving_duplicates
from lingxi.agent.llm_client import LLMClient
from lingxi.agent.schemas import UserIntent


@dataclass
class IntentNormalizeMeta:
    """normalize 侧车信息：重复键与被降级的 target 语义（供对话层日志/守卫）。"""

    duplicates: list[DuplicateKeyInfo] = field(default_factory=list)
    cleared_position_hints: list[dict[str, Any]] = field(default_factory=list)

    def position_hint_flags(self, path_contains: str = "target_query") -> tuple[bool, bool]:
        """返回 (duplicate, conflict)；默认只看 target_query 路径上的 position_hint。"""
        dups = [
            d for d in self.duplicates
            if d.key == "position_hint" and path_contains in d.path
        ]
        return (bool(dups), any(d.conflict for d in dups))

SYSTEM_PROMPT = """你是桌面机器人"灵犀"的意图解析器。机器人只有一条 Franka Panda 机械臂，\
只能对桌面工作区内的小型可抓取物体执行：pick（抓取）、place_in（放入容器）、\
place_on（叠放到另一个物体上，参照物填 reference_query）、\
place_next_to（放到某物体旁边，参照物填 reference_query）、\
place_on_table（拿出来放回桌面）、inspect（腕拍留档，不搬运不放盒）。

你的唯一职责是把用户的话解析为 JSON（符合下方 Schema），不要执行任何选择：
- 用户描述物体/容器时，输出查询条件（color/shape/category/position_hint/on_table），由程序去匹配；
- 不要替用户在多个候选中做决定：描述可能匹配多个物体时（如"红色的东西"），\
保持查询条件原样输出为一个任务，绝不自行枚举成多个具体任务——是否需要询问由程序判定；\
只有用户明确说"所有/全部/都"才用 all_matching 或多任务展开；
- 状态性描述用 on_table 表达："桌上剩下的/最后一个/还没放的"→ on_table=true；
  "盒子里的那个"→ on_table=false。看场景对象的 inside 字段就能判断哪些还在桌上；
- 结合对话历史消解指代："也放进去/放同一个盒子"→ 沿用上文的目标容器；
  "另一个/剩下那个"→ 结合上文和场景状态推断查询条件；
- 若原句包含单数代词（"它/这个/那个"），只做标记 `contains_pronoun=true`；
  若包含复数代词（"它们/这些/那些/那两个/这两个"）标记 `contains_plural_pronoun=true`；
  不要在 JSON 里臆造 object_id，实际指代由程序侧确定性消解；
  category/shape 只能填类别枚举（can/plate/box…），禁止把 safe_can_01、plate_01
  等实例 ID 写入 category；若确需点名实例，用 object_id 字段；
- 一句话包含多个任务（如"把A放X，把B放Y"）→ intent=task，tasks 数组按顺序列出每个子任务；
- place_in/place_on/place_next_to/place_on_table 已包含抓取过程，不要拆成 pick+place 两个任务；\
pick 只用于"拿起来/举着"这类只抓不放的指令；\
"把X（从盒子里）拿出来放到桌上/放回桌面"→ action=place_on_table（object_query 可用 on_table=false）；
- inspect 语义是"拍照质检留档"：只做 action=inspect；未说放置就不要追加 place；
  "逐个质检/一个个质检/挨个检查/逐个质检这些包装"→ action=inspect + all_matching=true
  （可带 object_query.category=box）；单独说"逐个质检"同样 all_matching=true；
  "质检这个包装/检查这个盒子"→ action=inspect + object_query；
- "把包装盒/成品盒放到中间平台/检视平台/平台"（复数或未指明某一个）→ place_on +
  all_matching=true + reference_query.category=platform（不要写 object_id）；
  复合句若含「逐个/一个个/挨个」+ 平台 + 质检 → 仍输出
  [place_on(all)+platform, inspect(all)]（可再加分盒 place_in）；
  **程序会按件交错展开**（一件：上平台→质检→分盒），不要理解成先全部堆上平台；
- 用户明确要求质检后分盒（"OK放左边/NG放右边/合格进OK盒/不合格进NG盒"等）→
  在 inspect 之后追加两条 place_in（仍是原语组合，不是新模式）：
  place_in(object_query={{category:box,is_ng:false}}, target left/OK) all_matching +
  place_in(object_query={{category:box,is_ng:true}}, target right/NG) all_matching；
  完整示例："放到平台逐个质检，OK放左边否则右边"→
  [place_on+platform, inspect, place_in OK, place_in NG]（均 all_matching）；
- 持续性任务（流水线场景说"把…都放进…"，或用户说"一直/持续/每当来一个就…"）\
→ standing=true（常驻规则，之后新出现的匹配物体也自动处理）；\
流水线场景中按类别描述一类零件的放置指令（如"挂锁放到左边物料盒"、"夹钳放到右边物料盒"，\
亦兼容旧称废料盒/成品盒），\
零件会源源不断到来，默认就是持续任务 → standing=true；\
已有持续任务在跑时再下新的持续指令且未要求停旧规则 → standing_mode=append（默认也可省略），\
照常输出 standing=true 任务（规则会追加，同类替换旧规则）；\
用户要求"停A改B/别再抓A改抓B/不要A了改成B"→ standing_mode=replace，\
tasks 只列新规则（旧规则由程序原子清除，不要同时再输出 stop_rule）；\
用户要求调整/交换现有持续规则的去向（见[当前持续规则]）→ standing_mode=replace，\
输出调整后的全部 standing=true 任务；\
"再加一条/另外把…"→ standing_mode=append；
- 用户说"所有/全部/每个东西"→ 对应子任务 all_matching=true；
  成品包装场景说"包装盒/成品盒"（未点名某一个）做放置时默认 all_matching=true；
- 超出能力的请求（搬桌子、倒水、开灯等）→ intent=unsupported，并在 reply_text 里\
说明能力边界、给出可行的替代建议；
- 用户告知物体的物理属性（"X 是易碎的/易破的/里面装了鸡蛋/是玻璃做的/很重"）→ intent=teach，\
object_query 指明对象，taught 给出属性（fragile=易碎/breakable=易破/\
weight=light|heavy/material=glass|ceramic|metal|wood|plastic/stackable）；\
这不是任务，不移动物体；
- 用户纠正识别错误（"那不是苹果/你认错了/那个其实是网球"）→ intent=correct，\
object_query 指被纠正的对象（若能解析），correct_label 填用户给出的正确名称（可空）；
- 问候/闲聊/询问能力 → intent=chitchat，reply_text 里友好回应；
- reply_text 使用自然口语，通常不超过两个短句、40 个汉字，不输出技术实现细节；
- 回答确认问题时理解自然表达（如“就是它/找对了/换一个/先不学/记下来吧”），\
不要要求用户必须回答固定的“是/不是”；
- "暂停/等一下/先停一下"→ control=pause（可继续）；"继续"→ control=resume；\
"取消/算了/停止/不用做了/结束/全部停止/停止分拣"→ control=cancel（终止任务与全部持续规则）；\
"停止抓挂锁/别再分拣夹钳了"（指明了某一类）→ control=stop_rule 且 object_query 给出该类条件\
（只停这一条规则，其余持续任务继续）；\
"改成…/换成…"→ control=modify 且同时给出新的 object_query/target_query——\
但 modify 仅在机器人**正在执行任务**时有意义（见[机器人状态]）；机器人空闲时说\
"那就放旁边吧/改放X"（如上一个请求被拒后改述）→ intent=task，结合[最近对话]\
推断对象与参照物输出完整新任务——注意动作映射："放旁边"= place_next_to、\
"放上面/叠上去"= place_on、"放进盒子"= place_in，绝不混用；
- 若当前处于"等待用户澄清"状态且用户的话是在回答澄清问题 → intent=clarify_answer：\
选某一个 → object_query 给出选择条件；说"都要/都移/两个都"→ select_all=true；\
澄清回答后面还带了新任务（如"都移进去，然后剩下的放右边"）→ 新任务放进 tasks 数组；\
但若用户发出完整新任务（含动作词，非在回答当前澄清）→ intent=task 覆盖旧澄清，不要标 clarify_answer。

颜色枚举: red/blue/gray/yellow/green；\
类别枚举：box(果冻盒/包装盒/成品盒)/banana/apple/can(罐头)/plate(盘子)/cube(魔方)/\
padlock(挂锁)/foam_brick(泡棉块)/clamp(夹钳)/platform(中间平台/检视平台/平台)；兼容旧词 part。位置枚举: left/right。
中文颜色/位置必须翻译成上述英文枚举值。只输出 JSON，不要输出其他内容。

Schema:
{schema}
"""

FEWSHOT = [
    ("把香蕉放进右边的盒子",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"category":"banana"},'
     '"target_query":{"position_hint":"right"}}],"reply_text":""}'),
    ("把红色的东西放进左边盒子",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"color":"red"},'
     '"target_query":{"position_hint":"left"}}],"reply_text":""}'),
    ("把苹果放到黄色盒子里，罐头放到左边盒子",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"category":"apple"},'
     '"target_query":{"color":"yellow"}},{"action":"place_in","object_query":{'
     '"category":"can"},"target_query":{"position_hint":"left"}}],"reply_text":""}'),
    ("把所有东西都放进左边盒子",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{},'
     '"target_query":{"position_hint":"left"},"all_matching":true}],"reply_text":""}'),
    ("桌上最后一个东西放黄色盒子里",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"on_table":true},'
     '"target_query":{"color":"yellow"}}],"reply_text":""}'),
    ("把果冻盒放到苹果上面",
     '{"intent":"task","tasks":[{"action":"place_on","object_query":{"category":"box"},'
     '"reference_query":{"category":"apple"}}],"reply_text":""}'),
    ("把香蕉放到苹果旁边",
     '{"intent":"task","tasks":[{"action":"place_next_to","object_query":{"category":"banana"},'
     '"reference_query":{"category":"apple"}}],"reply_text":""}'),
    ("逐个质检",
     '{"intent":"task","tasks":[{"action":"inspect","object_query":{"category":"box"},'
     '"all_matching":true}],"reply_text":""}'),
    ("逐个质检这些包装",
     '{"intent":"task","tasks":[{"action":"inspect","object_query":{"category":"box"},'
     '"all_matching":true}],"reply_text":""}'),
    ("质检这个包装",
     '{"intent":"task","tasks":[{"action":"inspect","object_query":{"category":"box"}}],'
     '"reply_text":""}'),
    ("把包装盒放到中间平台,逐个质检",
     '{"intent":"task","tasks":[{"action":"place_on","object_query":{"category":"box"},'
     '"reference_query":{"category":"platform"},"all_matching":true},'
     '{"action":"inspect","object_query":{"category":"box"},"all_matching":true}],'
     '"reply_text":""}'),
    ("把桌上的盒子逐个放到中间平台进行质检，OK 放左边，否则放右边",
     '{"intent":"task","tasks":[{"action":"place_on","object_query":{"category":"box"},'
     '"reference_query":{"category":"platform"},"all_matching":true},'
     '{"action":"inspect","object_query":{"category":"box"},"all_matching":true},'
     '{"action":"place_in","object_query":{"category":"box","is_ng":false},'
     '"target_query":{"position_hint":"left"},"all_matching":true},'
     '{"action":"place_in","object_query":{"category":"box","is_ng":true},'
     '"target_query":{"position_hint":"right"},"all_matching":true}],'
     '"reply_text":""}'),
    ("逐个质检，NG放NG盒，其余放OK盒",
     '{"intent":"task","tasks":[{"action":"inspect","object_query":{"category":"box"},'
     '"all_matching":true},'
     '{"action":"place_in","object_query":{"category":"box","is_ng":false},'
     '"target_query":{"position_hint":"left"},"all_matching":true},'
     '{"action":"place_in","object_query":{"category":"box","is_ng":true},'
     '"target_query":{"position_hint":"right"},"all_matching":true}],'
     '"reply_text":""}'),
    ("苹果",
     '{"intent":"clarify_answer","object_query":{"category":"apple"},'
     '"reply_text":""}'),
    ("都移过去",
     '{"intent":"clarify_answer","select_all":true,"reply_text":""}'),
    ("把流水线上的挂锁都放进左边物料盒",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"category":"padlock"},'
     '"target_query":{"position_hint":"left"},"all_matching":true,"standing":true}],'
     '"reply_text":""}'),
    ("把流水线上的挂锁都放进废料盒",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"category":"padlock"},'
     '"target_query":{"position_hint":"left"},"all_matching":true,"standing":true}],'
     '"reply_text":""}'),
    ("流水上泡棉块放到黄色盒子里",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"category":"foam_brick"},'
     '"target_query":{"color":"yellow"},"all_matching":true,"standing":true}],'
     '"reply_text":""}'),
    ("现在把挂锁放到黄色盒子，泡棉块放到灰色盒子",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"category":"padlock"},'
     '"target_query":{"color":"yellow"},"all_matching":true,"standing":true},'
     '{"action":"place_in","object_query":{"category":"foam_brick"},'
     '"target_query":{"color":"gray"},"all_matching":true,"standing":true}],'
     '"reply_text":""}'),
    ("把左边盒子里的果冻盒拿出来放到桌上",
     '{"intent":"task","tasks":[{"action":"place_on_table","object_query":{"category":"box",'
     '"on_table":false}}],"reply_text":""}'),
    ("把香蕉放进左边盒子",
     '{"intent":"task","tasks":[{"action":"place_in","object_query":{"category":"banana"},'
     '"target_query":{"position_hint":"left"}}],"reply_text":""}'),
    ("把香蕉放到盘子里",
     '{"intent":"task","tasks":[{"action":"place_on","object_query":{"category":"banana"},'
     '"reference_query":{"category":"plate"}}],"reply_text":""}'),
    ("这个盘子很脆弱",
     '{"intent":"teach","object_query":{"category":"plate"},'
     '"taught":{"fragile":true},"reply_text":""}'),
    ("那个不是盘子，是罐头",
     '{"intent":"correct","object_query":{"category":"plate"},'
     '"correct_label":"魔方","reply_text":""}'),
    ("你认错了",
     '{"intent":"correct","reply_text":""}'),
    ("停止抓挂锁",
     '{"intent":"control","control":"stop_rule","object_query":{"category":"padlock"},'
     '"reply_text":""}'),
    ("别再抓挂锁，改把夹钳放进黄色盒子",
     '{"intent":"task","standing_mode":"replace","tasks":[{"action":"place_in",'
     '"object_query":{"category":"clamp"},"target_query":{"color":"yellow"},'
     '"all_matching":true,"standing":true}],"reply_text":""}'),
    ("再加一条：挂锁也放进废料盒",
     '{"intent":"task","standing_mode":"append","tasks":[{"action":"place_in",'
     '"object_query":{"category":"padlock"},"target_query":{"position_hint":"left"},'
     '"all_matching":true,"standing":true}],"reply_text":""}'),
    ("全部停止",
     '{"intent":"control","control":"cancel","reply_text":""}'),
    ("把桌子搬走",
     '{"intent":"unsupported","reply_text":"我的机械臂只能操作桌面上的小型物体，'
     '没办法搬动桌子。可以让我帮你把苹果或香蕉放进盒子里。"}'),
]


class ParseError(Exception):
    """两次尝试后仍无法得到合法意图。对话层应降级为友好答复，绝不向上抛。"""


def _clear_duplicate_position_hints(
    data: dict, duplicates: list[DuplicateKeyInfo], meta: IntentNormalizeMeta,
) -> None:
    """重复/冲突的 target_query.position_hint 降为未指定，交 resolver 澄清。"""
    target_dups = [
        d for d in duplicates
        if d.key == "position_hint" and "target_query" in d.path
    ]
    if not target_dups:
        return

    def clear_in(target: dict | None, path: str, info: DuplicateKeyInfo) -> None:
        if not isinstance(target, dict) or "position_hint" not in target:
            # 末次值可能已被别处处理；仍记录原始重复语义
            pass
        before = dict(target) if isinstance(target, dict) else {}
        if isinstance(target, dict):
            target.pop("position_hint", None)
        meta.cleared_position_hints.append({
            "path": path,
            "values": list(info.values),
            "conflict": info.conflict,
            "target_before": {k: before.get(k) for k in ("position_hint", "color", "target_id")
                              if k in before},
        })

    for info in target_dups:
        path = info.path
        # tasks[i].target_query.position_hint
        if path.startswith("tasks[") and ".target_query.position_hint" in path:
            try:
                idx = int(path.split("[", 1)[1].split("]", 1)[0])
            except (IndexError, ValueError):
                continue
            tasks = data.get("tasks") or []
            if isinstance(tasks, list) and 0 <= idx < len(tasks) and isinstance(tasks[idx], dict):
                clear_in(tasks[idx].get("target_query"), path, info)
        elif path == "target_query.position_hint":
            clear_in(data.get("target_query"), path, info)


def normalize_intent_json(raw: str, user_text: str,
                          awaiting_clarification: str | None = None,
                          meta: IntentNormalizeMeta | None = None) -> str:
    """Schema 前的确定性纠偏；只修能由原文和当前问题唯一确定的字段错位。"""
    meta = meta if meta is not None else IntentNormalizeMeta()
    try:
        loaded = loads_preserving_duplicates(raw)
        data = loaded.data
        meta.duplicates = list(loaded.duplicates)
    except (TypeError, json.JSONDecodeError):
        return raw
    if not isinstance(data, dict):
        return raw

    # 重复 position_hint：不静默 last-wins，降为未指定。
    _clear_duplicate_position_hints(data, meta.duplicates, meta)

    # ObjectQuery.category 合法枚举（与 schemas.ObjectQuery 同步）
    _VALID_OBJ_CATEGORIES = frozenset({
        "box", "banana", "apple", "cube", "cup", "ball", "can", "plate",
        "padlock", "foam_brick", "clamp", "part", "platform",
    })
    _VALID_OBJ_SHAPES = frozenset({
        "box", "banana", "apple", "rubiks", "cup", "ball",
        "padlock", "foam_brick", "wrench",
        "cube", "cylinder", "can", "plate", "marker", "clamp",
        "platform",
    })

    def _fix_platform_reference(query: dict) -> dict:
        """中间/检视平台常被写成非法 category/object_id；归一成 category=platform。"""
        out = dict(query)
        ph = out.get("position_hint")
        if isinstance(ph, str) and ph.lower() in {
            "center", "middle", "front", "central", "中间", "中央", "前面",
        }:
            out.pop("position_hint", None)
            out.setdefault("category", "platform")
        cat = out.get("category")
        if isinstance(cat, str):
            cl = cat.lower()
            if cl in ("inspect_platform", "inspect", "inspect_platform_01") \
                    or cl.startswith("inspect_platform"):
                out["category"] = "platform"
                if out.get("object_id") in (None, cat, "inspect_platform_01"):
                    out.pop("object_id", None)
        oid = out.get("object_id")
        if isinstance(oid, str) and oid.startswith("inspect_platform"):
            out["object_id"] = "inspect_platform_01"
            out.setdefault("category", "platform")
        return out

    def _coerce_leaked_instance_id(query: dict, *, id_key: str = "object_id") -> dict:
        """LLM 把 safe_can_01/plate_01 误写入 category/shape → 迁到 id 并回填合法类别。

        日志证据：ui_20260726_190820「把它放到盘子上」→ category=safe_can_01/plate_01
        导致 Pydantic 校验失败、整句无法理解。
        """
        from lingxi.scene.catalog import OBJECT_META

        out = dict(query)
        leaked = None
        for key in ("category", "shape"):
            val = out.get(key)
            if isinstance(val, str) and val in OBJECT_META:
                leaked = val
                break
        if leaked is None:
            return out
        if not out.get(id_key):
            out[id_key] = leaked
        meta = OBJECT_META[leaked]
        meta_cat = meta.get("category")
        if meta_cat in _VALID_OBJ_CATEGORIES:
            out["category"] = meta_cat
        elif out.get("category") == leaked:
            out.pop("category", None)
        meta_shape = meta.get("shape")
        if meta_shape in _VALID_OBJ_SHAPES:
            if out.get("shape") in (None, leaked):
                out["shape"] = meta_shape
        elif out.get("shape") == leaked:
            out.pop("shape", None)
        return out

    def _coerce_target_leaked_id(query: dict) -> dict:
        """target_query 里误写的实例 ID（category=left_bin_01）→ target_id。"""
        from lingxi.scene.catalog import OBJECT_META

        out = dict(query)
        for key in ("category", "shape", "target_id"):
            val = out.get(key)
            if not (isinstance(val, str) and val in OBJECT_META):
                continue
            if key != "target_id":
                out.setdefault("target_id", val)
                out.pop(key, None)
            meta = OBJECT_META[val]
            ph = meta.get("position_hint")
            if ph in ("left", "right") and not out.get("position_hint"):
                out["position_hint"] = ph
            color = meta.get("color")
            if color in ("gray", "yellow") and not out.get("color"):
                out["color"] = color
            break
        return out

    def _fix_object_query(query: dict) -> dict:
        out = _coerce_leaked_instance_id(_fix_platform_reference(query))
        # LLM 偶发把 is_ng 写成字符串
        if "is_ng" in out and not isinstance(out["is_ng"], bool):
            val = out["is_ng"]
            if isinstance(val, str):
                low = val.strip().lower()
                if low in ("true", "1", "yes", "ng", "不合格"):
                    out["is_ng"] = True
                elif low in ("false", "0", "no", "ok", "合格"):
                    out["is_ng"] = False
                else:
                    out.pop("is_ng", None)
            else:
                out.pop("is_ng", None)
        return out

    def _coerce_guest_cube_query(query: dict, text: str) -> dict:
        """原文含魔方/彩色方块时，强制 guest cube 查询（防 padlock+rubiks_01 误标）。"""
        out = dict(query)
        mentions_cube = any(m in text for m in ("魔方", "彩色方块", "彩色立方"))
        oid = out.get("object_id")
        cat = out.get("category")
        shape = out.get("shape")
        if mentions_cube or oid == "rubiks_01" or cat == "rubiks" or shape == "rubiks":
            out["category"] = "cube"
            out["shape"] = "rubiks"
            # 确认前 guest 不在闭集快照；臆造/泄漏的 object_id 会导致 NOT_FOUND 且不进 OVD
            if oid in (None, "rubiks_01") or mentions_cube:
                out.pop("object_id", None)
        return out

    text = user_text or ""
    # 盘子是可承载参照物而非 container。此时原始 JSON 中的 category 尚未被
    # TargetQuery schema 丢弃，可精确改写对应子任务。
    if data.get("intent") == "task":
        for task in data.get("tasks") or []:
            if not isinstance(task, dict):
                continue
            def _is_plate_query(q: dict | None) -> bool:
                if not isinstance(q, dict):
                    return False
                if q.get("category") == "plate" or q.get("shape") == "plate":
                    return True
                oid = q.get("object_id") or q.get("target_id")
                return isinstance(oid, str) and (
                    oid == "plate_01" or oid.startswith("plate_")
                )

            # 盘子是叠放参照物不是料盒：place_in(+target 或误写的 reference)→ place_on
            # 日志：ui_20260726_192210「把它放到盘子里面去」被标成 place_in +
            # reference_query=plate，空 target → 误问「哪个盒子」
            if task.get("action") == "place_in":
                target = task.get("target_query")
                ref0 = task.get("reference_query")
                plate_src = (target if _is_plate_query(target)
                             else ref0 if _is_plate_query(ref0) else None)
                if plate_src is not None:
                    plate_ref: dict[str, Any] = {"category": "plate"}
                    oid = plate_src.get("object_id") or plate_src.get("target_id")
                    if isinstance(oid, str) and oid.startswith("plate"):
                        plate_ref["object_id"] = oid
                    task["action"] = "place_on"
                    task["reference_query"] = plate_ref
                    task.pop("target_query", None)
            ref = task.get("reference_query")
            if isinstance(ref, dict):
                task["reference_query"] = _coerce_leaked_instance_id(
                    _fix_platform_reference(ref))
            objq = task.get("object_query")
            if isinstance(objq, dict):
                task["object_query"] = _coerce_guest_cube_query(
                    _fix_object_query(objq), text)
            tq = task.get("target_query")
            if isinstance(tq, dict):
                task["target_query"] = _coerce_target_leaked_id(tq)
            # 流水线料盒：播报名已改为物料盒；旧称废料盒/成品盒仍可从原文定左右
            if task.get("action") == "place_in":
                tq = task.get("target_query")
                if not isinstance(tq, dict):
                    tq = {}
                    task["target_query"] = tq
                if not (tq.get("position_hint") or tq.get("color")
                        or tq.get("target_id")):
                    if any(m in text for m in (
                        "废料盒", "左边物料盒", "左侧物料盒",
                        "左边的物料盒", "左物料盒",
                    )):
                        tq["position_hint"] = "left"
                    elif any(m in text for m in (
                        "右边物料盒", "右侧物料盒",
                        "右边的物料盒", "右物料盒",
                    )):
                        tq["position_hint"] = "right"
                    elif ("成品盒" in text
                          and any(m in text for m in (
                              "夹钳", "泡棉", "挂锁", "流水", "零件"))):
                        tq["position_hint"] = "right"
            # 「提/拿/抓起来」被误标成 inspect → pick（魔方指认前常见）
            if (task.get("action") == "inspect"
                    and any(m in text for m in ("提起来", "拿起来", "抓起来", "捡起来"))
                    and not any(m in text for m in ("质检", "检查", "拍照", "拍一张"))):
                task["action"] = "pick"
            # 「逐个/一个个/挨个」质检 → all_matching（与 few-shot 对齐的确定性纠偏）
            if (task.get("action") == "inspect"
                    and not task.get("all_matching")
                    and any(m in text for m in ("逐个", "一个个", "挨个"))):
                task["all_matching"] = True
            # 「包装盒/成品盒」未点名某一个的 place_on → all_matching
            if (task.get("action") in ("place_on", "place_in", "place_next_to")
                    and not task.get("all_matching")
                    and isinstance(task.get("object_query"), dict)
                    and task["object_query"].get("category") == "box"
                    and any(m in text for m in ("包装盒", "成品盒", "这些包装", "所有包装"))
                    and not any(m in text for m in ("这个包装", "那个包装", "这个成品", "那个成品"))):
                task["all_matching"] = True
        # 用户说了分盒/上平台但模型漏步骤：确定性补齐（仍是原语组合）
        tasks = [t for t in (data.get("tasks") or []) if isinstance(t, dict)]
        wants_qc = any(m in text for m in ("质检", "检查", "拍照"))
        wants_platform = any(m in text for m in ("平台", "检视台", "中间台"))
        wants_route = wants_qc and any(m in text for m in (
            "放左边", "放右边", "OK盒", "NG盒", "ok盒", "ng盒",
            "合格", "不合格", "否则放", "其余放",
        ))
        has_place_on_plat = any(
            t.get("action") == "place_on"
            and isinstance(t.get("reference_query"), dict)
            and t["reference_query"].get("category") == "platform"
            for t in tasks
        )
        has_inspect = any(t.get("action") == "inspect" for t in tasks)
        has_ng_route = any(
            t.get("action") == "place_in"
            and isinstance(t.get("object_query"), dict)
            and t["object_query"].get("is_ng") is True
            for t in tasks
        )
        has_ok_route = any(
            t.get("action") == "place_in"
            and isinstance(t.get("object_query"), dict)
            and t["object_query"].get("is_ng") is False
            for t in tasks
        )
        if wants_platform and wants_qc and not has_place_on_plat:
            tasks.insert(0, {
                "action": "place_on",
                "object_query": {"category": "box"},
                "reference_query": {"category": "platform"},
                "all_matching": True,
            })
            has_place_on_plat = True
        if (wants_route or (wants_platform and wants_qc)) and not has_inspect:
            # 插在 place_on 之后、分盒之前
            insert_at = 1 if has_place_on_plat else 0
            tasks.insert(insert_at, {
                "action": "inspect",
                "object_query": {"category": "box"},
                "all_matching": True,
            })
            has_inspect = True
        if wants_route and (not has_ok_route or not has_ng_route):
            if not has_ok_route:
                tasks.append({
                    "action": "place_in",
                    "object_query": {"category": "box", "is_ng": False},
                    "target_query": {"position_hint": "left"},
                    "all_matching": True,
                })
            if not has_ng_route:
                tasks.append({
                    "action": "place_in",
                    "object_query": {"category": "box", "is_ng": True},
                    "target_query": {"position_hint": "right"},
                    "all_matching": True,
                })
        data["tasks"] = tasks

    # 回答“左边那个”时模型偶尔把容器方位塞进 object_query；当前明确在问
    # 盒子/容器时转成 target_query，防止 position_hint 被 schema 丢弃。
    awaiting = awaiting_clarification or ""
    if (data.get("intent") == "clarify_answer"
            and any(word in awaiting for word in ("盒子", "容器"))
            and not data.get("target_query")):
        obj = data.get("object_query")
        if isinstance(obj, dict):
            target = {}
            if obj.get("position_hint") in ("left", "right"):
                target["position_hint"] = obj["position_hint"]
            if obj.get("color") in ("gray", "yellow"):
                target["color"] = obj["color"]
            if target:
                data["target_query"] = target
                data.pop("object_query", None)
    if data.get("intent") == "clarify_answer" and isinstance(data.get("reference_query"), dict):
        data["reference_query"] = _fix_platform_reference(data["reference_query"])
    return json.dumps(data, ensure_ascii=False)


class IntentParser:
    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()
        self.last_meta: IntentNormalizeMeta = IntentNormalizeMeta()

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
        meta = IntentNormalizeMeta()
        normalized = normalize_intent_json(
            raw, user_text, awaiting_clarification, meta=meta)
        self.last_meta = meta
        try:
            return UserIntent.model_validate_json(normalized)
        except ValidationError as first_err:
            # 一次修复重试：把校验错误回喂给模型
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user",
                             "content": "上面的 JSON 不符合 Schema，请严格按 Schema 重新输出。"})
            try:
                fixed = self.llm.chat_json(messages)
                meta = IntentNormalizeMeta()
                fixed = normalize_intent_json(
                    fixed, user_text, awaiting_clarification, meta=meta)
                self.last_meta = meta
                return UserIntent.model_validate_json(fixed)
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
                        + "\n（追加→standing_mode=append；停旧改新/交换去向→standing_mode=replace；"
                          "append 时同一类零件的新规则会替换旧规则）\n\n")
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
