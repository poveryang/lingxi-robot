"""LLM 原始 JSON 在 Pydantic 丢弃错位字段前的确定性纠偏。"""

import json

from lingxi.agent.parser import normalize_intent_json
from lingxi.agent.schemas import ActionType, UserIntent


def test_plate_shape_target_becomes_place_on_reference():
    raw = json.dumps({
        "intent": "task",
        "tasks": [{
            "action": "place_in",
            "object_query": {"category": "banana"},
            "target_query": {"shape": "plate"},
        }],
    })
    data = json.loads(normalize_intent_json(raw, "把香蕉放到盘子里"))
    task = data["tasks"][0]
    assert task["action"] == "place_on"
    assert task["reference_query"] == {"category": "plate"}
    assert "target_query" not in task
    parsed = UserIntent.model_validate(data)
    assert parsed.tasks[0].action == ActionType.PLACE_ON
    assert parsed.tasks[0].reference_query.category == "plate"


def test_left_box_answer_moves_object_query_to_target_query():
    raw = json.dumps({
        "intent": "clarify_answer",
        "object_query": {"category": "box", "position_hint": "left"},
    })
    data = json.loads(normalize_intent_json(
        raw, "左边那个", "你希望我放进哪个盒子？"))
    assert data["target_query"] == {"position_hint": "left"}
    assert "object_query" not in data


def test_center_platform_reference_normalized_and_box_place_gets_all_matching():
    raw = json.dumps({
        "intent": "task",
        "tasks": [{
            "action": "place_on",
            "object_query": {"category": "box"},
            "reference_query": {"position_hint": "center"},
            "all_matching": False,
        }, {
            "action": "inspect",
            "object_query": {"category": "box"},
            "all_matching": False,
        }],
    })
    data = json.loads(normalize_intent_json(raw, "把包装盒放到中间平台,逐个质检"))
    place, inspect = data["tasks"]
    assert place["reference_query"] == {"category": "platform"}
    assert place["all_matching"] is True
    assert inspect["all_matching"] is True
    parsed = UserIntent.model_validate(data)
    assert parsed.tasks[0].reference_query.category == "platform"
    assert parsed.tasks[0].all_matching is True
    assert parsed.tasks[1].all_matching is True


def test_inspect_platform_01_category_coerced_to_platform():
    raw = json.dumps({
        "intent": "task",
        "tasks": [{
            "action": "place_on",
            "object_query": {"category": "box"},
            "reference_query": {"category": "inspect_platform_01"},
            "all_matching": True,
        }],
    })
    data = json.loads(normalize_intent_json(raw, "放到中间平台,逐个质检"))
    assert data["tasks"][0]["reference_query"]["category"] == "platform"
    parsed = UserIntent.model_validate(data)
    assert parsed.tasks[0].reference_query.category == "platform"


def test_route_phrase_injects_ok_ng_place_in_after_inspect():
    raw = json.dumps({
        "intent": "task",
        "tasks": [{
            "action": "inspect",
            "object_query": {"category": "box"},
            "all_matching": True,
        }],
    })
    data = json.loads(normalize_intent_json(
        raw, "逐个质检，OK 放左边，否则放右边"))
    actions = [t["action"] for t in data["tasks"]]
    assert actions.count("inspect") >= 1
    assert actions.count("place_in") == 2
    routes = [t for t in data["tasks"] if t["action"] == "place_in"]
    assert {t["object_query"]["is_ng"] for t in routes} == {False, True}
    parsed = UserIntent.model_validate(data)
    assert any(t.object_query.is_ng is False for t in parsed.tasks
               if t.action == ActionType.PLACE_IN)
    assert any(t.object_query.is_ng is True for t in parsed.tasks
               if t.action == ActionType.PLACE_IN)


def test_platform_qc_phrase_injects_place_on_when_model_omits_it():
    raw = json.dumps({
        "intent": "task",
        "tasks": [{
            "action": "inspect",
            "object_query": {"category": "box"},
            "all_matching": True,
        }],
    })
    data = json.loads(normalize_intent_json(
        raw, "把成品逐个放到中间平台进行质检，合格的放左边，否则放右边"))
    assert data["tasks"][0]["action"] == "place_on"
    assert data["tasks"][0]["reference_query"]["category"] == "platform"
    assert any(t["action"] == "inspect" for t in data["tasks"])
    assert sum(1 for t in data["tasks"] if t["action"] == "place_in") == 2


def test_rubiks_mislabel_coerced_to_guest_cube_pick():
    """LLM 常把「魔方提起来」标成 inspect+padlock+rubiks_01，须纠成 guest pick。"""
    raw = json.dumps({
        "intent": "task",
        "tasks": [{
            "action": "inspect",
            "object_query": {"category": "padlock", "object_id": "rubiks_01"},
            "contains_pronoun": True,
        }],
        "reply_text": "好的，我来提一提这个魔方。",
    })
    data = json.loads(normalize_intent_json(raw, "魔方提起来。"))
    task = data["tasks"][0]
    assert task["action"] == "pick"
    assert task["object_query"]["category"] == "cube"
    assert task["object_query"]["shape"] == "rubiks"
    assert "object_id" not in task["object_query"]


def test_leaked_instance_ids_in_category_coerced_for_place_on():
    """「把它放到盘子上」LLM 误写 category=safe_can_01/plate_01 → 须可过 schema。"""
    raw = json.dumps({
        "intent": "task",
        "tasks": [{
            "action": "place_on",
            "object_query": {"category": "safe_can_01"},
            "reference_query": {"category": "plate_01"},
        }],
        "reply_text": "",
    })
    data = json.loads(normalize_intent_json(raw, "把它放到盘子上"))
    task = data["tasks"][0]
    assert task["object_query"]["object_id"] == "safe_can_01"
    assert task["object_query"]["category"] == "can"
    assert task["reference_query"]["object_id"] == "plate_01"
    assert task["reference_query"]["category"] == "plate"
    parsed = UserIntent.model_validate(data)
    assert parsed.tasks[0].object_query.object_id == "safe_can_01"
    assert parsed.tasks[0].object_query.category == "can"
    assert parsed.tasks[0].reference_query.object_id == "plate_01"
    assert parsed.tasks[0].reference_query.category == "plate"


def test_conveyor_bin_aliases_fill_position_hint():
    raw = json.dumps({
        "intent": "task",
        "tasks": [{
            "action": "place_in",
            "object_query": {"category": "padlock"},
            "target_query": {},
            "all_matching": True,
            "standing": True,
        }],
    })
    data = json.loads(normalize_intent_json(
        raw, "把流水线上的挂锁都挑到废料盒里"))
    assert data["tasks"][0]["target_query"]["position_hint"] == "left"
    data2 = json.loads(normalize_intent_json(
        raw, "把挂锁都放到左边的物料盒"))
    assert data2["tasks"][0]["target_query"]["position_hint"] == "left"


def test_place_in_with_plate_reference_becomes_place_on():
    """「把它放到盘子里面去」LLM 标 place_in + reference=plate → 勿问哪个盒子。"""
    raw = json.dumps({
        "intent": "task",
        "tasks": [{
            "action": "place_in",
            "object_query": {
                "shape": "can", "category": "can", "object_id": "safe_can_01",
            },
            "reference_query": {
                "shape": "plate", "category": "plate", "object_id": "plate_01",
            },
        }],
    })
    data = json.loads(normalize_intent_json(raw, "把它放到盘子里面去"))
    task = data["tasks"][0]
    assert task["action"] == "place_on"
    assert task["reference_query"]["category"] == "plate"
    assert task["reference_query"]["object_id"] == "plate_01"
    assert "target_query" not in task
    parsed = UserIntent.model_validate(data)
    assert parsed.tasks[0].action == ActionType.PLACE_ON
    assert parsed.tasks[0].reference_query.category == "plate"
