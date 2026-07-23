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
