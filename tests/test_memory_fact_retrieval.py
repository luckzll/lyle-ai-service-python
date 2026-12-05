from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.agents import memory_agent
from app.core.config import settings
from app.memory import fact_store, store


@pytest.fixture
def user(monkeypatch):
    for field in ("postgres_enabled", "redis_enabled", "qdrant_enabled", "milvus_enabled"):
        monkeypatch.setattr(settings, field, False)
    for field in ("memory_schema_enabled", "memory_facts_enabled", "memory_fact_retrieval_enabled"):
        monkeypatch.setattr(settings, field, True)
    return f"fact-search-{uuid4()}"


def test_routes_with_recent_turns_even_without_matching_trigger_words(user, monkeypatch):
    store.upsert_structured_memory(user, "projects.decisions", "蓝桉部署清单", confidence=.95)
    store.add_turn(user, "one", "user", "我们在讨论蓝桉")
    store.add_turn(user, "other", "user", "其他会话的内容")
    calls = []

    class Model:
        def bind(self, **kwargs):
            return self

        def invoke(self, messages):
            calls.append(messages[-1].content)
            return SimpleNamespace(content='{"route":"search","query":"蓝桉部署清单"}')

    monkeypatch.setattr(memory_agent, "is_task_model_configured", lambda task: True)
    monkeypatch.setattr(memory_agent, "build_chat_model_for_task", lambda task: Model())

    result = memory_agent.run_memory_agent(user, "one", "那该怎么办？")

    assert "蓝桉部署清单" in result["memory_context"]
    assert "我们在讨论蓝桉" in calls[0]
    assert "其他会话的内容" not in calls[0]
    assert result["decision"]["route"] == "search"


def test_local_follow_up_and_empty_probe_keep_conversation_context(user, monkeypatch):
    store.upsert_structured_memory(user, "projects.decisions", "蓝桉部署清单", confidence=.95)
    store.add_turn(user, "one", "assistant", "第二个选项是简短回答")
    monkeypatch.setattr(memory_agent, "is_task_model_configured", lambda task: False)

    local = memory_agent.run_memory_agent(user, "one", "展开刚才我的计划里的第二个选项")
    assert local["decision"]["depth"] == "light"
    assert local["memory"].get("fact_retrieval") is None
    assert "第二个选项是简短回答" in local["memory_context"]

    probe = memory_agent.run_memory_agent(user, "one", "收到啦")
    assert probe["decision"]["depth"] == "light"
    assert probe["memory"]["fact_retrieval"]["mode"] == "probe_no_match"
    assert "蓝桉部署清单" not in probe["memory_context"]


def test_exact_fact_match_does_not_inject_sibling_and_revocation_is_immediate(user):
    store.upsert_structured_memory(user, "projects.decisions", "蓝桉使用 PostgreSQL、白榆使用 Oracle", confidence=.95)
    memory = store.recall_memory(user, "one", "PostgreSQL", fact_search=True, probe=True)
    assert "蓝桉使用 PostgreSQL" in memory["compiled_context"]
    assert "白榆使用 Oracle" not in memory["compiled_context"]
    selected_id, = memory["fact_retrieval"]["selectedFactIds"]

    fact_store.revise_fact(user, selected_id, expected_revision=1, status="disabled")
    result = store.recall_memory(user, "one", "PostgreSQL", fact_search=True, probe=True)
    assert "蓝桉" not in result["compiled_context"]
    assert result["recall_policy"]["depth"] == "light"


def test_new_slots_flow_from_candidate_to_confirmed_constraint(user):
    cases = [
        ("我平时不吃香菜", "preferences.food.restrictions"),
        ("我的常用时区是 Asia/Shanghai", "schedule.timezone"),
        ("我通常周三下午有空", "schedule.availability"),
        ("我的免打扰时段是22:00到08:00", "schedule.quiet_hours"),
        ("我的学习水平是日语初级", "learning.level"),
        ("我的学习目标是能用日语自我介绍", "learning.goals"),
        ("我的练习偏好是用做题复习", "learning.practice_style"),
        ("我喜欢羽毛球", "preferences.sport.likes"),
        ("我讨厌跑步", "preferences.sport.dislikes"),
    ]
    for text, path in cases:
        items = store.extract_structured_memory(user, "one", text, extraction_mode="rule")
        matches = [item for item in items if item["schemaPath"] == path]
        assert matches, (path, [item["schemaPath"] for item in items])
        item = matches[0]
        assert item["status"] == "pending"
        store.upsert_structured_memory(user, path, item["value"], confidence=.95)

    meal = memory_agent.run_memory_agent(user, "one", "今晚帮我点个外卖")
    assert "香菜" in meal["memory_context"]
    assert "免打扰时段" not in meal["memory_context"]
    meeting = memory_agent.run_memory_agent(user, "one", "帮我安排明天下午的会议")
    assert "Asia/Shanghai" in meeting["memory_context"]
    assert "22:00到08:00" in meeting["memory_context"]
