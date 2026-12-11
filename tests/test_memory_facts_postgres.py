"""Opt-in contract against a disposable, migrated PostgreSQL database only."""
import os
from uuid import uuid4
import pytest

from app.core.config import settings
from app.core.database import close_postgres_pool, postgres_connection

pytestmark = pytest.mark.skipif(not os.getenv('MEMORY_FACTS_TEST_POSTGRES_DSN'),
    reason='Requires MEMORY_FACTS_TEST_POSTGRES_DSN pointing to a disposable PostgreSQL database')


def test_postgres_fact_write_and_queue_marker_are_atomic(monkeypatch):
    from app.memory import fact_store, schema_store, profile_store
    from app.memory.store import upsert_structured_memory
    user = 'fact-pg-contract-' + uuid4().hex
    close_postgres_pool()
    monkeypatch.setattr(settings, 'postgres_dsn', os.environ['MEMORY_FACTS_TEST_POSTGRES_DSN'])
    monkeypatch.setattr(settings, 'postgres_enabled', True)
    monkeypatch.setattr(settings, 'memory_schema_enabled', True)
    monkeypatch.setattr(settings, 'memory_facts_enabled', True)
    monkeypatch.setattr(fact_store, '_ready', False)
    monkeypatch.setattr(schema_store, '_ready', False)
    monkeypatch.setattr(profile_store, '_postgres_ready', False)
    try:
        upsert_structured_memory(user, 'career', '工程师', confidence=.95)
        with postgres_connection() as conn:
            assert conn.execute('SELECT count(*) FROM memory_fact WHERE user_id=%s', (user,)).fetchone()[0] == 1
            assert conn.execute('SELECT value FROM user_profile WHERE user_id=%s', (user,)).fetchone()[0] == ''
            assert conn.execute("SELECT state_json->>'status' FROM memory_schema_state WHERE user_id=%s", (user,)).fetchone()[0] == 'pending'
        before = fact_store.list_facts(user)
        with pytest.raises(RuntimeError):
            with fact_store._edit(user) as state:
                state['facts'].clear()
                raise RuntimeError('rollback')
        assert fact_store.list_facts(user) == before
    finally:
        # Explicit test-user scope only; no schema/database drops.
        with postgres_connection() as conn:
            for table in ('profile_evidence', 'memory_fragment', 'memory_fact_write_event', 'memory_fact_index_job', 'memory_fact', 'memory_fact_owner',
                          'memory_schema_state', 'structured_memory_history', 'structured_memory', 'user_profile'):
                conn.execute(f'DELETE FROM {table} WHERE user_id=%s', (user,))
            conn.commit()
        close_postgres_pool()


def test_index_queue_and_hybrid_search_with_live_postgres(monkeypatch):
    import json
    from types import SimpleNamespace
    import httpx

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.api.memory import router
    from app.memory.admin_memory import recall_event, record_recall
    from app.memory import fact_index, fact_store, profile_store, schema_store, store

    user = f"index-contract-{uuid4()}"
    other = f"index-contract-{uuid4()}"
    close_postgres_pool()
    monkeypatch.setattr(settings, "postgres_dsn", os.environ["MEMORY_FACTS_TEST_POSTGRES_DSN"])
    for field in ("postgres_enabled", "memory_schema_enabled", "memory_facts_enabled",
                  "memory_fact_retrieval_enabled", "qdrant_enabled"):
        monkeypatch.setattr(settings, field, True)
    monkeypatch.setattr(settings, "redis_enabled", False)
    monkeypatch.setattr(settings, "qdrant_endpoint", "http://127.0.0.1:56337")
    monkeypatch.setattr(settings, "embedding_dimension", 2)
    monkeypatch.setattr(fact_store, "_ready", False)
    monkeypatch.setattr(schema_store, "_ready", False)
    monkeypatch.setattr(profile_store, "_postgres_ready", False)
    monkeypatch.setattr(fact_index, "embed_text", lambda text: [1.0, 0.0])
    monkeypatch.setattr(fact_index, "embed_query", lambda text: [1.0, 0.0])

    collection_exists = False
    points = {}
    removed = []
    app = FastAPI()
    app.include_router(router)
    def transport(request):
        nonlocal collection_exists
        body = json.loads(request.content) if request.content else {}
        path = request.url.path
        if path.endswith("/points/search"):
            assert body["filter"]["must"][0] == {"key": "user_id", "match": {"value": user}}
            # Deliberately return another user's point to test the authoritative recheck.
            return httpx.Response(200, json={"result": [
                {**point, "score": .95} for point in points.values()
                if point["id"] != keyword_only
            ]})
        if path.endswith("/points/delete"):
            for fact_id in body["filter"]["must"][1]["has_id"]:
                points.pop(fact_id, None)
                removed.append(fact_id)
            return httpx.Response(200, json={"result": {}})
        if path.endswith("/points/scroll"):
            filters = body["filter"]["must"]
            if len(filters) > 1:
                assert filters[0] == {"key": "user_id", "match": {"value": user}}
            assert body["with_vector"] is False
            return httpx.Response(200, json={"result": {"points": [
                point for fact_id, point in points.items() if fact_id in filters[-1]["has_id"]
            ]}})
        if path.endswith("/points"):
            for point in body["points"]:
                assert set(point["payload"]) == {"user_id", "schema_path", "revision"}
                points[point["id"]] = point
            return httpx.Response(200, json={"result": {}})
        if request.method == "PUT":
            collection_exists = True
        if collection_exists:
            return httpx.Response(200, json={"result": {"config": {"params": {"vectors": {
                "size": 2, "distance": "Cosine",
            }}}}})
        return httpx.Response(404)

    monkeypatch.setattr(fact_index, "_client", lambda: httpx.Client(transport=httpx.MockTransport(transport)))
    try:
        store.upsert_structured_memory(user, "projects.decisions", "发布前执行全量集成用例", confidence=.95)
        store.upsert_structured_memory(user, "work.background", "PostgreSQL", confidence=.95)
        store.upsert_structured_memory(other, "projects.decisions", "其他用户的项目决策", confidence=.95)
        store.extract_structured_memory(user, "one", "我喜欢榴莲", extraction_mode="rule")
        ids = {fact["value"]: fact["factId"] for fact in fact_store.list_facts(user)}
        semantic_only = ids["发布前执行全量集成用例"]
        keyword_only = ids["PostgreSQL"]
        fact_index.sync_fact_index()
        assert len(points) == 3

        memory = store.recall_memory(user, "one", "PostgreSQL 上线前如何验收？", fact_search=True, probe=True)
        assert set(memory["fact_retrieval"]["selectedFactIds"]) == {semantic_only, keyword_only}
        assert "榴莲" not in memory["compiled_context"]
        assert "其他用户" not in memory["compiled_context"]
        turn = SimpleNamespace(user_id=user, conversation_id="one", turn_id="t1", source_message_id="m1")
        event = recall_event(memory, included=True)
        assert recall_event(memory, included=False)[2] == {}
        record_recall(turn, event)
        record_recall(turn, event)

        def dashboard(owner, section, *, query="", fact_id=""):
            url = f"/memory/{owner}/admin/{section}" if owner else f"/admin/memory/{section}"
            response = TestClient(app).get(url, params={"q": query, "factId": fact_id})
            assert response.status_code == 200, response.text
            return response.json()

        facts = dashboard(user, "facts")["records"]
        assert {item["factId"] for item in facts} == {semantic_only, keyword_only}
        assert all(item["indexStatus"] == "synced" and item["lastUsedAt"] for item in facts)
        assert dashboard(user, "facts", query="PostgreSQL")["total"] == 1
        assert dashboard(user, "writes")["total"] == 2
        records = dashboard(user, "recalls", query="m1", fact_id=semantic_only)["records"]
        assert len(records) == 1 and {item["factId"] for item in records[0]["used"]} == {semantic_only, keyword_only}
        assert any(item["vector"] and item["factId"] == semantic_only for item in records[0]["candidates"])
        fact_dates = {item["factId"]: item["updatedAt"] for item in facts}
        assert all(item["factUpdatedAt"] == fact_dates[item["factId"]] for item in records[0]["used"])
        assert dashboard(other, "recalls", query="m1")["total"] == 0
        assert dashboard(other, "writes", fact_id=semantic_only)["total"] == 0
        assert {item["userId"] for item in dashboard(None, "facts")["records"]} == {user, other}
        assert {item["userId"] for item in dashboard(None, "writes")["records"]} == {user, other}
        # Global recall resolves fact labels only for the owner of the event.
        record_recall(SimpleNamespace(user_id=other, conversation_id="one", turn_id="t1",
                                     source_message_id="m2"), event)
        global_recalls = {item["userId"]: item for item in dashboard(None, "recalls")["records"]}
        assert set(global_recalls) == {user, other}
        assert {item["label"] for item in global_recalls[other]["used"]} == {"记忆事实"}
        assert all(item["factUpdatedAt"] is None for item in global_recalls[other]["used"])

        with pytest.raises(RuntimeError):
            with fact_store._edit(user) as state:
                state["facts"].clear()
                raise RuntimeError("rollback")
        with postgres_connection() as conn:
            assert conn.execute("SELECT count(*) FROM memory_fact_index_job WHERE user_id=%s",
                                (user,)).fetchone()[0] == 0

        fact_store.revise_fact(user, semantic_only, expected_revision=1, value="由人工复审")
        assert dashboard(user, "facts", query="由人工复审")["records"][0]["indexStatus"] == "pending"
        remaining = dashboard(user, "recalls", fact_id=semantic_only)["records"][0]
        assert "由人工复审" not in str(remaining["used"])
        assert next(item for item in remaining["used"] if item["factId"] == semantic_only)["factUpdatedAt"] is None
        stale = store.recall_memory(user, "one", "上线之前要干什么？", fact_search=True, probe=True)
        assert stale["fact_retrieval"]["mode"] == "probe_no_match"
        assert "全量集成用例" not in stale["compiled_context"]
        fact_index.sync_fact_index()
        assert points[semantic_only]["payload"]["revision"] == 2

        fact_store.revise_fact(user, semantic_only, expected_revision=2, status="disabled")
        fact_index.sync_fact_index()
        assert semantic_only in removed and semantic_only not in points
    finally:
        with postgres_connection() as conn:
            for table in ("profile_evidence", "memory_fragment", "memory_fact_recall_event",
                          "memory_fact_write_event", "memory_fact_index_job", "memory_fact",
                          "memory_fact_owner", "memory_schema_state", "structured_memory_history",
                          "structured_memory", "user_profile"):
                conn.execute(f"DELETE FROM {table} WHERE user_id = ANY(%s)", ([user, other],))
        close_postgres_pool()
