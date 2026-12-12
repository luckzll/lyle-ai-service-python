"""Qdrant index of confirmed facts. PostgreSQL owns the text and revision."""
from time import time

import httpx

from app.core.config import settings
from app.core.database import postgres_connection
from app.core.qdrant import qdrant_headers
from app.embedding.client import embed_query, embed_text
from app.memory.profile_schema import PROFILE_SCHEMA, ProfileSchemaItem


def indexable(fact: dict, slot: ProfileSchemaItem | None = None) -> bool:
    slot = slot or PROFILE_SCHEMA.get(fact["schemaPath"])
    expires_at = fact.get("expiresAt")
    return bool(
        slot and not slot.sensitive and not slot.control
        and fact["status"] == "active" and float(fact["confidence"]) >= 0.75
        and (expires_at is None or expires_at > time())
    )


def _collection() -> str:
    return f"{settings.qdrant_endpoint.rstrip('/')}/collections/{settings.qdrant_memory_fact_collection}"


def _client() -> httpx.Client:
    return httpx.Client(timeout=settings.vector_backend_timeout_seconds, headers=qdrant_headers())


def _ensure_collection(client: httpx.Client) -> None:
    url = _collection()
    response = client.get(url)
    if response.status_code == 404:
        created = client.put(url, json={"vectors": {
            "size": settings.embedding_dimension, "distance": "Cosine",
        }})
        if created.status_code != 409:
            created.raise_for_status()
        response = client.get(url)
    response.raise_for_status()
    vectors = response.json()["result"]["config"]["params"]["vectors"]
    if vectors.get("size") != settings.embedding_dimension or vectors.get("distance") != "Cosine":
        raise ValueError("Memory fact index requires an unnamed cosine vector with the configured dimension")


def search_fact_index(user_id: str, query: str, limit: int, paths: list[str] | None) -> list[dict] | None:
    if not settings.qdrant_enabled or paths == []:
        return []
    vector = embed_query(query)
    filters = [{"key": "user_id", "match": {"value": user_id}}]
    if paths is not None:
        filters.append({"key": "schema_path", "match": {"any": paths}})
    with _client() as client:
        response = client.post(f"{_collection()}/points/search", json={
            "vector": vector, "limit": limit, "with_payload": True,
            "score_threshold": settings.memory_fact_vector_min_score,
            "filter": {"must": filters},
        })
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()["result"]


def fact_index_payloads(user_id: str | None, ids: list[str]) -> dict[str, dict]:
    if not ids:
        return {}
    filters = [{"has_id": ids}]
    if user_id is not None:
        filters.insert(0, {"key": "user_id", "match": {"value": user_id}})
    with _client() as client:
        response = client.post(f"{_collection()}/points/scroll", json={
            "filter": {"must": filters},
            "limit": len(ids),
            "with_payload": ["user_id", "schema_path", "revision"],
            "with_vector": False,
        })
        if response.status_code == 404:
            return {}
        response.raise_for_status()
    return {
        str(point["id"]): point["payload"] for point in response.json()["result"]["points"]
        if point.get("payload") and (user_id is None or point["payload"].get("user_id") == user_id)
    }


def _delete_points(client: httpx.Client, user_id: str, ids: list[str]) -> None:
    response = client.post(f"{_collection()}/points/delete", params={"wait": "true"}, json={
        "filter": {"must": [{"key": "user_id", "match": {"value": user_id}}, {"has_id": ids}]},
    })
    if response.status_code != 404:
        response.raise_for_status()


def purge_fact_points(user_id: str, ids: list[str]) -> None:
    if settings.qdrant_enabled and ids:
        with _client() as client:
            for start in range(0, len(ids), 100):
                _delete_points(client, user_id, ids[start:start + 100])


def _claim_jobs(limit: int) -> list[tuple]:
    with postgres_connection() as conn:
        return conn.execute("""
            WITH due AS (
                SELECT fact_id FROM memory_fact_index_job WHERE available_at <= now()
                ORDER BY available_at, fact_id LIMIT %s FOR UPDATE SKIP LOCKED
            )
            UPDATE memory_fact_index_job AS j
            SET attempts = attempts + 1, available_at = now() + interval '10 minutes'
            FROM due WHERE j.fact_id = due.fact_id
            RETURNING j.fact_id, j.user_id, j.token, j.attempts
        """, (limit,)).fetchall()


def sync_fact_index(limit: int = 8) -> None:
    if not (settings.qdrant_enabled and settings.postgres_enabled):
        return
    from app.memory.fact_store import _ensure

    _ensure()
    failures = []
    with _client() as client:
        for fact_id, user_id, token, attempts in _claim_jobs(limit):
            try:
                _sync_job(client, fact_id, user_id, token)
            except Exception as error:
                with postgres_connection() as conn:
                    conn.execute("""
                        UPDATE memory_fact_index_job
                        SET available_at = now() + (%s * interval '1 second'), last_error = %s
                        WHERE fact_id = %s AND token = %s
                    """, (min(300, 2 ** min(attempts, 9)), type(error).__name__, fact_id, token))
                failures.append(error)
    if failures:
        raise RuntimeError(f"{len(failures)} fact index update(s) will be retried") from failures[0]


def _sync_job(client: httpx.Client, fact_id: str, user_id: str, token) -> None:
    with postgres_connection() as conn:
        row = conn.execute("SELECT data FROM memory_fact WHERE fact_id = %s AND user_id = %s",
                           (fact_id, user_id)).fetchone()
    fact = row[0] if row else None
    vector = None
    slot = PROFILE_SCHEMA.get(fact["schemaPath"]) if fact else None
    if slot and indexable(fact, slot):
        vector = embed_text(f"{slot.index_label or slot.label}：{fact['value']}")

    # Embedding runs before the lock. Only a still-current job may touch Qdrant.
    # Holding the job lock during the bounded Qdrant write serializes it with revocation.
    with postgres_connection() as conn:
        current = conn.execute("""
            SELECT 1 FROM memory_fact_index_job WHERE fact_id = %s AND token = %s FOR UPDATE
        """, (fact_id, token)).fetchone()
        if not current:
            return
        if vector is None or not indexable(fact, slot):
            _delete_points(client, user_id, [fact_id])
        else:
            _ensure_collection(client)
            client.put(f"{_collection()}/points", params={"wait": "true"}, json={"points": [{
                "id": fact_id,
                "vector": vector,
                "payload": {
                    "user_id": user_id, "schema_path": fact["schemaPath"], "revision": fact["revision"],
                },
            }]}).raise_for_status()
        conn.execute("DELETE FROM memory_fact_index_job WHERE fact_id = %s AND token = %s", (fact_id, token))
