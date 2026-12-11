"""Read-only operational views and bounded, content-free recall history."""

import logging
from datetime import UTC, datetime

import httpx
from psycopg.types.json import Jsonb

from app.core.config import settings
from app.core.database import postgres_connection
from app.memory import fact_store
from app.memory.fact_index import fact_index_payloads, indexable
from app.memory.profile_schema import PROFILE_SCHEMA

logger = logging.getLogger(__name__)
PAGE_SIZE = 25
_RECENT = "created_at >= now() - interval '30 days'"


def recall_event(memory: dict, *, included: bool) -> tuple[str, list, dict]:
    retrieval = memory.get("fact_retrieval") or {}
    context = (memory.get("profile_context") or {}).get("context")
    used = {}
    if included and context and str(memory.get("compiled_context") or "").startswith(context):
        for profile in memory.get("profiles") or []:
            used.update(profile.get("factRevisions") or {})
    mode = retrieval.get("mode") or (
        "slot" if (memory.get("recall_policy") or {}).get("depth") == "full" else "not_triggered"
    )
    return mode, memory.get("fact_retrieval_candidates") or [], used


def record_recall(request, event: tuple[str, list, dict]) -> None:
    if not (settings.postgres_enabled and fact_store.enabled() and request.turn_id):
        return
    mode, candidates, used = event
    try:
        fact_store._ensure()
        with postgres_connection() as conn:
            conn.execute("""
                INSERT INTO memory_fact_recall_event
                (user_id, conversation_id, turn_id, message_id, mode, candidates, used_ids)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_id, conversation_id, turn_id) DO UPDATE SET
                    message_id = EXCLUDED.message_id, mode = EXCLUDED.mode,
                    candidates = EXCLUDED.candidates, used_ids = EXCLUDED.used_ids, created_at = now()
            """, (request.user_id, request.conversation_id or "", request.turn_id, request.source_message_id,
                  mode, Jsonb(candidates), Jsonb(used)))
    except Exception as error:
        logger.warning("Memory recall history unavailable (%s)", type(error).__name__)


def expire_history() -> None:
    fact_store._ensure()
    with postgres_connection() as conn:
        conn.execute("DELETE FROM memory_fact_recall_event WHERE created_at < now() - interval '30 days'")
        conn.execute("DELETE FROM memory_fact_write_event WHERE created_at < now() - interval '30 days'")


def facts(conn, user_id: str | None, page: int, keyword: str, path: str, status: str) -> dict:
    where, params = [], []
    if user_id is not None:
        where.append("f.user_id = %s")
        params.append(user_id)
    if path:
        where.append("f.schema_path = %s")
        params.append(path)
    if keyword:
        visible = [item.path for item in PROFILE_SCHEMA.values() if not (item.sensitive or item.control)]
        where.append("""f.schema_path = ANY(%s) AND f.data->>'status' <> 'forgotten'
            AND strpos(lower(f.data->>'value'), lower(%s)) > 0""")
        params.extend((visible, keyword))
    if status:
        where.append("""(CASE WHEN f.data->>'status' = 'active'
            AND (f.data->>'expiresAt')::double precision <= extract(epoch FROM now())
            THEN 'expired' ELSE f.data->>'status' END) = %s""")
        params.append(status)
    else:
        where.append("f.data->>'status' <> 'superseded'")
    condition = " AND ".join(where)
    total = conn.execute(f"SELECT count(*) FROM memory_fact f WHERE {condition}", params).fetchone()[0]
    rows = conn.execute(f"""
        SELECT f.user_id, f.data, j.attempts, j.last_error
        FROM memory_fact f
        LEFT JOIN memory_fact_index_job j ON f.fact_id = j.fact_id AND f.user_id = j.user_id
        WHERE {condition}
        ORDER BY (f.data->>'updatedAt')::double precision DESC, f.fact_id
        LIMIT %s OFFSET %s
    """, [*params, PAGE_SIZE, (page - 1) * PAGE_SIZE]).fetchall()
    ids = [fact["factId"] for _, fact, *_ in rows]
    owners = list({owner for owner, *_ in rows})
    last_used = {(owner, key): at for owner, key, at in conn.execute(f"""
        SELECT user_id, key, max(created_at)
        FROM memory_fact_recall_event CROSS JOIN LATERAL jsonb_object_keys(used_ids) AS keys(key)
        WHERE user_id = ANY(%s) AND {_RECENT} AND key = ANY(%s) GROUP BY user_id, key
    """, (owners, ids)).fetchall()} if ids else {}
    return {"total": total, "rows": rows, "last_used": last_used,
            "slots": [{"path": item.path, "label": item.label} for item in PROFILE_SCHEMA.values()]}


def add_index_status(user_id: str | None, result: dict) -> dict:
    rows = result["rows"]
    indexed = {}
    available = settings.qdrant_enabled
    if available:
        try:
            indexed = fact_index_payloads(user_id, [fact["factId"] for _, fact, *_ in rows])
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            available = False
    items = []
    for owner, fact, attempts, error in rows:
        path = fact["schemaPath"]
        slot = PROFILE_SCHEMA.get(path)
        fact_id = fact["factId"]
        point = indexed.get(fact_id)
        valid_owner = not point or point.get("user_id") == owner
        revision = point.get("revision") if point and valid_owner else None
        if not available:
            index_status = "unavailable"
        elif error:
            index_status = "retrying"
        elif attempts is not None:
            index_status = "pending"
        elif not valid_owner:
            index_status = "stale"
        elif not indexable(fact):
            index_status = "stale" if point else "not_required"
        elif not point:
            index_status = "missing"
        elif revision != fact["revision"] or point.get("schema_path") != path:
            index_status = "stale"
        else:
            index_status = "synced"
        status = fact["status"]
        if status == "active" and fact.get("expiresAt") is not None and fact["expiresAt"] <= datetime.now(UTC).timestamp():
            status = "expired"
        hidden = not slot or slot.sensitive or slot.control or status == "forgotten"
        items.append({
            "userId": owner, "factId": fact_id, "schemaPath": path, "label": slot.label if slot else path,
            "value": None if hidden else str(fact["value"])[:240], "status": status,
            "revision": fact["revision"], "source": fact["source"], "updatedAt": fact["updatedAt"],
            "lastUsedAt": result["last_used"].get((owner, fact_id)), "indexStatus": index_status,
            "indexRevision": revision, "indexAttempts": attempts, "indexError": error,
        })
    return {"records": items, "total": result["total"], "size": PAGE_SIZE,
            "slots": result["slots"], "indexAvailable": available}


def activity(conn, user_id: str | None, section: str, page: int, keyword: str, fact_id: str) -> dict:
    recall = section == "recalls"
    table = "memory_fact_recall_event" if recall else "memory_fact_write_event"
    conditions, params = [_RECENT], []
    if user_id is not None:
        conditions.append("user_id = %s")
        params.append(user_id)
    if fact_id:
        conditions.append("jsonb_exists(used_ids, %s)" if recall else "fact_id = %s")
        params.append(fact_id)
    if recall and keyword:
        conditions.append("(conversation_id = %s OR turn_id = %s OR message_id = %s)")
        params.extend([keyword] * 3)
    where = " AND ".join(conditions)
    total = conn.execute(f"SELECT count(*) FROM {table} WHERE {where}", params).fetchone()[0]
    columns = (
        "user_id, conversation_id, turn_id, message_id, mode, candidates, used_ids, created_at" if recall else
        "user_id, id, fact_id, schema_path, action, revision, source, created_at"
    )
    order = "created_at DESC, user_id, conversation_id, turn_id" if recall else "id DESC"
    rows = conn.execute(f"SELECT {columns} FROM {table} WHERE {where} ORDER BY {order} LIMIT %s OFFSET %s",
                        [*params, PAGE_SIZE, (page - 1) * PAGE_SIZE]).fetchall()
    if not recall:
        records = [
            {"userId": owner, "id": str(event), "factId": fact, "schemaPath": path, "action": action,
             "revision": rev, "source": source, "createdAt": at}
            for owner, event, fact, path, action, rev, source, at in rows
        ]
        return {"records": records, "total": total, "size": PAGE_SIZE}
    ids = list({item["factId"] for row in rows for item in row[5]} | {key for row in rows for key in row[6]})
    owners = list({row[0] for row in rows})
    current = {(owner, key): fact for owner, key, fact in conn.execute("""
        SELECT user_id, fact_id, data FROM memory_fact WHERE user_id = ANY(%s) AND fact_id = ANY(%s)
    """, (owners, ids)).fetchall()} if ids else {}

    def describe(owner, key, revision):
        fact = current.get((owner, key))
        slot = PROFILE_SCHEMA.get(fact["schemaPath"]) if fact else None
        label = slot.label if slot else "记忆事实"
        updated_at = None
        if fact and slot and not (slot.sensitive or slot.control) and fact["status"] != "forgotten":
            if fact["revision"] == revision:
                label = str(fact["value"])[:240]
                updated_at = fact.get("updatedAt")
            else:
                label += "（版本已更新）"
        return {"factId": key, "revision": revision, "label": label, "factUpdatedAt": updated_at}

    records = [
        {"userId": owner, "conversationId": conversation, "turnId": turn, "messageId": message, "mode": mode,
         "candidates": [{**item, **describe(owner, item["factId"], item["revision"])} for item in candidates],
         "used": [describe(owner, key, revision) for key, revision in used.items()], "createdAt": at}
        for owner, conversation, turn, message, mode, candidates, used, at in rows
    ]
    return {"records": records, "total": total, "size": PAGE_SIZE}
