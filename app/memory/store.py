from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import inf, nextafter
from hashlib import sha256
from threading import Lock
from time import time
from uuid import NAMESPACE_URL, uuid5

import httpx
import redis

from app.core.config import settings
from app.core.runtime_config import current_rag_config
from app.core.database import postgres_connection
from app.core.qdrant import qdrant_headers
from app.embedding.client import EMBEDDING_DIMENSION, embed_text
from app.chains.structured_memory_chain import invoke_structured_memory_chain
from app.llm.client import summarize_memory
from app.memory.context_builder import build_profile_memory_context
from app.memory.evidence_store import evidence_count_by_profile
from app.memory.fragments import list_memory_fragments, set_memory_fragment_status
from app.memory.profile_builder import build_profile_from_structured_memory
from app.memory.profile_schema import PROFILE_SCHEMA, profile_schema_overview, schema_path_for_memory
from app.memory.profile_store import get_user_profile, list_user_profiles, set_user_profile_status
from app.memory.recall_planner import plan_recall
from app.memory.recall_policy import constrain_plan, recall_policy
from app.rag.reranker import rerank_items
import logging


@dataclass
class MemoryTurn:
    role: str
    content: str
    created_at: float


@dataclass
class StructuredMemory:
    key: str
    value: str
    source: str
    updated_at: float
    status: str = "active"
    confidence: float = 1.0
    expires_at: float | None = None


_lock = Lock()
_short_term: dict[str, list[MemoryTurn]] = defaultdict(list)
_summaries: dict[str, str] = {}
_structured: dict[str, dict[str, StructuredMemory]] = defaultdict(dict)
_postgres_ready = False
_qdrant_memory_ready = False
_milvus_ready = False
_milvus_init_lock = Lock()
_vector_backend_disabled_until: dict[str, float] = {}
logger = logging.getLogger(__name__)
_QUESTION_LIKE_PATTERN = re.compile(r"(是什么|是谁|什么|哪里|哪个|多少|怎么|为什么|为何|吗|呢|啥|？|\?)")
_INVALID_STRUCTURED_VALUES = {"什么", "啥", "谁", "哪里", "哪个", "多少"}
_FOOD_PREFERENCE_TERMS = {
    "西瓜", "香蕉", "苹果", "橘子", "橙子", "葡萄", "草莓", "芒果", "榴莲", "梨", "桃子",
    "火锅", "烧烤", "咖啡", "奶茶", "甜品", "米饭", "面条", "饺子", "汉堡", "披萨",
}
_PET_PREFERENCE_TERMS = {
    "狗", "小狗", "小狗狗", "犬", "猫", "小猫", "猫咪", "宠物", "金毛", "柯基", "柴犬", "布偶猫",
}
_SPORT_PREFERENCE_TERMS = {
    "足球", "篮球", "网球", "羽毛球", "乒乓球", "世界杯", "英超", "西甲", "NBA",
    "跑步", "骑行", "游泳", "健身", "瑜伽", "攀岩", "徒步", "滑雪", "排球", "力量训练",
}
_ENTERTAINMENT_PREFERENCE_TERMS = {
    "唱歌", "音乐", "电影", "游戏", "动漫", "二次元", "恋与深空", "阅读", "摄影",
}
_DATA_IMAGE_PATTERN = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\r\n\s]+")


def add_turn(user_id: str, conversation_id: str | None, role: str, content: str) -> None:
    key = _conversation_key(user_id, conversation_id)
    turn = MemoryTurn(role=role, content=_sanitize_memory_content(content), created_at=time())
    if settings.redis_enabled:
        try:
            client = _redis_client()
            client.rpush(_short_term_key(key), json.dumps(asdict(turn), ensure_ascii=False))
            client.ltrim(_short_term_key(key), -_short_term_buffer_limit(), -1)
            return
        except redis.RedisError as exception:
            _log_redis_fallback("append", exception)

    with _lock:
        _short_term[key].append(turn)


def recall_memory(
    user_id: str,
    conversation_id: str | None,
    question: str,
    include_vector: bool = True,
    *,
    depth: str = "full",
    schema_mode: str = "auto",
    allowed_paths: list[str] | None = None,
    fact_search: bool = False,
    probe: bool = False,
    search_query: str | None = None,
) -> dict[str, object]:
    policy = recall_policy(depth, include_vector=include_vector)
    governance = _memory_governance_snapshot(user_id)
    def is_blocked(text: str) -> bool:
        return _is_governed_memory_text(text, governance)

    from app.memory.fact_store import enabled as facts_enabled
    layered = facts_enabled()
    hybrid = fact_search and settings.memory_fact_retrieval_enabled and layered and policy.include_vector
    schema_meta = None
    candidates = None
    fact_recall = None
    if hybrid:
        from app.memory.fact_retrieval import action_paths, select_fact_profiles
        from app.memory.layered_context import CORE_PATHS

        rule_plan = plan_recall(question, allow_model=False)
        recall_plan = constrain_plan(rule_plan, policy)
        if rule_plan.get("intent") != "overview":
            fixed_paths = list(dict.fromkeys([*recall_plan["constraintPaths"], *action_paths(question)]))
            fact_recall = select_fact_profiles(
                user_id, question[:1000], search_query=(search_query or question)[:1000], paths=allowed_paths,
                hints=[path for path in recall_plan["schemaPaths"] if path not in fixed_paths],
                fixed_paths=fixed_paths, is_blocked=is_blocked, probe=probe,
            )
            if probe and not any(item["schemaPath"] not in fixed_paths and item["schemaPath"] not in CORE_PATHS
                                 for item in fact_recall.profiles):
                depth = "light"
                policy = recall_policy(depth, include_vector=include_vector)
                recall_plan = constrain_plan(rule_plan, policy)
            else:
                candidates = fact_recall.profiles
                recall_plan.update(
                    schemaPaths=[item["schemaPath"] for item in candidates],
                    constraintPaths=fact_recall.constraints,
                    planner="hybrid_fact_search",
                )
    else:
        recall_plan = constrain_plan(plan_recall(question, allow_model=depth == "full" and (layered or not settings.memory_schema_enabled)), policy)
    if settings.memory_schema_enabled and candidates is None:
        from app.memory.schema_recall import recall_schema
        candidates, recall_plan, schema_meta = recall_schema(
            user_id, question, recall_plan, depth=depth, mode=schema_mode, allowed_paths=allowed_paths,
        )

    short = _load_short_term(user_id, conversation_id)[-settings.memory_recall_limit:]
    if fact_search and layered:
        short = [turn for turn in short if not is_blocked(turn.content)]
    summary_result = _load_summary_with_meta(user_id, conversation_id, allow_fallback=False) if policy.include_summary else {"summary": ""}
    summary = str(summary_result["summary"])
    if is_blocked(summary):
        summary = ""
    summary_meta = {key: value for key, value in summary_result.items() if key != "summary"}
    if layered:
        from app.memory.layered_context import core_profiles
        core = core_profiles(user_id, allowed_paths=allowed_paths)
        core_paths = [item['schemaPath'] for item in core]
        candidates = [*core, *[item for item in (candidates or []) if item['schemaPath'] not in core_paths]]
        recall_plan = {**recall_plan, 'corePaths': core_paths,
                       'schemaPaths': list(dict.fromkeys([*core_paths, *recall_plan['schemaPaths']]))}
    profile_context = build_profile_memory_context(
        user_id, question, recall_plan, limit=500 if schema_meta and schema_meta["mode"] == "full_schema" else settings.memory_recall_limit,
        max_chars=policy.profile_chars, is_blocked=is_blocked, candidates=candidates,
    )
    if schema_meta and not profile_context["profiles"] and schema_meta["status"] in {"pending", "building", "failed"}:
        profile_context["context"] = (
            "长期记忆整理失败，本轮没有可用的已发布槽位。用户可在记忆页重试整理。"
            if schema_meta["status"] == "failed" else
            "长期记忆正在后台整理，本轮没有可用的已发布槽位；这不代表用户从未保存记忆。"
        )
    # Profiles are canonical. Legacy rows may only fill missing slots, never bypass
    # the status/decay of an existing profile or the relevance plan.
    structured = []
    if not settings.memory_schema_enabled:
        profile_paths = {str(item.get("schemaPath")) for item in list_user_profiles(user_id, limit=500)}
        structured = [item for item in _load_structured(user_id, "")
                      if schema_path_for_memory(item.key, item.value) in recall_plan["schemaPaths"]
                      and schema_path_for_memory(item.key, item.value) not in profile_paths
                      and item.confidence >= 0.75 and not is_blocked(item.value)]
    candidate_limit = _memory_candidate_limit()
    semantic: list[dict[str, object]] = []
    vector: list[dict[str, object]] = []
    if policy.include_vector and question.strip() and not settings.memory_schema_enabled:
        try:
            semantic = _search_qdrant_memory(user_id, question, candidate_limit)
        except Exception as exception:
            _mark_vector_backend_failure("qdrant_memory", exception)
            _log_vector_backend_failure("qdrant_memory", "recall", user_id, exception)
            semantic = []
        try:
            vector = _search_milvus_memory(user_id, question, candidate_limit)
        except Exception as exception:
            _mark_vector_backend_failure("milvus_memory", exception)
            _log_vector_backend_failure("milvus_memory", "recall", user_id, exception)
            vector = []
    semantic = [item for item in semantic if not is_blocked(str(item.get("text") or ""))]
    vector = [item for item in vector if not is_blocked(str(item.get("text") or ""))]
    retrieved = _merge_vector_memories(question, semantic, vector, settings.memory_recall_limit)

    memory = {
        "schema_recall": schema_meta,
        "summary": summary,
        "summary_meta": summary_meta,
        "recall_plan": recall_plan,
        "profile_context": profile_context,
        "profiles": profile_context.get("profiles") or [],
        "fragments": profile_context.get("fragments") or [],
        "used_memories": profile_context.get("usedMemories") or [],
        "memory_exclusions": profile_context.get("memoryExclusions") or {
            "conflicted": 0,
            "sensitive": 0,
            "governed": 0,
        },
        "governance": governance,
        "short_term": [asdict(item) for item in short],
        "structured": [asdict(item) for item in structured],
        "semantic": semantic,
        "vector": vector,
        "retrieved": retrieved,
    }
    _compile_recall_context(memory, policy.context_chars, policy.short_term_chars)
    if schema_meta is not None:
        schema_meta["injectedPaths"] = [item["schemaPath"] for item in profile_context["profiles"]]
    selected_keys = {item["key"] for item in memory["structured"]}
    memory["recalled_refs"] = _build_recalled_memory_refs(profile_context, [item for item in structured if item.key in selected_keys])
    memory["recall_policy"] = {"depth": depth, "maxContextChars": policy.context_chars,
                               "includeVector": policy.include_vector and not settings.memory_schema_enabled}
    if fact_recall is not None:
        mode = "hybrid" if fact_recall.vector_available else "keyword"
        memory["fact_retrieval"] = {
            "mode": "probe_no_match" if depth == "light" else mode,
            "selectedFactIds": [fact_id for item in profile_context["profiles"] if item.get("layer") != "core"
                                for fact_id in item.get("factIds", [])] if depth == "full" else [],
        }
        memory["fact_retrieval_candidates"] = fact_recall.candidates
    # This is an identifier of this selection, not a global persisted schema version.
    memory["context_digest"] = sha256(str(memory["compiled_context"]).encode("utf-8")).hexdigest()[:16]
    return memory


def remember_interaction(
    user_id: str,
    conversation_id: str | None,
    question: str,
    answer: str,
    *,
    extract_candidates: bool = True,
    source_message_id: str | None = None,
) -> dict[str, object]:
    add_turn(user_id, conversation_id, "user", question)
    add_turn(user_id, conversation_id, "assistant", answer)
    compress_memory(user_id, conversation_id)
    candidate_memories = extract_structured_memory(
        user_id,
        conversation_id,
        question,
        source_message_id=source_message_id,
    ) if extract_candidates else []
    text = _build_vector_memory_text(user_id, question)
    should_write, reason = _should_write_vector_memory(question, text)
    # Chat streaming extracts candidates before this function (extract_candidates=False).
    # Consult persisted governance as well, so neither path bypasses confirmation.
    has_pending_source = any(
        item.key.startswith("pending:") and item.status == "pending"
        and _normalise_match_text(item.source.partition("\n")[2]) == _normalise_match_text(question)
        for item in _load_all_structured(user_id)
    )
    if candidate_memories or has_pending_source or _is_governed_memory_text(question, _memory_governance_snapshot(user_id)):
        should_write, reason = False, "unconfirmed_or_governed_memory"
    vector_memory_write: dict[str, object] = {
        "enabled": settings.memory_vector_write_policy_enabled,
        "shouldWrite": should_write,
        "reason": reason,
        "textChars": len(text),
        "qdrantEnabled": settings.qdrant_enabled,
        "milvusEnabled": settings.milvus_enabled,
        "duplicateSkipped": False,
        "duplicateScore": None,
        "duplicateTextPreview": "",
        "writtenBackends": [],
        "failedBackends": [],
    }
    if not should_write:
        logger.info(
            "Vector memory write skipped. user_id=%s conversation_id=%s reason=%s",
            user_id,
            conversation_id,
            reason,
        )
        return {"vectorMemoryWrite": vector_memory_write, "candidateMemories": candidate_memories}
    duplicate = _find_duplicate_vector_memory(user_id, text)
    if duplicate:
        vector_memory_write.update({
            "shouldWrite": False,
            "reason": "duplicate_vector_memory",
            "duplicateSkipped": True,
            "duplicateScore": duplicate.get("score"),
            "duplicateTextPreview": str(duplicate.get("text") or "")[:120],
        })
        logger.info(
            "Vector memory write deduped. user_id=%s conversation_id=%s score=%s",
            user_id,
            conversation_id,
            duplicate.get("score"),
        )
        return {"vectorMemoryWrite": vector_memory_write, "candidateMemories": candidate_memories}
    try:
        _upsert_qdrant_memory(user_id, conversation_id, text)
        if settings.qdrant_enabled:
            vector_memory_write["writtenBackends"].append("qdrant")  # type: ignore[union-attr]
    except Exception as exception:
        _mark_vector_backend_failure("qdrant_memory", exception)
        vector_memory_write["failedBackends"].append("qdrant")  # type: ignore[union-attr]
        _log_vector_backend_failure("qdrant_memory", "write", user_id, exception, conversation_id)
    try:
        _upsert_milvus_memory(user_id, conversation_id, text)
        if settings.milvus_enabled:
            vector_memory_write["writtenBackends"].append("milvus")  # type: ignore[union-attr]
    except Exception as exception:
        _mark_vector_backend_failure("milvus_memory", exception)
        vector_memory_write["failedBackends"].append("milvus")  # type: ignore[union-attr]
        _log_vector_backend_failure("milvus_memory", "write", user_id, exception, conversation_id)
    return {"vectorMemoryWrite": vector_memory_write, "candidateMemories": candidate_memories}


def compress_memory(user_id: str, conversation_id: str | None) -> None:
    turns = _load_short_term(user_id, conversation_id)
    if len(turns) <= _compression_trigger_limit():
        return

    overflow = turns[:-settings.memory_short_term_limit]
    kept = turns[-settings.memory_short_term_limit:]
    old_summary = _load_summary(user_id, conversation_id, allow_fallback=False)
    compressed = "\n".join(f"{item.role}: {item.content}" for item in overflow)
    merged = summarize_memory(old_summary, compressed)
    _save_summary(user_id, conversation_id, merged)
    _save_short_term(user_id, conversation_id, kept)
    logger.info(
        "Memory compressed. user_id=%s conversation_id=%s overflow=%s kept=%s",
        user_id,
        conversation_id,
        len(overflow),
        len(kept),
    )


def extract_structured_memory(
    user_id: str,
    conversation_id: str | None,
    text: str,
    *,
    extraction_mode: str | None = None,
    source_message_id: str | None = None,
) -> list[dict[str, object]]:
    _apply_structured_memory_denials(user_id, text)
    candidates = _extract_structured_candidates(
        text,
        _load_short_term(user_id, conversation_id),
        extraction_mode=extraction_mode,
    )
    if not candidates:
        return []

    candidate_memories: list[dict[str, object]] = []
    for key, value, confidence in candidates:
        existing_pending = _find_pending_structured_memory(user_id, key, value)
        candidate_key = existing_pending.key if existing_pending else _pending_structured_memory_key(user_id, conversation_id, text, key, value)
        item = upsert_structured_memory(
            user_id,
            candidate_key,
            value,
            source=_format_structured_memory_source(conversation_id, text, source_message_id),
            confidence=confidence,
            status="pending",
        )
        item["targetKey"] = key
        item["schemaPath"] = schema_path_for_memory(key, value)
        candidate_memories.append(item)
    return candidate_memories


def _apply_structured_memory_denials(user_id: str, text: str) -> list[dict[str, object]]:
    if not _looks_like_memory_denial(text):
        return []
    changed: list[dict[str, object]] = []
    for item in _load_all_structured(user_id):
        if item.status != "active" or item.key.startswith("pending:"):
            continue
        if schema_path_for_memory(item.key, item.value).startswith("memory_control."):
            continue
        if not _denies_structured_memory_value(text, item.value):
            continue
        updated = set_structured_memory_status(user_id, item.key, "conflicted")
        if updated:
            changed.append(updated)
    return changed


def _looks_like_memory_denial(text: str) -> bool:
    return any(marker in text for marker in ["不是", "不再", "已经不", "没有", "别再", "不要再", "记错", "不准确", "错了", "不是这样的"])


def _denies_structured_memory_value(text: str, value: str) -> bool:
    value_terms = _denial_terms(value)
    if not value_terms:
        return False
    if not any(term in text for term in value_terms):
        return False
    compact = re.sub(r"\s+", "", text)
    return any(pattern in compact for pattern in [
        "不是",
        "不再",
        "已经不",
        "没有",
        "不要再",
        "别再",
        "记错",
        "不准确",
        "错了",
    ])


def _denial_terms(value: str) -> set[str]:
    compact = re.sub(r"[\s，。,.!！?？：:、\"'“”‘’（）()\[\]【】]", "", value)
    terms = {compact} if len(compact) >= 2 else set()
    terms.update(item for item in _split_structured_multi_value(value) if len(item) >= 2)
    terms.update(
        value[index:index + 2]
        for index in range(max(len(value) - 1, 0))
        if re.fullmatch(r"[\u4e00-\u9fff]{2}", value[index:index + 2])
    )
    return {term for term in terms if term}


def _is_governed_memory_text(text: str, governance: dict[str, object]) -> bool:
    normalized = _normalise_match_text(text)
    if not normalized:
        return False
    return any(
        term and term in normalized
        for item in [*governance.get("blockedTerms", []), *governance.get("lowConfidenceTerms", [])]
        if (term := _normalise_match_text(str(item.get("value") or "")))
    )


def _compile_recall_context(memory: dict[str, object], max_chars: int, short_chars: int) -> None:
    """Budget complete entries before emitting source/usage metadata (no blind slicing)."""
    parts: list[str] = []
    def append(part: str) -> bool:
        if not part or len("\n\n".join([*parts, part])) > max_chars:
            return False
        parts.append(part)
        return True

    append(str((memory.get("profile_context") or {}).get("context") or ""))
    # Conversation history is continuity, not a confirmed personal fact. Keep it
    # session-local and ahead of lower-priority historical/vector snippets.
    short: list[dict[str, object]] = []
    header = "当前会话上下文（非已确认的长期事实）：\n"
    for item in reversed(memory.get("short_term") or []):
        candidate = [item, *short]
        rendered = header + "\n".join(f"{turn['role']}：{turn['content']}" for turn in candidate)
        if len(rendered) > short_chars:
            break
        short = candidate
    if short and not append(header + "\n".join(f"{turn['role']}：{turn['content']}" for turn in short)):
        short = []
    memory["short_term"] = short

    structured = []
    for item in memory.get("structured") or []:
        if append("结构化记忆：" + _format_structured_context_fact(item)):
            structured.append(item)
    memory["structured"] = structured
    summary = str(memory.get("summary") or "")
    if len(summary) > max_chars // 4 or not append("当前会话摘要（非已确认的长期事实）：" + summary if summary else ""):
        memory["summary"] = ""
    retrieved = []
    for item in memory.get("retrieved") or []:
        if append("历史片段（可能过时，不作为已确认用户事实）：\n" + str(item.get("text") or "")):
            retrieved.append(item)
    memory["retrieved"] = retrieved
    selected_texts = {item.get("text") for item in retrieved}
    for source in ("semantic", "vector"):
        memory[source] = [item for item in memory.get(source) or [] if item.get("text") in selected_texts]
    memory["compiled_context"] = "\n\n".join(parts)


def format_memory_context(memory: dict[str, object]) -> str:
    if "compiled_context" in memory:
        return str(memory["compiled_context"])
    parts: list[str] = []
    summary = memory.get("summary")
    if summary:
        parts.append(f"长期摘要：{summary}")

    profile_context = (memory.get("profile_context") or {})
    if isinstance(profile_context, dict) and profile_context.get("context"):
        parts.append(str(profile_context["context"]))

    structured = memory.get("structured") or []
    if structured:
        facts = [
            _format_structured_context_fact(item)
            for item in structured  # type: ignore[arg-type]
        ]
        parts.append("结构化记忆：" + "；".join(facts))

    retrieved = memory.get("retrieved") or []
    if retrieved:
        lines = [
            f"- [{item.get('backend', 'vector')}] {item['text']}"
            for item in retrieved  # type: ignore[union-attr]
        ]
        parts.append("向量召回记忆：\n" + "\n".join(lines))

    short_term = memory.get("short_term") or []
    if short_term:
        lines = [f"{item['role']}：{item['content']}" for item in short_term]  # type: ignore[index]
        parts.append("短期记忆(Redis)：\n" + "\n".join(lines))

    return "\n\n".join(parts)


def export_memory(user_id: str, conversation_id: str | None) -> dict[str, object]:
    # Management export is not an inference request: no planner model, vector query,
    # or usage-counter mutation. Retain raw local history for user inspection.
    summary_result = _load_summary_with_meta(user_id, conversation_id, allow_fallback=False)
    memory = {
        "summary": summary_result["summary"],
        "summary_meta": {key: value for key, value in summary_result.items() if key != "summary"},
        "short_term": [asdict(item) for item in _load_short_term(user_id, conversation_id)[-settings.memory_recall_limit:]],
        "structured": [asdict(item) for item in _load_structured(user_id, "")],
        "semantic": [], "vector": [], "retrieved": [],
        "governance": _memory_governance_snapshot(user_id),
    }
    memory["short_term"] = [
        _export_turn_preview(item)
        for item in memory.get("short_term", [])  # type: ignore[union-attr]
    ]
    memory["structured_all"] = [_structured_memory_for_export(item) for item in _load_all_structured(user_id)]
    profiles = list_user_profiles(user_id, limit=300)
    evidence_counts = evidence_count_by_profile(user_id)
    memory["profiles"] = [
        {**item, "evidenceCount": evidence_counts.get(int(item["id"]), 0)}
        for item in profiles
    ]
    memory["fragments"] = list_memory_fragments(user_id, limit=300)
    memory["profile_schema"] = profile_schema_overview()
    return memory


def _structured_memory_for_export(item: StructuredMemory) -> dict[str, object]:
    result = asdict(item)
    if item.status == "pending" and item.key.startswith("pending:"):
        target_key = item.key.split(":", 2)[-1]
        result["targetKey"] = target_key
        result["schemaPath"] = schema_path_for_memory(target_key, item.value)
        result["sourceRef"] = item.source.split("\n", 1)[0].removeprefix("source_ref:")
    return result


def _sanitize_memory_content(content: str) -> str:
    return _DATA_IMAGE_PATTERN.sub("[图片 data URL 已省略]", content)


def _export_turn_preview(item: dict[str, object]) -> dict[str, object]:
    content = _sanitize_memory_content(str(item.get("content") or ""))
    limit = max(settings.memory_export_turn_max_chars, 100)
    preview = content if len(content) <= limit else content[:limit] + "…"
    return {
        **item,
        "content": preview,
        "contentChars": len(content),
        "truncated": len(content) > limit,
    }


def _merge_vector_memories(
    query: str,
    semantic: list[dict[str, object]],
    vector: list[dict[str, object]],
    top_k: int,
) -> list[dict[str, object]]:
    merged: dict[str, dict[str, object]] = {}
    for item in [*semantic, *vector]:
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        score = _normalise_score(item.get("score"))
        if score < settings.memory_vector_score_threshold:
            continue
        backend = str(item.get("backend") or "vector")
        existing = merged.get(text)
        if existing is None:
            merged[text] = {
                **item,
                "text": text,
                "score": score,
                "backend": backend,
                "backends": [backend],
            }
            continue
        existing_backends = list(existing.get("backends") or [])
        if backend not in existing_backends:
            existing_backends.append(backend)
        if score > float(existing.get("score") or 0):
            existing.update({**item, "text": text, "score": score, "backend": ",".join(existing_backends)})
        else:
            existing["backend"] = ",".join(existing_backends)
        existing["backends"] = existing_backends

    ranked = sorted(
        merged.values(),
        key=lambda item: float(item.get("score") or 0),
        reverse=True,
    )
    return rerank_items(query, ranked, "text", top_k) if current_rag_config().rerank_enabled else ranked[:top_k]


def _build_vector_memory_text(user_id: str, question: str) -> str:
    # Never copy unrelated profile facts into an ungovernable historical vector.
    text = f"用户：{_sanitize_memory_content(question).strip()}"
    return text[:settings.memory_vector_text_max_chars]


def _should_write_vector_memory(question: str, text: str) -> tuple[bool, str]:
    if not settings.memory_vector_write_policy_enabled:
        return True, "policy_disabled"

    normalized = re.sub(r"\s+", "", question or "").lower()
    if not normalized:
        return False, "empty_question"

    noise_phrases = {
        "你好", "您好", "hi", "hello", "哈喽", "在吗",
        "哈哈", "哈哈哈", "呵呵", "嘿嘿",
        "嗯", "嗯嗯", "哦", "哦哦", "好", "好的", "好啊", "可以", "行", "行吧",
        "谢谢", "谢了", "多谢", "收到", "ok", "okay",
        "继续", "继续吧", "再说", "然后呢",
    }
    if normalized in noise_phrases:
        return False, "noise_phrase"

    value_signals = (
        "我喜欢", "我不喜欢", "我更喜欢", "我经常", "我是", "我的", "我叫", "职业",
        "星座", "项目", "正在做", "最近在", "计划", "目标", "偏好", "习惯",
        "记住", "记一下", "提醒", "待办", "日程",
        "搜索", "查一下", "联网", "生成", "画", "图片", "上传",
        "代码", "后端", "前端", "算法", "数据库", "接口", "部署", "测试", "bug",
        "加班", "下班", "吃饭", "干饭", "结婚", "已婚",
        "为什么", "怎么", "如何", "什么原因", "帮我", "分析",
    )
    if any(signal in question for signal in value_signals):
        return True, "value_signal"

    if len(normalized) < settings.memory_vector_write_min_chars:
        return False, "too_short"

    if "结构化事实：" in text:
        return True, "structured_context"

    return True, "default_keep"


def _format_structured_context_fact(item: dict[str, object]) -> str:
    key = item.get("key")
    value = item.get("value")
    confidence = float(item.get("confidence") or 1.0)
    if confidence < 0.75:
        return f"{key}={value}(低置信度，仅作参考)"
    return f"{key}={value}"


def _format_structured_memory_source(
    conversation_id: str | None,
    text: str,
    source_message_id: str | None = None,
) -> str:
    ref = _structured_memory_source_ref(conversation_id, source_message_id)
    cleaned = text[:240]
    return f"source_ref:{ref}\n{cleaned}" if ref else cleaned


def _structured_memory_source_ref(conversation_id: str | None, source_message_id: str | None = None) -> str:
    if not conversation_id:
        return ""
    if conversation_id.startswith("knowledge:"):
        return conversation_id
    message_anchor = f";message:{source_message_id}" if source_message_id else ""
    return f"conversation:{conversation_id}{message_anchor}"


def _find_duplicate_vector_memory(user_id: str, text: str) -> dict[str, object] | None:
    if (
        not settings.memory_vector_dedupe_enabled
        or not settings.qdrant_enabled
        or not _vector_backend_available("qdrant_memory")
    ):
        return None
    try:
        candidates = _search_qdrant_memory(user_id, text, 1)
    except Exception as exception:
        _mark_vector_backend_failure("qdrant_memory", exception)
        logger.warning("Vector memory dedupe search skipped after failure. user_id=%s error=%s", user_id, exception)
        return None
    if not candidates:
        return None
    best = candidates[0]
    score = _normalise_score(best.get("score"))
    if score >= settings.memory_vector_dedupe_score_threshold:
        return {**best, "score": score}
    return None


def _memory_candidate_limit() -> int:
    config = current_rag_config()
    if not config.rerank_enabled:
        return settings.memory_recall_limit
    return max(settings.memory_recall_limit, config.rerank_candidate_limit)


def _normalise_score(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


STRUCTURED_MEMORY_MIN_SAVE_CONFIDENCE = 0.6
STRUCTURED_MEMORY_LOW_CONFIDENCE_MAX = 0.75
STRUCTURED_MEMORY_HIGH_CONFIDENCE_MIN = 0.85
STRUCTURED_MEMORY_MAX_CONFIDENCE = 0.95


def upsert_structured_memory(
    user_id: str,
    key: str,
    value: str,
    source: str = "manual",
    confidence: float = 1.0,
    status: str = "active",
    expires_at: float | None = None,
) -> dict[str, object]:
    from app.memory import fact_store
    if fact_store.enabled() and not key.startswith("pending:") and status != "pending":
        path = schema_path_for_memory(key, value)
        definition = PROFILE_SCHEMA.get(path)
        if definition is None:
            raise ValueError("Unknown memory schema path")
        if _normalise_memory_status(status) == "active":
            if not definition.enabled:
                raise ValueError("该槽位已停止接收新记忆，请选择其他槽位。")
            # Preserve source/conflict workflow, but its profile API writes ONLY facts.
            built = build_profile_from_structured_memory(user_id, path, value, source, confidence)
            if expires_at is not None and built.get("action") != "conflict":
                fact_store.write_slot(user_id, path, value, confidence=confidence, expires_at=expires_at)
            _disable_pending_structured_memories(user_id, path, value)
            _apply_memory_control_request(user_id, path, value)
        else:
            fact_store.write_slot(user_id, path, value, confidence=confidence, status=_normalise_memory_status(status), expires_at=expires_at)
        profile = get_user_profile(user_id, path) or {}
        from app.memory.schema_store import request_build
        request_build(user_id)  # New independent evidence can change a slot even when its value is identical.
        return {"key": path, "value": profile.get("value", value), "source": source,
                "confidence": profile.get("confidence", confidence), "status": profile.get("status", status),
                "updated_at": profile.get("updatedAt", time()), "expires_at": expires_at,
                "factIds": profile.get("factIds", []), "conflict_action": "conflict" if profile.get("status") == "conflicted" else "upsert_fact"}
    now = time()
    status = _normalise_memory_status(status)
    existing = _get_structured_memory(user_id, key)
    original_value = value
    if existing and existing.status == "active":
        merged_value = _merge_structured_memory_value(key, existing.value, value, source)
        if merged_value != value:
            value = merged_value
    conflict_action = _decide_structured_memory_conflict(existing, value, confidence, status)
    if existing and value != original_value and conflict_action == "replaced":
        conflict_action = "merged"
    confidence = _adjust_structured_confidence(existing, confidence, status, conflict_action)
    confidence = _adjust_structured_confidence_for_confirmation(key, source, confidence, status, existing)
    if conflict_action == "ignored":
        _record_structured_memory_history(
            user_id,
            key,
            existing.value if existing else None,
            value,
            "ignored",
            source,
            confidence,
            status,
        )
        logger.info(
            "Structured memory conflict ignored. user_id=%s key=%s old_value=%s new_value=%s old_confidence=%s new_confidence=%s",
            user_id,
            key,
            existing.value if existing else "",
            value,
            existing.confidence if existing else 0,
            confidence,
        )
        result = asdict(existing) if existing else {}
        result["conflict_action"] = conflict_action
        return result

    if settings.postgres_enabled:
        _ensure_postgres_schema()
        with postgres_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO structured_memory (user_id, memory_key, memory_value, source, updated_at, status, confidence, expires_at)
                    VALUES (
                        %s,
                        %s,
                        %s,
                        %s,
                        to_timestamp(%s),
                        %s,
                        %s,
                        CASE WHEN %s::double precision IS NULL THEN NULL ELSE to_timestamp(%s::double precision) END
                    )
                    ON CONFLICT (user_id, memory_key)
                    DO UPDATE SET
                        memory_value = EXCLUDED.memory_value,
                        source = EXCLUDED.source,
                        updated_at = EXCLUDED.updated_at,
                        status = EXCLUDED.status,
                        confidence = EXCLUDED.confidence,
                        expires_at = EXCLUDED.expires_at
                    """,
                    (user_id, key, value, source, now, status, confidence, expires_at, expires_at),
                )
            conn.commit()
    else:
        with _lock:
            latest_update = max(
                (item.updated_at for item in _structured[user_id].values()),
                default=0.0,
            )
            if now <= latest_update:
                now = nextafter(latest_update, inf)
            _structured[user_id][key] = StructuredMemory(
                key=key,
                value=value,
                source=source,
                updated_at=now,
                status=status,
                confidence=confidence,
                expires_at=expires_at,
            )
    logger.info(
        "Structured memory upserted. user_id=%s key=%s source=%s action=%s confidence=%s",
        user_id,
        key,
        source,
        conflict_action,
        confidence,
    )
    if status == "active" and not key.startswith("pending:"):
        _disable_pending_structured_memories(user_id, key, value)
        _sync_active_structured_memory_to_profile(user_id, key, value, source, confidence)
    _record_structured_memory_history(
        user_id,
        key,
        existing.value if existing else None,
        value,
        conflict_action,
        source,
        confidence,
        status,
    )
    result = asdict(StructuredMemory(
        key=key,
        value=value,
        source=source,
        updated_at=now,
        status=status,
        confidence=confidence,
        expires_at=expires_at,
    ))
    result["conflict_action"] = conflict_action
    return result


def delete_structured_memory(user_id: str, key: str) -> None:
    set_structured_memory_status(user_id, key, "disabled")
    logger.info("Structured memory disabled. user_id=%s key=%s", user_id, key)


def set_structured_memory_status(user_id: str, key: str, status: str) -> dict[str, object]:
    from app.memory import fact_store
    if fact_store.enabled() and not key.startswith("pending:"):
        path = schema_path_for_memory(key, "")
        profile = fact_store.write_slot(user_id, path, status=_normalise_memory_status(status))
        return {"key": path, "value": profile.get("value", ""), "status": profile.get("status", status)}
    status = _normalise_memory_status(status)
    now = time()
    existing = _get_structured_memory(user_id, key)
    confidence = _status_adjusted_confidence(existing, status)
    if settings.postgres_enabled:
        _ensure_postgres_schema()
        with postgres_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE structured_memory
                    SET status = %s, confidence = %s, updated_at = to_timestamp(%s)
                    WHERE user_id = %s AND memory_key = %s
                    RETURNING memory_key, memory_value, source, extract(epoch from updated_at), status, confidence,
                              extract(epoch from expires_at)
                    """,
                    (status, confidence, now, user_id, key),
                )
                row = cur.fetchone()
            conn.commit()
        if not row:
            return {}
        item = _structured_memory_from_row(row)
        _record_structured_memory_history(
            user_id,
            key,
            existing.value if existing else None,
            item.value,
            f"status:{status}",
            item.source,
            item.confidence,
            status,
        )
        _sync_structured_status_to_profile(user_id, key, item.value, status)
        return asdict(item)
    with _lock:
        item = _structured[user_id].get(key)
        if not item:
            return {}
        item.status = status
        item.confidence = confidence
        item.updated_at = now
        _record_structured_memory_history(user_id, key, item.value, item.value, f"status:{status}", item.source, item.confidence, status)
        logger.info("Structured memory status changed. user_id=%s key=%s status=%s", user_id, key, status)
        _sync_structured_status_to_profile(user_id, key, item.value, status)
        return asdict(item)


def set_profile_memory_status(user_id: str, schema_path: str, status: str) -> dict[str, object]:
    """Apply a profile governance decision to every store for that identity."""
    normalized_status = _normalise_memory_status(status)
    matching_structured = [
        item
        for item in _load_all_structured(user_id)
        if not item.key.startswith("pending:")
        and schema_path_for_memory(_structured_target_key(item.key), item.value) == schema_path
    ]
    for item in matching_structured:
        set_structured_memory_status(user_id, item.key, normalized_status)

    profile = set_user_profile_status(user_id, schema_path, normalized_status)
    for fragment in list_memory_fragments(user_id, category=schema_path, limit=500):
        if str(fragment.get("status") or "") != normalized_status:
            set_memory_fragment_status(user_id, int(fragment["id"]), normalized_status)
    return profile


def purge_structured_memory(user_id: str, key: str) -> None:
    existing = _get_structured_memory(user_id, key)
    if settings.postgres_enabled:
        _ensure_postgres_schema()
        with postgres_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM structured_memory WHERE user_id = %s AND memory_key = %s", (user_id, key))
            conn.commit()
    else:
        with _lock:
            _structured[user_id].pop(key, None)
    _record_structured_memory_history(
        user_id,
        key,
        existing.value if existing else None,
        None,
        "purged",
        existing.source if existing else "",
        existing.confidence if existing else 1.0,
        "purged",
    )
    logger.info("Structured memory purged. user_id=%s key=%s", user_id, key)


def _disable_pending_structured_memories(user_id: str, target_key: str, value: str) -> None:
    path = schema_path_for_memory(target_key, value)
    for item in _load_all_structured(user_id):
        if (item.status == "pending" and item.key.startswith("pending:")
                and schema_path_for_memory(_structured_target_key(item.key), item.value) == path
                and _normalise_match_text(item.value) == _normalise_match_text(value)):
            set_structured_memory_status(user_id, item.key, "disabled")


def get_structured_memory_history(user_id: str, key: str, limit: int = 30) -> list[dict[str, object]]:
    if not settings.postgres_enabled:
        return []
    _ensure_postgres_schema()
    with postgres_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, memory_key, old_value, new_value, action, source, confidence, status, created_at
                FROM structured_memory_history
                WHERE user_id = %s AND memory_key = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (user_id, key, max(1, min(limit, 100))),
            )
            rows = cur.fetchall()
    return [
        {
            "id": row[0],
            "key": row[1],
            "oldValue": row[2],
            "newValue": row[3],
            "action": row[4],
            "source": row[5],
            "confidence": row[6],
            "status": row[7],
            "createdAt": row[8].isoformat(),
        }
        for row in rows
    ]


def get_structured_memory_merge_suggestions(user_id: str) -> list[dict[str, object]]:
    items = _load_all_structured(user_id)
    suggestions: list[dict[str, object]] = []
    seen_groups: set[str] = set()

    exact_grouped: dict[tuple[str, str], list[StructuredMemory]] = defaultdict(list)
    for item in items:
        if item.status == "disabled":
            continue
        exact_grouped[(_structured_target_key(item.key), item.value)].append(item)

    for (target_key, value), group_items in exact_grouped.items():
        if len(group_items) < 2:
            continue
        group = f"duplicate:{target_key}:{value}"
        seen_groups.add(group)
        suggestions.append({
            "group": group,
            "reason": "存在重复的同值记忆，建议只保留一条，其余禁用或永久删除。",
            "items": [asdict(item) for item in sorted(group_items, key=lambda item: item.updated_at, reverse=True)],
        })

    grouped: dict[str, list[StructuredMemory]] = defaultdict(list)
    for item in items:
        if item.status == "disabled":
            continue
        grouped[_structured_group_key(_structured_target_key(item.key))].append(item)

    for group_key, group_items in grouped.items():
        active_items = [item for item in group_items if item.status == "active"]
        if len(group_items) < 2:
            continue
        values = {item.value for item in group_items}
        if len(values) <= 1 and len(active_items) <= 1:
            continue
        group = f"conflict:{group_key}"
        if group in seen_groups:
            continue
        suggestions.append({
            "group": group,
            "reason": "同类 key 存在多个值，建议人工确认是否合并或禁用旧版本。",
            "items": [asdict(item) for item in sorted(group_items, key=lambda item: item.updated_at, reverse=True)],
        })
    return suggestions


def _structured_target_key(key: str) -> str:
    if key.startswith("pending:"):
        return ":".join(key.split(":")[2:]) or key
    return key


def _structured_group_key(key: str) -> str:
    if key == "negative_preference":
        return "preference"
    if key.endswith("_negative_preference"):
        return key.removesuffix("_negative_preference")
    if key == "preference":
        return "preference"
    if key.endswith("_preference"):
        return key.removesuffix("_preference")
    return key.split(".", 1)[0].lower()


def _load_short_term(user_id: str, conversation_id: str | None) -> list[MemoryTurn]:
    key = _conversation_key(user_id, conversation_id)
    if settings.redis_enabled:
        try:
            items = _redis_client().lrange(_short_term_key(key), 0, -1)
            return [MemoryTurn(**json.loads(item)) for item in items]
        except redis.RedisError as exception:
            _log_redis_fallback("load", exception)

    with _lock:
        return list(_short_term.get(key, []))


def _save_short_term(user_id: str, conversation_id: str | None, turns: list[MemoryTurn]) -> None:
    key = _conversation_key(user_id, conversation_id)
    if settings.redis_enabled:
        try:
            client = _redis_client()
            redis_key = _short_term_key(key)
            client.delete(redis_key)
            if turns:
                client.rpush(redis_key, *[json.dumps(asdict(item), ensure_ascii=False) for item in turns])
            return
        except redis.RedisError as exception:
            _log_redis_fallback("save", exception)

    with _lock:
        _short_term[key] = list(turns)


def _load_summary(user_id: str, conversation_id: str | None, allow_fallback: bool = True) -> str:
    return str(_load_summary_with_meta(user_id, conversation_id, allow_fallback=allow_fallback)["summary"])


def _load_summary_with_meta(user_id: str, conversation_id: str | None, allow_fallback: bool = True) -> dict[str, object]:
    key = _conversation_key(user_id, conversation_id)
    requested_conversation_id = conversation_id or "default"
    if settings.postgres_enabled:
        _ensure_postgres_schema()
        with postgres_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT summary, conversation_id
                    FROM memory_summary
                    WHERE user_id = %s AND conversation_id = %s
                    """,
                    (user_id, requested_conversation_id),
                )
                row = cur.fetchone()
                if row:
                    return {
                        "summary": row[0],
                        "requestedConversationId": requested_conversation_id,
                        "sourceConversationId": row[1],
                        "fallback": False,
                    }
                if not allow_fallback:
                    return {
                        "summary": "",
                        "requestedConversationId": requested_conversation_id,
                        "sourceConversationId": None,
                        "fallback": False,
                    }
                cur.execute(
                    """
                    SELECT summary, conversation_id
                    FROM memory_summary
                    WHERE user_id = %s
                    ORDER BY updated_at DESC
                    LIMIT 1
                    """,
                    (user_id,),
                )
                fallback_row = cur.fetchone()
                return {
                    "summary": fallback_row[0] if fallback_row else "",
                    "requestedConversationId": requested_conversation_id,
                    "sourceConversationId": fallback_row[1] if fallback_row else None,
                    "fallback": bool(fallback_row),
                }

    with _lock:
        if key in _summaries:
            return {
                "summary": _summaries[key],
                "requestedConversationId": requested_conversation_id,
                "sourceConversationId": requested_conversation_id,
                "fallback": False,
            }
        if not allow_fallback:
            return {
                "summary": "",
                "requestedConversationId": requested_conversation_id,
                "sourceConversationId": None,
                "fallback": False,
            }
        user_prefix = f"{user_id}:"
        candidates = [
            (item_key.split(":", 1)[1], item)
            for item_key, item in _summaries.items()
            if item_key.startswith(user_prefix)
        ]
        source_conversation_id, summary = candidates[-1] if candidates else (None, "")
        return {
            "summary": summary,
            "requestedConversationId": requested_conversation_id,
            "sourceConversationId": source_conversation_id,
            "fallback": bool(candidates),
        }


def _save_summary(user_id: str, conversation_id: str | None, summary: str) -> None:
    key = _conversation_key(user_id, conversation_id)
    if settings.postgres_enabled:
        _ensure_postgres_schema()
        with postgres_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO memory_summary (user_id, conversation_id, summary, updated_at)
                    VALUES (%s, %s, %s, now())
                    ON CONFLICT (user_id, conversation_id)
                    DO UPDATE SET summary = EXCLUDED.summary, updated_at = now()
                    """,
                    (user_id, conversation_id or "default", summary),
                )
            conn.commit()
        return

    with _lock:
        _summaries[key] = summary


def _load_structured(user_id: str, question: str) -> list[StructuredMemory]:
    from app.memory import fact_store
    if fact_store.enabled():
        return _select_structured_memories(_load_all_structured(user_id), question)
    if settings.postgres_enabled:
        _ensure_postgres_schema()
        with postgres_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT memory_key, memory_value, source, extract(epoch from updated_at), status, confidence,
                           extract(epoch from expires_at)
                    FROM structured_memory
                    WHERE user_id = %s
                      AND status = 'active'
                      AND (expires_at IS NULL OR expires_at > now())
                    ORDER BY updated_at DESC
                    """,
                    (user_id,),
                )
                items = [
                    _structured_memory_from_row(row)
                    for row in cur.fetchall()
                ]
                return _select_structured_memories(items, question)

    with _lock:
        structured = list(_structured.get(user_id, {}).values())

    return _select_structured_memories(structured, question)


def _legacy_load_all_structured(user_id: str) -> list[StructuredMemory]:
    if settings.postgres_enabled:
        _ensure_postgres_schema()
        with postgres_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT memory_key, memory_value, source, extract(epoch from updated_at), status, confidence,
                           extract(epoch from expires_at)
                    FROM structured_memory
                    WHERE user_id = %s
                    ORDER BY updated_at DESC
                    """,
                    (user_id,),
                )
                return [_structured_memory_from_row(row) for row in cur.fetchall()]

    with _lock:
        return sorted(
            list(_structured.get(user_id, {}).values()),
            key=lambda item: item.updated_at,
            reverse=True,
        )


def _load_all_structured(user_id: str) -> list[StructuredMemory]:
    from app.memory import fact_store
    legacy = _legacy_load_all_structured(user_id)
    if not fact_store.enabled():
        return legacy
    pending = [item for item in legacy if item.key.startswith("pending:") or item.status == "pending"]
    return [*pending, *[StructuredMemory(key=p['schemaPath'], value=p['value'], source='fact_projection',
                     updated_at=p['updatedAt'], status=p['status'], confidence=p['confidence'])
                     for p in list_user_profiles(user_id, limit=500)]]


def _get_structured_memory(user_id: str, key: str) -> StructuredMemory | None:
    from app.memory import fact_store
    if fact_store.enabled() and not key.startswith("pending:"):
        path = schema_path_for_memory(key, "")
        return next((item for item in _load_all_structured(user_id) if item.key == path), None)
    if settings.postgres_enabled:
        _ensure_postgres_schema()
        with postgres_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT memory_key, memory_value, source, extract(epoch from updated_at), status, confidence,
                           extract(epoch from expires_at)
                    FROM structured_memory
                    WHERE user_id = %s AND memory_key = %s
                    """,
                    (user_id, key),
                )
                row = cur.fetchone()
                return _structured_memory_from_row(row) if row else None

    with _lock:
        return _structured.get(user_id, {}).get(key)


def _decide_structured_memory_conflict(
    existing: StructuredMemory | None,
    new_value: str,
    new_confidence: float,
    new_status: str,
) -> str:
    if existing is None:
        return "created"
    if existing.status != "active" and new_status == "active":
        return "reactivated"
    if existing.value == new_value:
        return "refreshed"
    if new_confidence + settings.structured_memory_conflict_confidence_margin < existing.confidence:
        return "ignored"
    return "replaced"


def _adjust_structured_confidence(
    existing: StructuredMemory | None,
    confidence: float,
    status: str,
    action: str,
) -> float:
    base = _clamp_confidence(confidence)
    if not existing:
        return base
    if status == "active" and action == "refreshed":
        return _clamp_confidence(max(existing.confidence, base) + 0.05, STRUCTURED_MEMORY_MAX_CONFIDENCE)
    if status == "active" and action == "reactivated":
        return _clamp_confidence(max(existing.confidence, base) + 0.03, STRUCTURED_MEMORY_MAX_CONFIDENCE)
    if status == "active" and action in {"replaced", "merged"}:
        return _clamp_confidence(max(base, 0.7))
    return base


def _adjust_structured_confidence_for_confirmation(
    key: str,
    source: str,
    confidence: float,
    status: str,
    existing: StructuredMemory | None,
) -> float:
    if existing or status != "active" or key.startswith("pending:"):
        return confidence
    if not _looks_like_user_confirmed_source(source):
        return confidence
    schema_path = schema_path_for_memory(key, "")
    if schema_path.startswith("memory_control."):
        return min(confidence, STRUCTURED_MEMORY_HIGH_CONFIDENCE_MIN)
    boost = 0.1 if confidence < STRUCTURED_MEMORY_LOW_CONFIDENCE_MAX else 0.15
    return _clamp_confidence(confidence + boost, STRUCTURED_MEMORY_MAX_CONFIDENCE)


def _looks_like_user_confirmed_source(source: str) -> bool:
    return source.startswith("source_ref:conversation:") or source == "chat_candidate"


def _status_adjusted_confidence(existing: StructuredMemory | None, status: str) -> float:
    if not existing:
        return 1.0
    if status == "active":
        return _clamp_confidence(existing.confidence + 0.03, STRUCTURED_MEMORY_MAX_CONFIDENCE)
    if status == "disabled":
        return _clamp_confidence(existing.confidence - 0.15)
    if status == "expired":
        return _clamp_confidence(min(existing.confidence, 0.5))
    return _clamp_confidence(existing.confidence)


def _clamp_confidence(value: float, upper: float = 1.0) -> float:
    return round(min(upper, max(0.0, float(value))), 4)


_MULTI_VALUE_STRUCTURED_KEYS = {
    "food_preference",
    "pet_preference",
    "sport_preference",
    "entertainment_preference",
    "technology_stack",
    "goal",
}


def _merge_structured_memory_value(key: str, existing_value: str, new_value: str, source: str) -> str:
    if key not in _MULTI_VALUE_STRUCTURED_KEYS:
        return new_value
    if _source_prefers_replacement(source):
        return new_value
    existing_items = _split_structured_multi_value(existing_value)
    new_items = _split_structured_multi_value(new_value)
    merged = list(existing_items)
    for item in new_items:
        if item and item not in merged:
            merged.append(item)
    return "、".join(merged) if merged else new_value


def _source_prefers_replacement(source: str) -> bool:
    return any(signal in source for signal in ("不喜欢", "改成", "换成", "相比于", "更喜欢", "现在喜欢", "不再"))


def _split_structured_multi_value(value: str) -> list[str]:
    return [
        item.strip()
        for item in re.split(r"[、,，;；]+", value or "")
        if item.strip()
    ]


def _upsert_qdrant_memory(user_id: str, conversation_id: str | None, text: str) -> None:
    if not settings.qdrant_enabled or not _vector_backend_available("qdrant_memory"):
        return

    global _qdrant_memory_ready
    _ensure_qdrant_memory_collection()
    point_id = str(uuid5(NAMESPACE_URL, f"memory:qdrant:{user_id}:{conversation_id}:{text}"))
    body = {
        "points": [
            {
                "id": point_id,
                "vector": embed_text(text),
                "payload": {
                    "user_id": user_id,
                    "conversation_id": conversation_id or "default",
                    "text": text,
                    "created_at": time(),
                },
            }
        ]
    }
    with httpx.Client(timeout=settings.vector_backend_timeout_seconds, headers=qdrant_headers()) as client:
        client.put(
            f"{settings.qdrant_endpoint.rstrip('/')}/collections/{settings.qdrant_memory_collection}/points",
            params={"wait": "true"},
            json=body,
        ).raise_for_status()
    logger.info("Qdrant memory upserted. user_id=%s conversation_id=%s", user_id, conversation_id)


def _search_qdrant_memory(user_id: str, question: str, top_k: int) -> list[dict[str, object]]:
    if not settings.qdrant_enabled or not _vector_backend_available("qdrant_memory"):
        return []

    _ensure_qdrant_memory_collection()
    body = {
        "vector": embed_text(question),
        "limit": top_k,
        "with_payload": True,
        "filter": {
            "must": [
                {"key": "user_id", "match": {"value": user_id}},
            ]
        },
    }
    with httpx.Client(timeout=settings.vector_backend_timeout_seconds, headers=qdrant_headers()) as client:
        response = client.post(
            f"{settings.qdrant_endpoint.rstrip('/')}/collections/{settings.qdrant_memory_collection}/points/search",
            json=body,
        )
        response.raise_for_status()
        points = response.json().get("result") or []

    return [
        {
            "text": (point.get("payload") or {}).get("text", ""),
            "score": point.get("score", 0),
            "backend": "qdrant",
        }
        for point in points
    ]


def _upsert_milvus_memory(user_id: str, conversation_id: str | None, text: str) -> None:
    if not settings.milvus_enabled or not _vector_backend_available("milvus_memory"):
        return

    _ensure_milvus_collection()
    client = _milvus_client()
    client.upsert(
        collection_name=settings.milvus_collection,
        data=[{
            "id": str(uuid5(NAMESPACE_URL, f"memory:milvus:{user_id}:{conversation_id}:{text}")),
            "user_id": user_id,
            "conversation_id": conversation_id or "default",
            "text": text,
            "vector": embed_text(text),
            "created_at": time(),
        }],
    )
    logger.info("Milvus memory upserted. user_id=%s conversation_id=%s", user_id, conversation_id)


def _search_milvus_memory(user_id: str, question: str, top_k: int) -> list[dict[str, object]]:
    if not settings.milvus_enabled or not _vector_backend_available("milvus_memory"):
        return []

    _ensure_milvus_collection()
    client = _milvus_client()
    _load_milvus_collection(client)
    result = client.search(
        collection_name=settings.milvus_collection,
        data=[embed_text(question)],
        filter=f'user_id == "{user_id}"',
        limit=top_k,
        output_fields=["text", "conversation_id", "created_at"],
    )
    if not result:
        return []

    return [
        {
            "text": item["entity"].get("text", ""),
            "score": item.get("distance", 0),
            "backend": "milvus",
        }
        for item in result[0]
    ]


def _ensure_postgres_schema() -> None:
    global _postgres_ready
    if _postgres_ready:
        return

    with postgres_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_summary (
                  user_id VARCHAR(128) NOT NULL,
                  conversation_id VARCHAR(128) NOT NULL,
                  summary TEXT NOT NULL,
                  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                  PRIMARY KEY (user_id, conversation_id)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS structured_memory (
                  user_id VARCHAR(128) NOT NULL,
                  memory_key VARCHAR(128) NOT NULL,
                  memory_value TEXT NOT NULL,
                  source TEXT NOT NULL,
                  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                  PRIMARY KEY (user_id, memory_key)
                )
                """
            )
            cur.execute("ALTER TABLE structured_memory ADD COLUMN IF NOT EXISTS status VARCHAR(32) NOT NULL DEFAULT 'active'")
            cur.execute("ALTER TABLE structured_memory ADD COLUMN IF NOT EXISTS confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0")
            cur.execute("ALTER TABLE structured_memory ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS structured_memory_history (
                  id BIGSERIAL PRIMARY KEY,
                  user_id VARCHAR(128) NOT NULL,
                  memory_key VARCHAR(128) NOT NULL,
                  old_value TEXT,
                  new_value TEXT,
                  action VARCHAR(32) NOT NULL,
                  source TEXT NOT NULL DEFAULT '',
                  confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
                  status VARCHAR(32) NOT NULL DEFAULT 'active',
                  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_structured_memory_history_user_key ON structured_memory_history(user_id, memory_key, created_at DESC)"
            )
        conn.commit()
    _postgres_ready = True


def _record_structured_memory_history(
    user_id: str,
    key: str,
    old_value: str | None,
    new_value: str | None,
    action: str,
    source: str,
    confidence: float,
    status: str,
) -> None:
    if not settings.postgres_enabled:
        return
    try:
        _ensure_postgres_schema()
        with postgres_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO structured_memory_history (
                      user_id, memory_key, old_value, new_value, action, source, confidence, status
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (user_id, key, old_value, new_value, action[:32], source, confidence, status),
                )
            conn.commit()
    except Exception:
        logger.exception("Structured memory history write failed. user_id=%s key=%s action=%s", user_id, key, action)


def _ensure_qdrant_memory_collection() -> None:
    global _qdrant_memory_ready
    if _qdrant_memory_ready:
        return

    with httpx.Client(timeout=settings.vector_backend_timeout_seconds, headers=qdrant_headers()) as client:
        response = client.get(
            f"{settings.qdrant_endpoint.rstrip('/')}/collections/{settings.qdrant_memory_collection}"
        )
        if response.status_code == 200:
            data = response.json().get("result") or {}
            existing_size = _qdrant_vector_size(data)
            if existing_size == EMBEDDING_DIMENSION:
                _qdrant_memory_ready = True
                return
            if not settings.recreate_vector_collections_on_dimension_mismatch:
                raise ValueError(
                    f"Qdrant collection {settings.qdrant_memory_collection} has vector size "
                    f"{existing_size}, expected {EMBEDDING_DIMENSION}."
                )
            client.delete(
                f"{settings.qdrant_endpoint.rstrip('/')}/collections/{settings.qdrant_memory_collection}"
            ).raise_for_status()

        if response.status_code == 404 or response.status_code == 200:
            client.put(
                f"{settings.qdrant_endpoint.rstrip('/')}/collections/{settings.qdrant_memory_collection}",
                json={"vectors": {"size": EMBEDDING_DIMENSION, "distance": "Cosine"}},
            ).raise_for_status()
        elif response.status_code != 200:
            response.raise_for_status()
    _qdrant_memory_ready = True


def _ensure_milvus_collection() -> None:
    global _milvus_ready
    if _milvus_ready:
        return

    with _milvus_init_lock:
        if _milvus_ready:
            return
        _initialize_milvus_collection()


def _initialize_milvus_collection() -> None:
    global _milvus_ready
    from pymilvus import DataType

    client = _milvus_client()
    if client.has_collection(settings.milvus_collection):
        if settings.recreate_vector_collections_on_dimension_mismatch:
            try:
                description = client.describe_collection(settings.milvus_collection)
                fields = description.get("fields") or []
                vector_field = next((field for field in fields if field.get("name") == "vector"), None)
                params = vector_field.get("params") if vector_field else {}
                existing_dim = int(params.get("dim", EMBEDDING_DIMENSION))
                if existing_dim != EMBEDDING_DIMENSION:
                    client.drop_collection(settings.milvus_collection)
                else:
                    _mark_milvus_ready(client)
                    return
            except Exception:
                client.drop_collection(settings.milvus_collection)
        else:
            _mark_milvus_ready(client)
            return

    if client.has_collection(settings.milvus_collection):
        _mark_milvus_ready(client)
        return

    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("user_id", DataType.VARCHAR, max_length=128)
    schema.add_field("conversation_id", DataType.VARCHAR, max_length=128)
    schema.add_field("text", DataType.VARCHAR, max_length=4096)
    schema.add_field("created_at", DataType.DOUBLE)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=EMBEDDING_DIMENSION)
    index_params = client.prepare_index_params()
    index_params.add_index("vector", index_type="AUTOINDEX", metric_type="COSINE")
    client.create_collection(
        collection_name=settings.milvus_collection,
        schema=schema,
        index_params=index_params,
    )
    _mark_milvus_ready(client)


def _mark_milvus_ready(client) -> None:
    global _milvus_ready
    _load_milvus_collection(client)
    _milvus_ready = True


def _load_milvus_collection(client) -> None:
    client.load_collection(collection_name=settings.milvus_collection)


def _vector_backend_available(name: str) -> bool:
    return _vector_backend_disabled_until.get(name, 0) <= time()


def _mark_vector_backend_failure(name: str, exception: Exception) -> None:
    cooldown = max(settings.vector_backend_failure_cooldown_seconds, 0)
    if cooldown <= 0:
        return
    was_available = _vector_backend_available(name)
    _vector_backend_disabled_until[name] = time() + cooldown
    if was_available:
        logger.warning(
            "Vector backend temporarily disabled. backend=%s cooldown_seconds=%s error=%s",
            name,
            cooldown,
            exception,
        )


def _log_vector_backend_failure(
    name: str,
    action: str,
    user_id: str,
    exception: Exception,
    conversation_id: str | None = None,
) -> None:
    logger.warning(
        "Vector backend %s failed. backend=%s user_id=%s conversation_id=%s error=%s",
        action,
        name,
        user_id,
        conversation_id or "",
        exception,
    )


def _redis_client() -> redis.Redis:
    return redis.Redis.from_url(settings.redis_url, decode_responses=True)


def _log_redis_fallback(action: str, exception: redis.RedisError) -> None:
    logger.warning(
        "Redis short-term memory unavailable; using process memory. action=%s error=%s",
        action,
        exception,
    )


def _milvus_client():
    from pymilvus import MilvusClient

    if settings.milvus_mode == "lite":
        return MilvusClient(settings.milvus_lite_path)
    if settings.milvus_token:
        return MilvusClient(uri=settings.milvus_uri, token=settings.milvus_token)
    return MilvusClient(uri=settings.milvus_uri)


def _extract_structured_candidates(
    text: str,
    recent_turns: list[MemoryTurn] | None = None,
    *,
    extraction_mode: str | None = None,
) -> list[tuple[str, str, float]]:
    control_candidates = _extract_memory_control_candidates(text)
    if control_candidates:
        return _dedupe_structured_candidates(control_candidates)
    text = _structured_memory_statement_text(text)
    if not text:
        return []
    if _is_operational_memory_noise_text(text):
        return []
    if _is_task_commitment_text(text):
        return []

    mode = (extraction_mode or settings.structured_memory_extractor).lower()
    if mode not in {"rule", "llm", "hybrid"}:
        mode = "hybrid"

    candidates: list[tuple[str, str, float]] = []
    if mode in {"rule", "hybrid"}:
        candidates.extend(_extract_structured_candidates_by_rule(text))

    # The model is a fallback for first-person facts that deterministic rules do
    # not cover. Running it on generic commands (for example "请只回复 …") lets
    # model names and task labels leak into long-term-memory candidates.
    if mode in {"llm", "hybrid"} and _looks_like_direct_user_memory_statement(text):
        candidates.extend(_extract_structured_candidates_by_llm(text, recent_turns or []))

    return _dedupe_structured_candidates(candidates)


def _dedupe_structured_candidates(candidates: list[tuple[str, str, float]]) -> list[tuple[str, str, float]]:
    deduped: dict[str, tuple[str, float]] = {}
    for key, value, confidence in candidates:
        normalised = _normalise_structured_candidate(key, value)
        if normalised:
            normalised_key, normalised_value = normalised
            existing = deduped.get(normalised_key)
            if existing is None or _prefer_structured_candidate(normalised_value, confidence, existing[0], existing[1]):
                deduped[normalised_key] = (normalised_value, confidence)
    canonical: dict[tuple[str, str], tuple[str, str, float]] = {}
    for key, (value, confidence) in deduped.items():
        identity = (schema_path_for_memory(key, value), _normalise_match_text(value))
        if identity not in canonical:
            canonical[identity] = (key, value, confidence)
        else:
            first_key, first_value, first_confidence = canonical[identity]
            canonical[identity] = (first_key, first_value, max(confidence, first_confidence))
    return list(canonical.values())


def _prefer_structured_candidate(value: str, confidence: float, existing_value: str, existing_confidence: float) -> bool:
    value_key = _normalise_candidate_text_for_compare(value)
    existing_key = _normalise_candidate_text_for_compare(existing_value)
    if value_key and existing_key and (value_key in existing_key or existing_key in value_key):
        if len(value_key) != len(existing_key):
            return len(value_key) < len(existing_key)
    return confidence >= existing_confidence


def _normalise_candidate_text_for_compare(value: str) -> str:
    return re.sub(r"[\s，。,.!！?？：:、\"'“”‘’（）()\[\]【】]", "", value)


def _calibrate_structured_confidence(key: str, confidence: float, source_text: str) -> float:
    schema_path = schema_path_for_memory(key, "")
    if not schema_path.startswith("memory_control.") and not _looks_like_direct_user_memory_statement(source_text):
        confidence = min(confidence, 0.7)
    if not schema_path.startswith("preferences."):
        return confidence
    if _looks_like_uncertain_preference_text(source_text):
        return min(confidence, 0.65)
    if _looks_like_soft_preference_text(source_text):
        return min(confidence, 0.72)
    if _looks_like_strong_preference_text(source_text):
        return max(confidence, 0.9)
    return min(confidence, STRUCTURED_MEMORY_HIGH_CONFIDENCE_MIN)


def _extract_structured_candidates_by_rule(text: str) -> list[tuple[str, str, float]]:
    candidates: list[tuple[str, str, float]] = []
    if _is_question_like_text(text):
        return []

    control_candidates = _extract_memory_control_candidates(text)
    if control_candidates:
        return control_candidates

    intro_match = re.search(r"我是([^，。,.!\n]{1,16})喜欢([^，。,.!\n]{1,64})", text)
    if intro_match:
        candidates.append(("name", intro_match.group(1).strip(), 0.85))
        value = intro_match.group(2).strip()
        candidates.append((_preference_key_for_value(value), value, 0.85))

    strong_preference_patterns = [
        r"我(?:非常|特别|很|超|最|一直|明确|肯定)(?:都|会)?喜欢([^，。,.!\n]{1,64})",
        r"我喜欢([^，。,.!\n]{1,64})(?:很久了|好多年了|一直没变)",
    ]
    for pattern in strong_preference_patterns:
        for match in re.finditer(pattern, text):
            value = match.group(1).strip()
            candidates.append((_preference_key_for_value(value), value, 0.9))

    uncertain_preference_patterns = [
        r"我(?:可能|也许|大概|有点|似乎)(?:会)?喜欢([^，。,.!\n]{1,64}?)(?:，?但(?:也)?不太确定|但不确定|不过(?:也)?不太确定|。|$)",
        r"我喜欢([^，。,.!\n]{1,64}?)(?:，?但(?:也)?不太确定|但不确定|不过(?:也)?不太确定)",
    ]
    for pattern in uncertain_preference_patterns:
        for match in re.finditer(pattern, text):
            value = match.group(1).strip()
            candidates.append((_preference_key_for_value(value), value, 0.65))

    career_patterns = [
        r"我的(?:职业|工作|岗位)是([^，。,.!\n]{1,64})",
        r"我(?:现在|目前|当前|如今)是(?:一个|一名)?([^，。,.!\n]{0,32}?(?:工程师|程序员|架构师|产品经理|设计师|开发|运营|学生|教师|医生|律师))(?=[，。,.!\n]|$)",
        r"我是(?:一个|一名)?([^，。,.!\n]{0,32}?(?:工程师|程序员|架构师|产品经理|设计师|开发|运营|学生|教师|医生|律师))(?=[，。,.!\n]|$)",
    ]
    for pattern in career_patterns:
        for match in re.finditer(pattern, text):
            candidates.append(("career", match.group(1).strip(), 0.9))

    zodiac_patterns = [
        r"我的星座是([^，。,.!\n]{1,16})",
        r"我是([^，。,.!\n]{1,12}?)(?:星座|座)",
    ]
    for pattern in zodiac_patterns:
        for match in re.finditer(pattern, text):
            candidates.append(("zodiac", _normalise_zodiac_value(match.group(1)), 0.9))

    patterns = [
        (r"我叫([^，。,.!\n]{1,32})", "name"),
        (r"我是([^，。,.!\n]{1,32})", "identity"),
        (r"我的([^，。,.!\n]{1,16})是([^，。,.!\n]{1,64})", None),
        (r"我喜欢([^，。,.!\n]{1,64})", "preference"),
        (r"我更喜欢([^，。,.!\n]{1,64})", "preference"),
        (r"相比于[^，。,.!\n]{1,64}我[更跟]?喜欢([^，。,.!\n]{1,64})", "preference"),
        (r"我(?:不喜欢|讨厌|不爱|不想要)([^，。,.!\n]{1,64})", "negative_preference"),
        (r"我想(?:要)?去([^，。,.!\n]{1,32})(?:旅行|旅游|玩|看看|逛逛)?", "travel_interest"),
    ]
    patterns.extend([
        (r"我正在做([^，。,.!\n]{1,64})", "current_project"),
        (r"我想(?:要)?(?:做|学习|尝试|开始)([^，。,.!\n]{1,64})", "goal"),
        (r"我(?:平时|一直|从来)?(?:忌口|不吃|不能吃|忌食)([^，。,.!\n]{1,64})", "preferences.food.restrictions"),
        (r"我(?:平时|通常|一般)([^，。,.!\n]{1,40}?)(?:有空|方便(?:约|开会))", "schedule.availability"),
        (r"我(?:每天|通常|平时)([^，。,.!\n]{1,40}?)(?:不方便被打扰|不希望被打扰|不接电话)", "schedule.quiet_hours"),
        (r"我习惯(?:通过|用)([^，。,.!\n]{1,40}?)(?:来)?(?:练习|学习)", "learning.practice_style"),
    ])

    for pattern, fixed_key in patterns:
        for match in re.finditer(pattern, text):
            if fixed_key is None:
                candidates.append((_normalise_structured_key(match.group(1)), match.group(2).strip(), 0.8))
            elif fixed_key == "identity" and _looks_like_mixed_identity(match.group(1)):
                continue
            elif fixed_key == "preference":
                value = match.group(1).strip()
                confidence = 0.65 if _looks_like_uncertain_preference_text(text) else 0.85
                candidates.append((_preference_key_for_value(value), value, confidence))
            elif fixed_key == "negative_preference":
                value = match.group(1).strip()
                candidates.append((_negative_preference_key_for_value(value), value, 0.9))
            else:
                candidates.append((fixed_key, match.group(1).strip(), 0.85))
    return [
        (key, value, _calibrate_structured_confidence(key, confidence, text))
        for key, value, confidence in candidates
        if _is_valid_structured_candidate(key, value)
    ]


def _looks_like_uncertain_preference_text(text: str) -> bool:
    return any(marker in text for marker in ["可能", "也许", "大概喜欢", "大概会喜欢", "似乎", "不太确定", "不确定"])


def _looks_like_soft_preference_text(text: str) -> bool:
    return any(marker in text for marker in ["大概率", "倾向", "更能接受", "更愿意", "通常会", "不完全", "不是完全", "不排斥"])


def _looks_like_strong_preference_text(text: str) -> bool:
    return any(marker in text for marker in ["非常喜欢", "特别喜欢", "很喜欢", "超喜欢", "最喜欢", "一直喜欢", "明确喜欢", "肯定喜欢"])


def _looks_like_direct_user_memory_statement(text: str) -> bool:
    return any(marker in text for marker in ["我", "我的", "自己", "本人", "以后帮我", "可以默认我", "最近在做", "正在做", "请记住", "记一下", "记下来"])


def _structured_memory_statement_text(text: str) -> str:
    """Keep independent assertions when a turn also contains a question or task."""
    if not (_is_question_like_text(text) or _is_operational_memory_noise_text(text) or _is_task_commitment_text(text)):
        return text

    # Source material must not turn into first-person facts after clause splitting.
    text = re.sub(r"```[\s\S]*?(?:```|$)|`[^`\n]*`", "", text)
    text = re.sub(
        r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"\n]*"|\x27[^\x27\n]*\x27',
        lambda match: "" if _looks_like_direct_user_memory_statement(match.group()) else match.group(),
        text,
    )
    statements: list[str] = []
    personal_clause = re.compile(
        r"^(?:(?:其实|另外|而且|不过|但是|但|对了)\s*)?"
        r"(?:(?:请|帮我)?(?:记住|记一下|记下来)[：:\s]*)?(?:我|本人|自己|最近在做|正在做|以后帮我|可以默认我)"
    )
    source_scope = False
    for sentence in re.split(r"(?<=[。.!！?？\n])", text):
        for clause in re.split(r"(?<=[，,；;])", sentence):
            clause = clause.strip()
            # Source/task introductions also govern following lines and sentences.
            if (re.search(r"假设|假如|假定|假装|如果|要是|倘若|比如|例如|示例|例句|台词|翻译|改写|润色|转述|引用|他说|她说|扮演|(?:说|写道|表示|提到)[：:]|(?:说|写道|表示|提到)[，,；;]?$", clause)
                    or _is_operational_memory_noise_text(clause) or _is_task_commitment_text(clause)):
                source_scope = True
                break
            if (clause.endswith(('：', ':')) and not personal_clause.match(clause)
                    and not re.fullmatch(r"(?:请|帮我)?(?:记住|记一下|记下来)[：:\s]*", clause)):
                source_scope = True
                break
            if _is_question_like_text(clause):
                continue
            if _looks_like_direct_user_memory_statement(clause) and not personal_clause.match(clause):
                source_scope = True
                break
            if clause:
                statements.append(clause.rstrip("，,；;"))
        if source_scope:
            break
    # Keep nearby uncertainty qualifiers, but require an actual personal clause.
    if not any(personal_clause.match(clause) for clause in statements):
        return ""
    return "\n".join(statements)


def _extract_structured_candidates_by_llm(text: str, recent_turns: list[MemoryTurn]) -> list[tuple[str, str, float]]:
    recent = recent_turns[-settings.structured_memory_recent_turns:]
    recent_text = "\n".join(f"{item.role}: {item.content}" for item in recent)
    try:
        memories = invoke_structured_memory_chain(text, recent_text)
    except Exception:
        logger.exception("LLM structured memory extraction failed.")
        return []

    candidates: list[tuple[str, str, float]] = []
    for item in memories:
        confidence = float(item.get("confidence") or 0)
        if confidence < STRUCTURED_MEMORY_MIN_SAVE_CONFIDENCE:
            continue
        key = str(item.get("key") or "").strip()
        value = str(item.get("value") or "").strip()
        normalised = _normalise_structured_candidate(key, value)
        if normalised:
            normalised_key, normalised_value = normalised
            confidence = _calibrate_structured_confidence(normalised_key, confidence, text)
            candidates.append((normalised_key, normalised_value, confidence))
    return candidates


def _is_question_like_text(text: str) -> bool:
    return bool(_QUESTION_LIKE_PATTERN.search(text))


def _is_task_commitment_text(text: str) -> bool:
    return bool(_task_commitment_goal(text))


def _is_operational_memory_noise_text(text: str) -> bool:
    operation_markers = [
        "创建待办",
        "加个待办",
        "创建日历",
        "加个日程",
        "待确认操作",
        "确认执行",
        "创建计划",
        "拆一个三步",
        "三步推进计划",
        "拆解计划",
        "推进计划",
    ]
    if any(marker in text for marker in operation_markers):
        return True
    return "基于" in text and "目标" in text and "拆" in text and "计划" in text


def _task_commitment_goal(text: str) -> str:
    match = re.search(
        r"((?:这周|本周|今天|明天|后天|下周[一二三四五六日天]?|周[一二三四五六日天]?)?"
        r"(?:我)?(?:要|想要|需要|打算|计划)(?:完成|做完|搞定|处理|推进|写完|整理|提交)[^，。,.!\n]{2,80})",
        text,
    )
    return match.group(1).strip() if match else ""


def _is_valid_structured_candidate(key: str, value: str) -> bool:
    cleaned_value = value.strip(" \t\r\n，。,.!！?？")
    return bool(key.strip() and cleaned_value and cleaned_value not in _INVALID_STRUCTURED_VALUES)


def _normalise_structured_candidate(key: str, value: str) -> tuple[str, str] | None:
    normalised_key = _normalise_structured_key(key)
    normalised_value = value.strip()
    if not _is_valid_structured_candidate(normalised_key, normalised_value):
        return None
    if normalised_key == "identity":
        if _looks_like_zodiac_value(normalised_value):
            return "zodiac", _normalise_zodiac_value(normalised_value)
        if _looks_like_mixed_identity(normalised_value):
            return None
    if normalised_key == "preference":
        normalised_key = _preference_key_for_value(normalised_value)
    if normalised_key in {"negative_preference", "dislike", "不喜欢", "厌恶"}:
        normalised_key = _negative_preference_key_for_value(normalised_value)
    definition = PROFILE_SCHEMA.get(schema_path_for_memory(normalised_key, normalised_value))
    if definition is None or not definition.enabled:
        return None
    if normalised_key == "zodiac":
        normalised_value = _normalise_zodiac_value(normalised_value)
    return normalised_key, normalised_value


def _negative_preference_key_for_value(value: str) -> str:
    preference_key = _preference_key_for_value(value)
    if preference_key.endswith("_preference") and preference_key != "preference":
        return preference_key.replace("_preference", "_negative_preference")
    return "negative_preference"


def _preference_key_for_value(value: str) -> str:
    cleaned = value.strip()
    if re.match(r"(?:通过|用).{1,40}(?:练习|学习)$", cleaned):
        return "learning.practice_style"
    if _contains_any(cleaned, _FOOD_PREFERENCE_TERMS):
        return "food_preference"
    if _contains_any(cleaned, _PET_PREFERENCE_TERMS):
        return "pet_preference"
    if _contains_any(cleaned, _SPORT_PREFERENCE_TERMS):
        return "sport_preference"
    if _contains_any(cleaned, _ENTERTAINMENT_PREFERENCE_TERMS):
        return "entertainment_preference"
    return "preference"


def _contains_any(value: str, terms: set[str]) -> bool:
    return any(term in value for term in terms)


def _looks_like_mixed_identity(value: str) -> bool:
    return any(marker in value for marker in ["喜欢", "不喜欢", "爱", "讨厌", "敲代码", "正在做", "星座", "座"])


def _looks_like_zodiac_value(value: str) -> bool:
    cleaned = value.strip()
    zodiac_names = ["白羊", "金牛", "双子", "巨蟹", "狮子", "处女", "天秤", "天蝎", "射手", "摩羯", "水瓶", "双鱼"]
    return any(name in cleaned for name in zodiac_names) and ("座" in cleaned or "星座" in cleaned)


def _normalise_zodiac_value(value: str) -> str:
    cleaned = value.strip()
    if cleaned.endswith("星座"):
        cleaned = cleaned[:-2]
    if not cleaned.endswith("座"):
        cleaned = f"{cleaned}座"
    return cleaned


def _normalise_structured_key(key: str) -> str:
    cleaned = key.strip()
    return {
        "职业": "career",
        "工作": "career",
        "岗位": "career",
        "名字": "name",
        "姓名": "name",
        "星座": "zodiac",
        "项目": "current_project",
        "目标": "goal",
        "偏好": "preference",
        "喜好": "preference",
        "负向偏好": "negative_preference",
        "不喜欢": "negative_preference",
        "讨厌": "negative_preference",
        "食物偏好": "food_preference",
        "水果偏好": "food_preference",
        "饮食禁忌": "preferences.food.restrictions",
        "忌口": "preferences.food.restrictions",
        "宠物偏好": "pet_preference",
        "动物偏好": "pet_preference",
        "运动偏好": "sport_preference",
        "不喜欢的运动": "sport_negative_preference",
        "时区": "schedule.timezone",
        "常用时区": "schedule.timezone",
        "可约时段": "schedule.availability",
        "免打扰时段": "schedule.quiet_hours",
        "学习水平": "learning.level",
        "学习目标": "learning.goals",
        "练习偏好": "learning.practice_style",
        "娱乐偏好": "entertainment_preference",
        "遗忘请求": "forget_request",
        "忘记": "forget_request",
        "删除记忆": "forget_request",
        "敏感信息": "sensitive_info",
        "隐私": "sensitive_info",
        "说话风格": "preferences.communication_style",
        "沟通风格": "preferences.communication_style",
        "输出风格": "preferences.output_style",
        "语言": "identity.language",
        "语言习惯": "preferences.verbal_habits",
        "社交偏好": "relationships.social_preferences",
        "社交风格": "relationships.social_style",
        "边界": "interaction.boundaries",
        "互动边界": "interaction.boundaries",
        "触发点": "interaction.triggers",
    }.get(cleaned, cleaned)


def _extract_memory_control_candidates(text: str) -> list[tuple[str, str, float]]:
    candidates: list[tuple[str, str, float]] = []
    forget_patterns = [
        r"(?:请)?(?:忘掉|忘记|别记|不要记|别保存|不要保存|删除记忆)(?:一下|这个|这件事|关于|掉)?[：:\s]*([^，。,.!\n]{1,80})",
        r"([^，。,.!\n]{1,80})(?:这件事|这个)?(?:别记|不要记|别保存|不要保存)",
    ]
    sensitive_patterns = [
        r"(?:这个|这件事|以下内容|关于)?(?:比较隐私|很隐私|是隐私|比较敏感|很敏感|是敏感信息)[：:\s]*([^，。,.!\n]{0,100})",
        r"([^，。,.!\n]{1,100})(?:比较隐私|很隐私|是隐私|比较敏感|很敏感|是敏感信息)",
    ]
    for pattern in forget_patterns:
        for match in re.finditer(pattern, text):
            value = _clean_memory_control_value(match.group(1), text)
            if value:
                candidates.append(("forget_request", value, 0.95))
    for pattern in sensitive_patterns:
        for match in re.finditer(pattern, text):
            value = _clean_memory_control_value(match.group(1), text)
            if value:
                candidates.append(("sensitive_info", value, 0.9))
    return candidates


def _clean_memory_control_value(value: str, fallback: str) -> str:
    cleaned = (value or "").strip(" ：:，,。.!！？? \t\r\n")
    if cleaned in {"这个", "这件事", "一下", "关于"}:
        cleaned = ""
    if not cleaned:
        cleaned = fallback.strip(" ：:，,。.!！？? \t\r\n")
    cleaned = re.split(r"(?:比较隐私|很隐私|是隐私|比较敏感|很敏感|是敏感信息)", cleaned, maxsplit=1)[0].strip(" ：:，,。.!！？? \t\r\n") or cleaned
    for prefix in ["关于", "这个", "这件事", "一下"]:
        if cleaned.startswith(prefix):
            cleaned = cleaned.removeprefix(prefix).strip(" ：:，,。.")
    for suffix in ["好吗", "吗", "呢", "吧"]:
        if cleaned.endswith(suffix):
            cleaned = cleaned.removesuffix(suffix).strip(" ：:，,。.")
    return cleaned[:120]


def _find_pending_structured_memory(user_id: str, target_key: str, value: str) -> StructuredMemory | None:
    pending_suffix = f":{target_key}"
    if settings.postgres_enabled:
        _ensure_postgres_schema()
        try:
            with postgres_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT memory_key, memory_value, source, extract(epoch from updated_at), status, confidence,
                               extract(epoch from expires_at)
                        FROM structured_memory
                        WHERE user_id = %s
                          AND status = 'pending'
                          AND memory_key LIKE 'pending:%%'
                          AND memory_key LIKE %s
                          AND memory_value = %s
                        ORDER BY updated_at DESC
                        LIMIT 1
                        """,
                        (user_id, f"%{pending_suffix}", value),
                    )
                    row = cur.fetchone()
                    return _structured_memory_from_row(row) if row else None
        except Exception:
            logger.exception("Find pending structured memory failed. user_id=%s target_key=%s", user_id, target_key)
            return None

    with _lock:
        for item in sorted(_structured.get(user_id, {}).values(), key=lambda memory: memory.updated_at, reverse=True):
            if (
                item.status == "pending"
                and item.key.startswith("pending:")
                and item.key.endswith(pending_suffix)
                and item.value == value
            ):
                return item
    return None


def _structured_memory_from_row(row: tuple) -> StructuredMemory:
    expires_at = float(row[6]) if row[6] is not None else None
    return StructuredMemory(
        key=row[0],
        value=row[1],
        source=row[2],
        updated_at=float(row[3]),
        status=row[4] or "active",
        confidence=float(row[5] or 1.0),
        expires_at=expires_at,
    )


def _sync_active_structured_memory_to_profile(
    user_id: str,
    key: str,
    value: str,
    source: str,
    confidence: float,
) -> None:
    try:
        build_profile_from_structured_memory(user_id, key, value, source, confidence)
        _apply_memory_control_request(user_id, key, value)
    except Exception:
        logger.exception("V2 profile sync failed. user_id=%s key=%s", user_id, key)


def _sync_structured_status_to_profile(user_id: str, key: str, value: str, status: str) -> None:
    if key.startswith("pending:"):
        return
    try:
        schema_path = schema_path_for_memory(key, value)
        set_user_profile_status(user_id, schema_path, status)
        for fragment in list_memory_fragments(user_id, category=schema_path, limit=200):
            if str(fragment.get("normalizedText") or "") == value:
                set_memory_fragment_status(user_id, int(fragment["id"]), status)
    except Exception:
        logger.exception("V2 profile status sync failed. user_id=%s key=%s status=%s", user_id, key, status)


def _apply_memory_control_request(user_id: str, key: str, value: str) -> None:
    schema_path = schema_path_for_memory(key, value)
    if schema_path == "memory_control.forget_requests":
        _apply_memory_value_status(user_id, value, "forgotten")
    elif schema_path == "memory_control.sensitive_info":
        _apply_memory_value_status(user_id, value, "disabled")


def _apply_memory_value_status(user_id: str, target: str, status: str) -> None:
    target = target.strip()
    if not target:
        return
    for item in _load_all_structured(user_id):
        if item.key.startswith("pending:") or schema_path_for_memory(item.key, item.value).startswith("memory_control."):
            continue
        if item.status == status:
            continue
        if _memory_text_matches(target, [item.key, item.value, item.source]):
            set_structured_memory_status(user_id, item.key, status)

    for profile in list_user_profiles(user_id, limit=500):
        schema_path = str(profile.get("schemaPath") or "")
        if schema_path.startswith("memory_control.") or profile.get("status") == status:
            continue
        if _memory_text_matches(target, [schema_path, str(profile.get("value") or ""), str(profile.get("summary") or "")]):
            set_user_profile_status(user_id, schema_path, status)

    for fragment in list_memory_fragments(user_id, limit=500):
        if str(fragment.get("category") or "").startswith("memory_control.") or fragment.get("status") == status:
            continue
        if _memory_text_matches(
            target,
            [
                str(fragment.get("category") or ""),
                str(fragment.get("normalizedText") or ""),
                str(fragment.get("sourceText") or ""),
            ],
        ):
            set_memory_fragment_status(user_id, int(fragment["id"]), status)


def _memory_text_matches(target: str, candidates: list[str]) -> bool:
    normalized_target = _normalise_match_text(target)
    if not normalized_target:
        return False
    for candidate in candidates:
        normalized_candidate = _normalise_match_text(candidate)
        if not normalized_candidate:
            continue
        if normalized_target in normalized_candidate or normalized_candidate in normalized_target:
            return True
    return False


def _normalise_match_text(value: str) -> str:
    return re.sub(r"[\s：:，,。.!！？?、；;\"'“”]+", "", value or "").lower()


def _memory_governance_snapshot(user_id: str) -> dict[str, object]:
    blocked_terms: list[dict[str, object]] = []
    low_confidence_terms: list[dict[str, object]] = []
    seen_blocked: set[str] = set()
    seen_low: set[str] = set()
    structured_items = _load_all_structured(user_id)
    profiles = list_user_profiles(user_id, limit=500)
    fragments = list_memory_fragments(user_id, limit=500)
    active_successors = _active_memory_successors(structured_items, profiles)
    from app.memory import fact_store
    if fact_store.enabled():
        all_facts = fact_store.list_facts(user_id, include_history=True)
        active_values = [_normalise_match_text(f['value']) for f in all_facts if f['status'] == 'active']
        for fact in all_facts:
            if fact['status'] in {'disabled', 'forgotten', 'expired', 'superseded', 'conflicted'}:
                normalized = _normalise_match_text(fact['value'])
                if normalized and not any(normalized in value for value in active_values):
                    _append_unique_governance_term(blocked_terms, seen_blocked, fact['value'], fact['status'],
                                                   fact['schemaPath'], 'fact', f"fact:{fact['factId']}")
    governed_paths = {
        str(profile.get("schemaPath") or "")
        for profile in profiles
        if str(profile.get("status") or "") != "active" or float(profile.get("confidence") or 0) < 0.75
    }

    # Profiles are the user-facing governance entity, so retain their stable IDs
    # before considering duplicate structured or fragment records.
    for profile in profiles:
        schema_path = str(profile.get("schemaPath") or "")
        value = str(profile.get("value") or profile.get("summary") or "")
        status = str(profile.get("status") or "")
        confidence = float(profile.get("confidence") or 0.0)
        record_ref = {"kind": "profile", "id": profile.get("id")}
        if schema_path.startswith("memory_control."):
            if status == "active":
                _append_unique_governance_term(
                    blocked_terms, seen_blocked, value, status, schema_path, "profile", record_ref
                )
            continue
        if status in {"pending", "disabled", "forgotten", "conflicted", "expired"}:
            _append_unique_governance_term(
                blocked_terms, seen_blocked, value, status, schema_path, "profile", record_ref
            )
        elif status == "active" and confidence < 0.75:
            _append_unique_governance_term(
                low_confidence_terms, seen_low, value, status, schema_path, "profile", record_ref
            )

    for item in structured_items:
        target_key = _structured_target_key(item.key)
        schema_path = schema_path_for_memory(target_key, item.value)
        record_kind = "candidate" if item.key.startswith("pending:") else "structured"
        record_ref = {"kind": record_kind, "id": item.key}

        if item.key.startswith("pending:"):
            # A disabled pending row can mean either “accepted and consumed” or
            # “rejected”. An active canonical successor distinguishes the two and
            # keeps historical accepted candidates from blocking valid recall.
            if item.status in {"pending", "disabled", "forgotten", "conflicted", "expired"}:
                if _has_active_memory_successor(schema_path, item.value, active_successors):
                    continue
                # The user can correct the candidate's category in the existing
                # confirmation form. A consumed row must not block that same,
                # now-confirmed value merely because its original category differs.
                if item.status == "disabled" and any(
                    candidate_value == _normalise_match_text(item.value)
                    and not candidate_path.startswith("memory_control.")
                    for candidate_path, candidate_value in active_successors
                ):
                    continue
                _append_unique_governance_term(
                    blocked_terms,
                    seen_blocked,
                    item.value,
                    item.status,
                    schema_path,
                    "candidate",
                    record_ref,
                )
            continue

        if schema_path.startswith("memory_control."):
            if item.status == "active" and item.value:
                _append_unique_governance_term(
                    blocked_terms,
                    seen_blocked,
                    item.value,
                    item.status,
                    schema_path,
                    "structured",
                    record_ref,
                )
            continue
        if (schema_path in governed_paths or item.status in {"disabled", "forgotten", "conflicted", "expired"}
                or (item.expires_at is not None and item.expires_at <= time())):
            _append_unique_governance_term(
                blocked_terms, seen_blocked, item.value, item.status, schema_path, "structured", record_ref
            )
        elif item.status == "active" and item.confidence < 0.75:
            _append_unique_governance_term(
                low_confidence_terms, seen_low, item.value, item.status, schema_path, "structured", record_ref
            )

    for fragment in fragments:
        status = str(fragment.get("status") or "")
        schema_path = str(fragment.get("category") or "")
        if status not in {"disabled", "forgotten", "conflicted", "expired"} and schema_path not in governed_paths:
            continue
        value = str(fragment.get("normalizedText") or fragment.get("sourceText") or "")
        _append_unique_governance_term(
            blocked_terms,
            seen_blocked,
            value,
            status,
            schema_path,
            "fragment",
            {"kind": "fragment", "id": fragment.get("id")},
        )

    return {
        "blockedTerms": blocked_terms,
        "lowConfidenceTerms": low_confidence_terms,
    }


def _active_memory_successors(
    structured_items: list[StructuredMemory],
    profiles: list[dict[str, object]],
) -> list[tuple[str, str]]:
    unavailable_paths = {
        str(profile.get("schemaPath") or "") for profile in profiles
        if str(profile.get("status") or "") != "active" or float(profile.get("confidence") or 0) < 0.75
    }
    successors = [
        (
            schema_path_for_memory(_structured_target_key(item.key), item.value),
            _normalise_match_text(item.value),
        )
        for item in structured_items
        if item.status == "active" and item.confidence >= 0.75 and not item.key.startswith("pending:")
        and (item.expires_at is None or item.expires_at > time())
        and schema_path_for_memory(item.key, item.value) not in unavailable_paths
    ]
    successors.extend(
        (
            str(profile.get("schemaPath") or ""),
            _normalise_match_text(str(profile.get("value") or profile.get("summary") or "")),
        )
        for profile in profiles
        if str(profile.get("status") or "") == "active" and float(profile.get("confidence") or 0) >= 0.75
    )
    return [(schema_path, value) for schema_path, value in successors if schema_path and value]


def _has_active_memory_successor(
    schema_path: str,
    value: str,
    successors: list[tuple[str, str]],
) -> bool:
    normalized = _normalise_match_text(value)
    return any(
        candidate_path == schema_path
        and (normalized == candidate_value or normalized in candidate_value or candidate_value in normalized)
        for candidate_path, candidate_value in successors
        if normalized and candidate_value
    )


def _build_recalled_memory_refs(
    profile_context: dict[str, object],
    structured: list[StructuredMemory],
) -> list[dict[str, object]]:
    refs: list[dict[str, object]] = []
    for profile in profile_context.get("profiles") or []:
        if not isinstance(profile, dict) or str(profile.get("status") or "") != "active":
            continue
        refs.append({
            "kind": "profile",
            "id": profile.get("id"),
            "schemaPath": str(profile.get("schemaPath") or ""),
            "value": str(profile.get("value") or profile.get("summary") or ""),
            "status": "active",
        })
    for fragment in profile_context.get("fragments") or []:
        if not isinstance(fragment, dict) or str(fragment.get("status") or "") != "active":
            continue
        refs.append({
            "kind": "fragment",
            "id": fragment.get("id"),
            "schemaPath": str(fragment.get("category") or ""),
            "value": str(fragment.get("normalizedText") or fragment.get("sourceText") or ""),
            "status": "active",
            "sourceRef": str(fragment.get("sourceRef") or ""),
        })
    for item in structured:
        if item.status != "active" or item.key.startswith("pending:"):
            continue
        refs.append({
            "kind": "structured",
            "id": item.key,
            "schemaPath": schema_path_for_memory(_structured_target_key(item.key), item.value),
            "value": item.value,
            "status": "active",
        })
    return refs


def _append_unique_governance_term(
    items: list[dict[str, object]],
    seen: set[str],
    value: str,
    status: str,
    schema_path: str,
    source: str,
    record_ref: dict[str, object] | None = None,
) -> None:
    normalized = _normalise_match_text(value)
    identity = f"{schema_path}:{normalized}"
    if not normalized or identity in seen:
        return
    seen.add(identity)
    items.append({
        "value": value,
        "status": status,
        "schemaPath": schema_path,
        "source": source,
        "recordRef": record_ref or {"kind": source},
    })


def _normalise_memory_status(status: str) -> str:
    value = (status or "active").strip().lower()
    return value if value in {"active", "pending", "disabled", "forgotten", "expired", "conflicted"} else "active"


def _pending_structured_memory_key(
    user_id: str,
    conversation_id: str | None,
    text: str,
    key: str,
    value: str,
) -> str:
    candidate_id = uuid5(NAMESPACE_URL, f"memory:pending:{user_id}:{conversation_id}:{text}:{key}:{value}")
    return f"pending:{candidate_id}:{key}"


def _select_structured_memories(items: list[StructuredMemory], question: str) -> list[StructuredMemory]:
    active = sorted(
        [
            item for item in items
            if item.status == "active"
            and (item.expires_at is None or item.expires_at > time())
            and not schema_path_for_memory(item.key, item.value).startswith("memory_control.")
        ],
        key=lambda item: item.updated_at,
        reverse=True,
    )
    if not question.strip():
        return active[:settings.memory_recall_limit]

    relevant = [
        item for item in active
        if item.key in question or item.value in question
    ]
    return (relevant or active)[:settings.memory_recall_limit]


def _qdrant_vector_size(collection_info: dict) -> int | None:
    vectors = (collection_info.get("config") or {}).get("params", {}).get("vectors")
    if isinstance(vectors, dict) and "size" in vectors:
        return int(vectors["size"])
    if isinstance(vectors, dict):
        for value in vectors.values():
            if isinstance(value, dict) and "size" in value:
                return int(value["size"])
    return None


def _conversation_key(user_id: str, conversation_id: str | None) -> str:
    return f"{user_id}:{conversation_id or 'default'}"


def _short_term_key(key: str) -> str:
    return f"memory:short:{key}"


def _compression_trigger_limit() -> int:
    return max(settings.memory_compression_trigger_limit, settings.memory_short_term_limit)


def _short_term_buffer_limit() -> int:
    return max(_compression_trigger_limit() + 2, settings.memory_short_term_limit)
