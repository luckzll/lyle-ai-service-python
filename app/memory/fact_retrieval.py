"""Hybrid retrieval of current, user-scoped facts."""
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
import logging
from math import log
import re
import unicodedata

from app.core.config import settings
from app.memory import fact_store
from app.memory.evidence_store import list_profile_evidence
from app.memory.fact_index import indexable, search_fact_index

logger = logging.getLogger(__name__)
_STOP_TERMS = set("我们 你们 我的 你的 这个 那个 什么 怎么 如何 一下 之前 上次 可以 方案 准备 一些".split())
_WORDS = re.compile(r"[a-z0-9]+(?:[._+#-][a-z0-9]+)*[+#]*|[\u3400-\u9fff]+")
_FOOD_ACTION = re.compile(r"(?:推荐|安排|点|订|想|要|今晚|今天).{0,12}(?:餐|菜|吃|外卖)|吃什么|吃点", re.I)
_SCHEDULE_ACTION = re.compile(r"安排|预约|帮我约|替我约|约个|约一下|定个时间|提醒我|schedule|book a meeting", re.I)
_SCHEDULE_TARGET = re.compile(r"会议|见面|通话|日程|时间|时段|meeting|appointment|call", re.I)


@dataclass
class FactRecall:
    profiles: list[dict]
    constraints: list[str]
    vector_available: bool
    candidates: list[dict]


def action_paths(question: str) -> list[str]:
    paths = []
    if _FOOD_ACTION.search(question):
        paths.append("preferences.food.restrictions")
    if _SCHEDULE_ACTION.search(question) and _SCHEDULE_TARGET.search(question):
        paths.extend(("schedule.timezone", "schedule.availability", "schedule.quiet_hours"))
    return paths


def _terms(text: str) -> set[str]:
    terms = set()
    for word in _WORDS.findall(unicodedata.normalize("NFKC", text).casefold()):
        if "\u3400" <= word[0] <= "\u9fff":
            terms.update(word[i:i + 2] for i in range(len(word) - 1))
        elif len(word) >= 2:
            terms.add(word)
    return terms - _STOP_TERMS


def _keyword_ranks(query: str, facts: dict[str, dict], limit: int) -> dict[str, int]:
    query_terms = _terms(query)
    if not query_terms:
        return {}
    matches = {key: _terms(fact["value"]) for key, fact in facts.items()}
    freq = Counter(term for terms in matches.values() for term in terms & query_terms)
    scores = {}
    for fact_id, terms in matches.items():
        overlap = terms & query_terms
        if not overlap or (len(overlap) == 1 and len(terms) >= 6
                           and not next(iter(overlap)).isascii()):
            continue
        scores[fact_id] = sum(log(1 + len(matches) / freq[term]) for term in overlap) / max(1, len(terms)) ** 0.35
    ranked = sorted(scores, key=lambda key: (-scores[key], key))[:limit]
    return {fact_id: rank for rank, fact_id in enumerate(ranked, start=1)}


def select_fact_profiles(
    user_id: str, question: str, *, search_query: str, paths: list[str] | None, hints: list[str],
    fixed_paths: list[str], is_blocked: Callable[[str], bool], probe: bool = False,
) -> FactRecall:
    limit = min(3, settings.memory_recall_limit) if probe else settings.memory_recall_limit
    vectors = []
    vector_available = False
    current_facts = fact_store.list_facts(user_id)
    if paths != [] and settings.postgres_enabled and settings.qdrant_enabled and any(
        indexable(fact) and (paths is None or fact["schemaPath"] in paths) for fact in current_facts
    ):
        try:
            hits = search_fact_index(user_id, search_query, max(limit * 6, 24), paths)
            vector_available = hits is not None
            vectors = hits or []
        except Exception as error:
            # A remote embedding or Qdrant failure must not interrupt chat.
            logger.warning("Memory fact vector query unavailable (%s)", type(error).__name__)
        current_facts = fact_store.list_facts(user_id)

    # Read the current facts after remote retrieval. The index is never an authority
    # on ownership, revision, status, or the text supplied to the answer model.
    profiles = {profile["schemaPath"]: profile for profile in fact_store.project_profiles(
        user_id, status="active", limit=500, facts=current_facts,
    )}
    allowed = set(paths) if paths is not None else set(profiles)
    facts = {fact["factId"]: fact for fact in current_facts
             if fact["schemaPath"] in profiles and fact["schemaPath"] in allowed
             and indexable(fact) and not is_blocked(fact["value"])}
    keyword_ranks = _keyword_ranks(f"{question}\n{search_query}", facts, max(limit * 4, 12))
    vector_ranks = {}
    for point in vectors:
        if not isinstance(point, dict) or not isinstance(point.get("payload"), dict):
            continue
        fact_id = str(point.get("id") or "")
        payload = point["payload"]
        score = point.get("score")
        fact = facts.get(fact_id)
        if (fact and payload.get("user_id") == user_id and payload.get("schema_path") == fact["schemaPath"]
                and payload.get("revision") == fact["revision"]
                and isinstance(score, (int, float)) and score >= settings.memory_fact_vector_min_score):
            vector_ranks.setdefault(fact_id, len(vector_ranks) + 1)

    hint_set = set(hints)
    scores = defaultdict(float)
    for ranks in (keyword_ranks, vector_ranks):
        for key, rank in ranks.items():
            scores[key] += 1 / (20 + rank)
    for key in scores:
        if facts[key]["schemaPath"] in hint_set:
            scores[key] *= 1.12
    ranked = sorted(scores, key=lambda key: (-scores[key], -float(facts[key]["confidence"]), key))
    # Direct constraints apply regardless of similarity. In keyword-only mode,
    # a recognized topic can still supply a bounded set of current facts.
    fixed = [key for key, fact in facts.items() if fact["schemaPath"] in fixed_paths]
    if not vector_available and not probe:
        fallback = [key for key, fact in facts.items()
                    if fact["schemaPath"] in hint_set and key not in scores]
        ranked.extend(sorted(fallback, key=lambda key: (-facts[key]["confidence"], key)))
    selected = [key for key in ranked if facts[key]["schemaPath"] not in fixed_paths][:limit]

    grouped = defaultdict(list)
    for key in [*fixed, *selected]:
        grouped[facts[key]["schemaPath"]].append(facts[key])
    result = []
    for path, items in grouped.items():
        text = "；".join(fact["value"] for fact in items)
        sources = set()
        evidence = list_profile_evidence(user_id, profiles[path]["id"], limit=32)
        for fact in items:
            matching_sources = {
                fragment.get("sourceRef") or f"fragment:{fragment['id']}"
                for link in evidence
                if (fragment := link.get("fragment")) and fragment.get("status") == "active"
                and link.get("relation") in {"support", "supplement", "duplicate", "manual", "correction"}
                and fact["value"] in str(fragment.get("normalizedText") or "")
            }
            sources.update(matching_sources or {fact["source"]})
        result.append({
            **profiles[path], "value": text, "summary": text, "sourceCount": len(sources),
            "confidence": min(fact["confidence"] for fact in items),
            "sourceIds": [f"fact:{fact['factId']}" for fact in items],
            "factIds": [fact["factId"] for fact in items],
            "factRevisions": {fact["factId"]: fact["revision"] for fact in items},
        })
    candidates = [
        {"factId": key, "revision": facts[key]["revision"], "keyword": key in keyword_ranks, "vector": key in vector_ranks}
        for key in ranked[:50] if key in scores
    ]
    return FactRecall(result, [path for path in fixed_paths if path in grouped], vector_available, candidates)
