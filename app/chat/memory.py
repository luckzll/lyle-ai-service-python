import logging
import re
from time import perf_counter

from app.core.config import settings
from app.core.runtime_config import temporary_ai_config
from app.memory.store import extract_structured_memory, remember_interaction
from app.usage.context import ModelCallContext, set_model_call_context

logger = logging.getLogger(__name__)


def write_memory_in_background(
    user_id: str,
    conversation_id: str | None,
    question: str,
    answer: str,
    ai_config: dict[str, str] | None = None,
    structured_candidates_prepared: bool = False,
    usage_context: ModelCallContext | None = None,
    source_message_id: str | None = None,
) -> None:
    """在 HTTP 响应返回后执行记忆写入（结构化抽取 / 摘要压缩 / 向量写入），不阻塞用户。"""
    started = perf_counter()
    try:
        if usage_context is not None:
            set_model_call_context(usage_context)
        with temporary_ai_config(ai_config):
            write_result = remember_interaction(
                user_id,
                conversation_id,
                question,
                answer,
                extract_candidates=not structured_candidates_prepared,
                source_message_id=source_message_id,
            )
        logger.info(
            "Background memory write done. user_id=%s conversation_id=%s elapsed=%.3fs candidate_memories=%s",
            user_id,
            conversation_id,
            perf_counter() - started,
            len(write_result.get("candidateMemories") or []),
        )
    except Exception:
        logger.exception(
            "Background memory write failed. user_id=%s conversation_id=%s",
            user_id,
            conversation_id,
        )


def prepare_candidate_memories_for_response(
    user_id: str,
    conversation_id: str | None,
    question: str,
    ai_config: dict[str, str] | None,
    source_message_id: str | None = None,
) -> list[dict[str, object]]:
    """Persist pending structured candidates before response metadata is emitted.

    The remaining interaction write (turn buffer, compression and vector memory) stays
    in the response background task. Pending candidates must be synchronous because a
    completed HTTP/SSE response cannot be amended afterwards.
    """
    try:
        with temporary_ai_config(ai_config):
            if looks_like_explicit_memory_statement(question):
                candidates = extract_structured_memory(
                    user_id,
                    conversation_id,
                    question,
                    extraction_mode="rule",
                    source_message_id=source_message_id,
                )
                # Deterministic rules are the reliable first line. The model remains a
                # fallback for explicit facts that are outside the known rule schema.
                if not candidates:
                    candidates = extract_structured_memory(
                        user_id,
                        conversation_id,
                        question,
                        extraction_mode="llm",
                        source_message_id=source_message_id,
                    )
            else:
                candidates = extract_structured_memory(
                    user_id,
                    conversation_id,
                    question,
                    source_message_id=source_message_id,
                )
        logger.info(
            "Candidate memories prepared for response. user_id=%s conversation_id=%s count=%s",
            user_id,
            conversation_id,
            len(candidates),
        )
        return candidates
    except Exception:
        logger.exception(
            "Candidate memory preparation failed. user_id=%s conversation_id=%s",
            user_id,
            conversation_id,
        )
        return []


def guard_unconfirmed_memory_claim(
    question: str,
    answer: str,
    candidate_memories: list[dict[str, object]],
) -> str:
    if not looks_like_explicit_memory_statement(question):
        return answer

    claims_saved = _answer_claims_memory_saved(answer)
    if candidate_memories:
        values = [str(item.get("value") or "").strip() for item in candidate_memories]
        summary = "、".join(value for value in values if value)[:120]
        notice = "我已整理成待确认记忆"
        if summary:
            notice += f"：{summary}"
        notice += "。请在下方确认、修改或忽略；确认后才会写入长期记忆。"
        if claims_saved or len(answer.strip()) <= 80:
            return notice
        if "待确认记忆" not in answer:
            return f"{answer.rstrip()}\n\n{notice}"
        return answer

    if claims_saved:
        return "我还没有生成可确认的记忆，因此这次不会写入长期记忆。请换一种更明确的表达后重试。"
    return answer


def looks_like_explicit_memory_statement(question: str) -> bool:
    compact = re.sub(r"\s+", "", question or "")
    return any(marker in compact for marker in [
        "请记住", "帮我记住", "记一下", "记下来", "以后记得",
        "我不喜欢", "我讨厌", "我不爱", "我喜欢", "我现在是",
        "我叫", "我的职业是", "我的工作是", "我的偏好是",
    ])


def _answer_claims_memory_saved(answer: str) -> bool:
    compact = re.sub(r"\s+", "", answer or "")
    return any(marker in compact for marker in [
        "已记住", "已经记住", "我记住了", "记住了",
        "已记下", "已经记下", "我记下了", "已记录下来",
        "已写入记忆", "已保存到记忆", "已存入长期记忆",
    ])


def memory_usage_payload(memory: dict[str, object], *, included: bool) -> dict[str, object]:
    if not settings.memory_usage_explanation_enabled or not included:
        return {
            "usedMemories": [],
            "memoryExclusions": {"conflicted": 0, "sensitive": 0, "governed": 0},
        }
    profile_context = memory.get("profile_context") if isinstance(memory.get("profile_context"), dict) else {}
    used = profile_context.get("usedMemories") if isinstance(profile_context.get("usedMemories"), list) else []
    exclusions = (
        profile_context.get("memoryExclusions")
        if isinstance(profile_context.get("memoryExclusions"), dict)
        else {"conflicted": 0, "sensitive": 0, "governed": 0}
    )
    # This payload is built from the same selected profile list that formats the
    # prompt context; the answer model is never asked to reconstruct it.
    return {"usedMemories": used, "memoryExclusions": exclusions}
