import logging
import re
import uuid
from collections.abc import Iterator
from time import perf_counter

from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from app.chat.attachments import message_with_image_attachments
from app.chat.memory import (
    guard_unconfirmed_memory_claim,
    prepare_candidate_memories_for_response,
    write_memory_in_background,
)
from app.chat.stream_events import friendly_stream_error, sse
from app.chat.tools import run_observed_tool, start_tool_call
from app.core.config import settings
from app.core.runtime_config import temporary_ai_config
from app.schemas.chat import ChatRequest
from app.security.chat_debug import build_safe_chat_debug
from app.tools.image_tool import (
    analyze_image_from_question,
    build_image_batch_result,
    build_image_batch_spec,
    extract_image_refs,
    iter_image_batch_results,
)
from app.tools.tool_audit import audit_tool_call
from app.tools.tool_registry import select_tools
from app.usage.context import (
    ModelCallContext,
    current_model_call_context,
    set_model_call_context,
    usage_totals,
)

logger = logging.getLogger(__name__)

IMAGE_MARKDOWN_RE = re.compile(r"!\[[^\]]*]\([^)\s]+(?:\s+\"[^\"]*\")?\)")
IMAGE_ARTIFACT_TOOLS = {"image_generate", "image_edit"}


def append_tool_artifacts(answer: str, tool_results: list[dict[str, object]]) -> str:
    artifacts: list[str] = []
    for item in tool_results:
        if item.get("tool") not in IMAGE_ARTIFACT_TOOLS or not item.get("ok"):
            continue
        content = str(item.get("content") or "")
        for match in IMAGE_MARKDOWN_RE.findall(content):
            if match not in artifacts:
                artifacts.append(match)
    if not artifacts:
        return answer

    cleaned = IMAGE_MARKDOWN_RE.sub("", answer).rstrip()
    suffix = "\n\n" + "\n\n".join(artifacts)
    return f"{cleaned}{suffix}"


def image_generate_answer(question: str, tool_results: list[dict[str, object]]) -> str | None:
    edit_results = [item for item in tool_results if item.get("tool") == "image_edit"]
    if edit_results:
        for item in edit_results:
            content = str(item.get("content") or "").strip()
            if item.get("ok") and IMAGE_MARKDOWN_RE.search(content):
                return content
        return "\n\n".join(
            str(item.get("content") or "图片编辑失败，请查看工具调试信息。").strip()
            for item in edit_results
        ).strip() or "图片编辑失败，请查看工具调试信息。"

    image_results = [item for item in tool_results if item.get("tool") in IMAGE_ARTIFACT_TOOLS]
    if image_results:
        for item in image_results:
            content = str(item.get("content") or "").strip()
            if item.get("ok") and IMAGE_MARKDOWN_RE.search(content):
                return content
        return "\n\n".join(
            str(item.get("content") or "图片生成失败，请查看工具调试信息。").strip()
            for item in image_results
        ).strip() or "图片生成失败，请查看工具调试信息。"

    selected_tools = select_tools(question)
    if "image_generate" in selected_tools or "image_edit" in selected_tools:
        return "图片工具没有执行成功，所以我不会伪造图片链接。请查看 Agent Trace 里的 tool_agent 是否被跳过，或确认图片工具已启用。"
    return None


def strip_unbacked_image_markdown(answer: str, tool_results: list[dict[str, object]]) -> str:
    has_image_tool_success = any(
        item.get("tool") in IMAGE_ARTIFACT_TOOLS and item.get("ok")
        for item in tool_results
    )
    if has_image_tool_success:
        return answer
    return IMAGE_MARKDOWN_RE.sub("", answer).strip()


def stream_image_tool(message: str) -> str | None:
    selected = select_tools(message)
    if "image_edit" in selected:
        return "image_edit"
    if "image_generate" in selected:
        return "image_edit" if extract_image_refs(message) else "image_generate"
    if "image_analyze" in selected:
        return "image_analyze"
    return None


def image_chat_stream(
    request: ChatRequest,
    tool_name: str,
    attachment_context: str = "",
    attachment_results: list[dict[str, object]] | None = None,
    *,
    usage_context: ModelCallContext,
) -> StreamingResponse:
    turn_id = request.turn_id or uuid.uuid4().hex
    image_message = "\n\n".join(
        item for item in [message_with_image_attachments(request), attachment_context] if item
    )
    attachment_tool_results = [
        {"tool": "chat_attachment_parse", **item}
        for item in (attachment_results or [])
    ]
    final_answer_holder: dict[str, str] = {}

    def generate():
        started = perf_counter()
        image_call = None
        yield sse("turn.status", {
            "turnId": turn_id,
            "phase": "THINKING",
            "message": "正在理解图片需求…",
        })
        try:
            with temporary_ai_config(request.ai_config):
                candidate_memories = prepare_candidate_memories_for_response(
                    request.user_id, request.conversation_id, request.message,
                    request.ai_config, request.source_message_id,
                )
                memory_notice = guard_unconfirmed_memory_claim(request.message, "", candidate_memories)
                if tool_name == "image_analyze":
                    refs = extract_image_refs(image_message)
                    yield sse("turn.status", {
                        "turnId": turn_id,
                        "phase": "ANALYZING",
                        "message": f"正在分析 {len(refs)} 张图片…",
                    })
                    result = run_observed_tool(tool_name, lambda: analyze_image_from_question(image_message))
                    answer = strip_unbacked_image_markdown(
                        str(result.get("content") or "图片分析没有返回结果。"), []
                    ) or "图片分析没有返回可用的文字结果，请重试。"
                    if memory_notice:
                        answer += f"\n\n{memory_notice}"
                    result = {**result, "content": answer}
                    elapsed_ms = int((perf_counter() - started) * 1000)
                    tool_result = {"tool": tool_name, **result, "elapsedMs": elapsed_ms}
                    audit_tool_call(
                        tool_name=tool_name,
                        user_id=request.user_id,
                        conversation_id=request.conversation_id,
                        question=request.message,
                        ok=bool(result.get("ok")),
                        content=answer,
                        elapsed_ms=elapsed_ms,
                    )
                    yield sse("delta", {"text": answer})
                    image_trace = [{
                            "agent": "tool_agent",
                            "tool": tool_name,
                            "imageCount": len(refs),
                            "streaming": True,
                    }]
                    yield sse("meta", {**build_safe_chat_debug(
                        knowledge_base_ids=request.knowledge_base_ids,
                        contexts=[],
                        agent_trace=image_trace,
                        tool_results=[*attachment_tool_results, tool_result],
                        review={"approved": bool(result.get("ok")), "reason": "image analysis"},
                        usage=_image_usage_payload(usage_context),
                        used_memories=[],
                        memory_exclusions={},
                    ), "candidateMemories": candidate_memories, "memoryExplanationVersion": "v1"})
                    final_answer_holder["answer"] = answer
                    yield sse("turn.status", {
                        "turnId": turn_id,
                        "phase": "COMPLETED" if result.get("ok") else "FAILED",
                        "message": "图片分析完成" if result.get("ok") else "图片分析失败",
                    })
                    yield sse("done", {"turnId": turn_id})
                    return

                mode = "edit" if tool_name == "image_edit" else "generate"
                spec = build_image_batch_spec(image_message, mode)
                batch_id = str(spec["batchId"])
                count = int(spec["count"])
                concurrency = max(1, min(count, int(settings.image_batch_concurrency), 32))
                yield sse("turn.status", {
                    "turnId": turn_id,
                    "phase": "GENERATING",
                    "message": f"正在生成 {count} 张图片…",
                })
                yield sse("image.batch.started", {
                    "turnId": turn_id,
                    "batchId": batch_id,
                    "count": count,
                    "mode": mode,
                    "concurrency": concurrency,
                    "referenceCount": len(spec.get("referenceImageRefs") or []),
                    "items": [
                        {
                            "index": index,
                            "status": "RUNNING" if index < concurrency else "QUEUED",
                        }
                        for index in range(count)
                    ],
                })
                items: list[dict[str, object]] = []
                completed_count = 0
                image_call = start_tool_call(tool_name)
                for item in iter_image_batch_results(spec):
                    items.append(item)
                    index = int(item.get("index") or 0)
                    if item.get("status") == "COMPLETED":
                        completed_count += 1
                        yield sse("image.item.completed", {
                            "turnId": turn_id,
                            "batchId": batch_id,
                            **item,
                            "completedCount": completed_count,
                            "count": count,
                        })
                    else:
                        yield sse("image.item.failed", {
                            "turnId": turn_id,
                            "batchId": batch_id,
                            **item,
                            "completedCount": completed_count,
                            "count": count,
                        })
                    yield sse("turn.status", {
                        "turnId": turn_id,
                        "phase": "GENERATING",
                        "message": f"已完成 {completed_count} / {count} 张图片",
                    })

                result = build_image_batch_result(spec, items)
                image_call.finish(result)
                answer = str(result.get("content") or "图片生成没有返回结果。")
                if memory_notice:
                    answer += f"\n\n{memory_notice}"
                elapsed_ms = int((perf_counter() - started) * 1000)
                tool_result = {"tool": tool_name, **result, "elapsedMs": elapsed_ms}
                audit_tool_call(
                    tool_name=tool_name,
                    user_id=request.user_id,
                    conversation_id=request.conversation_id,
                    question=request.message,
                    ok=bool(result.get("ok")),
                    content=answer,
                    elapsed_ms=elapsed_ms,
                )
                final_answer_holder["answer"] = answer
                yield sse("image.batch.completed", {
                    "turnId": turn_id,
                    "batchId": batch_id,
                    "status": result.get("batchStatus"),
                    "count": count,
                    "completedCount": result.get("completedCount", 0),
                    "failedCount": result.get("failedCount", 0),
                })
                yield sse("turn.status", {
                    "turnId": turn_id,
                    "phase": "RESPONDING",
                    "message": "正在整理生成结果…",
                })
                yield sse("delta", {"text": answer})
                image_trace = [{
                        "agent": "tool_agent",
                        "tool": tool_name,
                        "batchId": batch_id,
                        "requestedCount": count,
                        "completedCount": result.get("completedCount", 0),
                        "elapsedMillis": elapsed_ms,
                        "streaming": True,
                }]
                yield sse("meta", {**build_safe_chat_debug(
                    knowledge_base_ids=request.knowledge_base_ids,
                    contexts=[],
                    agent_trace=image_trace,
                    tool_results=[*attachment_tool_results, tool_result],
                    review={
                        "approved": bool(result.get("ok")),
                        "reason": str(result.get("batchStatus") or "image batch"),
                    },
                    usage=_image_usage_payload(usage_context),
                    used_memories=[],
                    memory_exclusions={},
                ), "candidateMemories": candidate_memories, "memoryExplanationVersion": "v1"})
                yield sse("turn.status", {
                    "turnId": turn_id,
                    "phase": "COMPLETED" if result.get("ok") else "FAILED",
                    "message": (
                        f"已完成 {result.get('completedCount', 0)} 张图片"
                        if result.get("ok")
                        else "图片生成失败"
                    ),
                })
                yield sse("done", {"turnId": turn_id})
        except (GeneratorExit, BrokenPipeError, ConnectionResetError):
            if image_call is not None:
                image_call.finish_status("interrupted")
            logger.info(
                "Streaming image batch cancelled. user_id=%s conversation_id=%s turn_id=%s",
                request.user_id,
                request.conversation_id,
                turn_id,
            )
            raise
        except Exception as exc:
            if image_call is not None:
                image_call.finish_status("failed")
            audit_tool_call(
                tool_name=tool_name,
                user_id=request.user_id,
                conversation_id=request.conversation_id,
                question=request.message,
                ok=False,
                content=friendly_stream_error(exc),
                elapsed_ms=int((perf_counter() - started) * 1000),
            )
            logger.exception(
                "Streaming image batch failed. user_id=%s conversation_id=%s turn_id=%s",
                request.user_id,
                request.conversation_id,
                turn_id,
            )
            yield sse("turn.status", {
                "turnId": turn_id,
                "phase": "FAILED",
                "message": friendly_stream_error(exc),
            })
            # A handled failure is a complete SSE exchange, not a dropped
            # connection. Persist the explanation and keep the FAILED phase.
            yield sse("delta", {"text": friendly_stream_error(exc)})
            yield sse("error", {"message": friendly_stream_error(exc), "turnId": turn_id})
            yield sse("done", {"turnId": turn_id})

    def write_memory_after_stream() -> None:
        answer = final_answer_holder.get("answer")
        if answer:
            write_memory_in_background(
                request.user_id,
                request.conversation_id,
                request.message,
                answer,
                request.ai_config,
                True,
                usage_context,
                request.source_message_id,
            )

    return StreamingResponse(
        _image_stream_with_usage_context(generate(), usage_context),
        media_type="text/event-stream; charset=utf-8",
        background=BackgroundTask(write_memory_after_stream),
    )


def _image_stream_with_usage_context(
    chunks: Iterator[str],
    usage_context: ModelCallContext,
) -> Iterator[str]:
    """Rebind usage before every sync-generator resume.

    Starlette can call each ``next()`` in a fresh worker context. A one-time
    binding at generator start is therefore lost after the first SSE yield.
    Rebinding around every resume also lets image batch workers copy the same
    request ledger into their own threads.
    """
    iterator = iter(chunks)
    while True:
        previous_context = current_model_call_context()
        set_model_call_context(usage_context)
        try:
            chunk = next(iterator)
        except StopIteration:
            return
        finally:
            set_model_call_context(previous_context)
        yield chunk


def _image_usage_payload(usage_context: ModelCallContext) -> dict[str, object]:
    totals = usage_totals(usage_context)
    return {
        "promptTokens": int(totals["prompt_tokens"]),
        "completionTokens": int(totals["completion_tokens"]),
        "callCount": int(totals["call_count"]),
        "estimatedCostMicros": int(totals["estimated_cost_micros"]),
        "measurementSource": str(totals["measurement_source"]),
    }
