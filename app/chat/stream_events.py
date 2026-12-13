import json

from app.streaming_text import IncrementalReviewBlocked
from app.usage.callbacks import UsageBudgetExceeded


def sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def friendly_stream_error(exc: Exception) -> str:
    if isinstance(exc, UsageBudgetExceeded):
        return str(exc)
    if isinstance(exc, IncrementalReviewBlocked):
        return str(exc)
    text = str(exc)
    lowered = text.lower()
    if getattr(exc, "status_code", None) == 403 or type(exc).__name__ == "PermissionDeniedError":
        return "当前所选模型的访问被模型服务拒绝（403），请切换其他模型后重试，或联系管理员检查模型访问权限。"
    if "timeout" in lowered or "timed out" in lowered:
        return "模型响应超时了，请稍后重试，或换一个更短的问题。"
    if "api key" in lowered or "unauthorized" in lowered or "401" in lowered:
        return "模型服务鉴权失败，请检查后端模型 API Key 配置。"
    if "rate" in lowered or "429" in lowered:
        return "模型服务当前限流了，请稍后再试。"
    if "network is unreachable" in lowered or "connection error" in lowered or "connecterror" in lowered:
        return "当前模型暂时无法连接，请切换到 Qwen 模型，或稍后重试。"
    return "模型服务暂时不可用，请稍后重试。"
