from __future__ import annotations

import time
import uuid

from src.openai_api.schemas import (
    ChatCompletionChoice,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
)


def wrap_response(request: ChatCompletionRequest, content: str) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-" + uuid.uuid4().hex[:24],
        created=int(time.time()),
        model=request.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
    )


def _chunk_envelope(request: ChatCompletionRequest, completion_id: str,
                    delta: dict, finish_reason: str | None = None,
                    index: int = 0) -> dict:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": request.model,
        "choices": [
            {"index": index, "delta": delta, "finish_reason": finish_reason}
        ],
    }


def stream_role_chunk(request: ChatCompletionRequest, completion_id: str,
                      index: int = 0) -> dict:
    """Первый чанк потока: только role, без content."""
    return _chunk_envelope(request, completion_id, {"role": "assistant"}, index=index)


def stream_content_chunk(request: ChatCompletionRequest, delta_text: str,
                         completion_id: str, index: int = 0) -> dict:
    """Чанк с фрагментом текста, role не дублируется."""
    return _chunk_envelope(request, completion_id, {"content": delta_text}, index=index)


def stream_done(request: ChatCompletionRequest, completion_id: str,
                index: int = 0) -> dict:
    """Терминатор потока: пустая delta, finish_reason='stop'."""
    return _chunk_envelope(request, completion_id, {}, finish_reason="stop", index=index)
