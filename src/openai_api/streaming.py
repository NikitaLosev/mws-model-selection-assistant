from __future__ import annotations

import json
import uuid
from typing import AsyncIterator

from src.openai_api.adapter import (
    stream_content_chunk,
    stream_done,
    stream_role_chunk,
)
from src.openai_api.schemas import ChatCompletionRequest


def _sse(payload: dict) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


async def build_sse_stream(
    request: ChatCompletionRequest,
    chunks: AsyncIterator[str],
) -> AsyncIterator[bytes]:
    """SSE-поток в формате OpenAI Chat Completions.

    Сначала чанк с role, затем чанки с content, в конце чанк-терминатор
    с finish_reason=stop и литерал data: [DONE].
    """
    completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]

    yield _sse(stream_role_chunk(request, completion_id=completion_id))

    async for text in chunks:
        if not text:
            continue
        yield _sse(stream_content_chunk(request, text, completion_id=completion_id))

    yield _sse(stream_done(request, completion_id=completion_id))
    yield b"data: [DONE]\n\n"
