from __future__ import annotations

import json
import pathlib
import threading
import time
import urllib.request

import pytest

from src.config import AppConfig
from src.mws.fetcher import FetchResult
from src.openai_api.schemas import ChatCompletionRequest
from src.server import build_server
from src.services.conversation_service import ConversationService

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def _fixture_service() -> ConversationService:
    config = AppConfig(
        host="127.0.0.1", port=0,
        mws_models_url="fixture://mws_models.html",
        mws_pricing_url="fixture://mws_pricing.html",
        mws_quotas_url="fixture://mws_quotas.html",
        google_api_key=None,
        log_level="WARNING",
    )
    service = ConversationService(config)

    def fake_fetch(url: str) -> FetchResult:
        mapping = {
            config.mws_models_url: "mws_models.html",
            config.mws_pricing_url: "mws_pricing.html",
            config.mws_quotas_url: "mws_quotas.html",
        }
        fname = mapping[url]
        cached = service.bundle.toolbox.fetcher._cache.get(url)
        text = (FIXTURES / fname).read_text(encoding="utf-8")
        if cached is None:
            service.bundle.toolbox.fetcher._cache.set(url, text)
            service.bundle.toolbox.fetcher._network_calls += 1
            return FetchResult(url=url, text=text, from_cache=False)
        return FetchResult(url=url, text=text, from_cache=True)

    service.bundle.toolbox.fetcher.fetch = fake_fetch  # type: ignore[assignment]
    return service


def test_chat_completion_returns_four_sections() -> None:
    service = _fixture_service()
    request = ChatCompletionRequest.model_validate({
        "model": "mws-assistant",
        "messages": [
            {"role": "user", "content": "Нужно суммаризировать примерно 500000 запросов в месяц, по 800 входящих и 300 исходящих токенов. Бюджет 50000 ₽, качество высокое."},
        ],
        "user": "smoke-1",
    })
    import asyncio
    text, metrics = asyncio.run(service.handle_chat(request))
    assert "## Входные данные" in text
    assert "## Рекомендованные модели" in text
    assert "## Расчеты" in text
    assert "## Пояснения / ограничения" in text
    assert metrics["latency_ms"] >= 0


def test_chat_completion_multiturn_session_state_persists() -> None:
    service = _fixture_service()
    first = ChatCompletionRequest.model_validate({
        "model": "mws-assistant",
        "messages": [
            {"role": "user", "content": "Нужно эмбеддинги для поиска. Трафик 1 млн запросов, по 400 токенов."},
        ],
        "user": "smoke-2",
    })
    import asyncio
    text1, _ = asyncio.run(service.handle_chat(first))
    # Сценарий с эмбеддингами.
    assert "## Рекомендованные модели" in text1

    follow_up = ChatCompletionRequest.model_validate({
        "model": "mws-assistant",
        "messages": [
            {"role": "user", "content": "Нужно эмбеддинги для поиска. Трафик 1 млн запросов, по 400 токенов."},
            {"role": "assistant", "content": text1},
            {"role": "user", "content": "Бюджет 2000 ₽. Покажи оптимальный вариант."},
        ],
        "user": "smoke-2",
    })
    text2, _ = asyncio.run(service.handle_chat(follow_up))
    assert "## Входные данные" in text2
    # На втором ходе флаг эмбеддингов сохраняется в session.state.
    assert "embedding" in text2.lower() or "эмбеддин" in text2.lower()


def test_chat_completion_explicit_budget_override_wins_on_second_turn() -> None:
    """Если пользователь говорит "теперь бюджет 50000 ₽" во втором сообщении,
    это значение должно заменить старые 10 000 ₽: session.state не должен
    удерживать предыдущее значение."""
    import asyncio
    service = _fixture_service()
    first = ChatCompletionRequest.model_validate({
        "model": "mws-assistant",
        "messages": [
            {"role": "user", "content": "Нужно 100000 запросов в месяц, бюджет 10000 ₽, суммаризация"},
        ],
        "user": "override-demo",
    })
    text1, _ = asyncio.run(service.handle_chat(first))
    assert "## Входные данные" in text1
    assert "10000" in text1 or "10 000" in text1

    follow_up = ChatCompletionRequest.model_validate({
        "model": "mws-assistant",
        "messages": [
            {"role": "user", "content": "Нужно 100000 запросов в месяц, бюджет 10000 ₽, суммаризация"},
            {"role": "assistant", "content": text1},
            {"role": "user", "content": "Теперь бюджет 50000 ₽"},
        ],
        "user": "override-demo",
    })
    text2, _ = asyncio.run(service.handle_chat(follow_up))
    assert "## Входные данные" in text2
    assert "50000" in text2 or "50 000" in text2, \
        "explicit new budget from the latest user message must show up in the report"


def test_chat_completion_stateless_messages_history() -> None:
    """messages[] это авторитетный контекст: свежий сервис должен
    восстановить сценарий из всей истории user-сообщений, даже если
    session.state пуст (рестарт сервера, первый запрос от пользователя)."""
    import asyncio

    # Свежий сервис: хранилище сессий пусто.
    service = _fixture_service()
    request = ChatCompletionRequest.model_validate({
        "model": "mws-assistant",
        "messages": [
            {"role": "user", "content": "Нужны эмбеддинги для поиска, 1 млн запросов, 400 токенов"},
            {"role": "assistant", "content": "## Входные данные\n- Сценарий: embedding\n## Рекомендованные модели\n..."},
            {"role": "user", "content": "Бюджет 2000 ₽"},
        ],
        "user": "stateless-1",
    })
    text, _ = asyncio.run(service.handle_chat(request))
    # Намерение про эмбеддинги в первом user-сообщении, бюджет в последнем.
    # Оба должны попасть в сценарий, несмотря на ответ ассистента между ними
    # (который не должен парситься как пользовательские требования).
    low = text.lower()
    assert "## Входные данные" in text
    assert "## Рекомендованные модели" in text
    assert "embedding" in low or "эмбеддин" in low
    # Бюджет из последнего user-сообщения должен попасть в отчёт.
    assert "2000" in text or "2 000" in text


def test_sse_stream_shape_matches_openai() -> None:
    """SSE-поток должен начинаться с delta только с role, далее идти чанки
    только с content, заканчиваться чанком с пустой delta и
    finish_reason='stop', после чего шлётся литерал ``data: [DONE]``.
    """
    import asyncio

    service = _fixture_service()
    request = ChatCompletionRequest.model_validate({
        "model": "mws-assistant",
        "messages": [
            {"role": "user", "content": "Чат-бот, 10к запросов/мес, бюджет 5000 ₽"},
        ],
        "user": "sse-smoke",
        "stream": True,
    })

    from src.openai_api.streaming import build_sse_stream

    async def collect() -> list[bytes]:
        out: list[bytes] = []
        chunks = service.stream_chat(request)
        async for piece in build_sse_stream(request, chunks):
            out.append(piece)
        return out

    pieces = asyncio.run(collect())
    assert pieces, "stream must emit at least one chunk"
    # Терминатор потока.
    assert pieces[-1] == b"data: [DONE]\n\n"

    # Парсим все data: {...} конверты, кроме строки [DONE].
    events: list[dict] = []
    for raw in pieces[:-1]:
        line = raw.decode("utf-8").strip()
        assert line.startswith("data: "), line
        payload = line[len("data: "):]
        events.append(json.loads(payload))

    assert len(events) >= 3  # role-чанк + >=1 content-чанк + терминатор

    # (1) первый чанк только с role.
    first_delta = events[0]["choices"][0]["delta"]
    assert first_delta == {"role": "assistant"}, first_delta
    assert events[0]["choices"][0]["finish_reason"] is None
    assert events[0]["object"] == "chat.completion.chunk"

    # (2) средние чанки несут только content.
    for ev in events[1:-1]:
        d = ev["choices"][0]["delta"]
        assert set(d.keys()) == {"content"}, d
        assert isinstance(d["content"], str) and d["content"]
        assert ev["choices"][0]["finish_reason"] is None

    # (3) терминатор: пустая delta и finish_reason='stop'.
    last = events[-1]
    assert last["choices"][0]["delta"] == {}
    assert last["choices"][0]["finish_reason"] == "stop"


def test_http_server_endpoint_smoke() -> None:
    service = _fixture_service()
    server, _ = build_server(config=service._config, service=service)
    host, port = server.server_address[0], server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://{host}:{port}/v1/chat/completions"
        payload = {
            "model": "mws-assistant",
            "messages": [{"role": "user", "content": "Чат-бот, 10000 запросов/мес, бюджет 5000 ₽"}],
            "user": "http-smoke",
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
            assert resp.status == 200
        data = json.loads(body)
        assert data["object"] == "chat.completion"
        assert data["choices"][0]["message"]["role"] == "assistant"
        content = data["choices"][0]["message"]["content"]
        for section in ("## Входные данные", "## Рекомендованные модели", "## Расчеты", "## Пояснения / ограничения"):
            assert section in content, f"missing section: {section}"

        # /health
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=5) as resp:
            assert resp.status == 200
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)
