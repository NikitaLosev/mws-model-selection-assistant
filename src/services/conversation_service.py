from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from typing import AsyncIterator, Optional

from google.adk.sessions import Session
from google.genai import types as genai_types

from src.agent.app import AgentBundle, build_agent_bundle
from src.config import AppConfig
from src.domain.schemas import ChatCompletionRequest, ChatMessage

logger = logging.getLogger(__name__)


def _text_of(msg: ChatMessage) -> str:
    content = msg.content
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    # OpenAI-compatible формат для мультимодальных сообщений
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict):
            t = item.get("type")
            if t == "text" and item.get("text"):
                parts.append(str(item["text"]))
            elif t == "input_text" and item.get("text"):
                parts.append(str(item["text"]))
            elif t == "image_url":
                parts.append("[image]")
    return "\n".join(parts)


def _derive_session_id(request: ChatCompletionRequest) -> str:
    if request.user:
        return f"user-{hashlib.sha256(request.user.encode('utf-8')).hexdigest()[:16]}"
    payload = "||".join(f"{m.role}:{_text_of(m)[:512]}" for m in request.messages[:2])
    return "anon-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _collect_user_texts(messages: list[ChatMessage]) -> list[str]:
    """Возвращает тексты всех user-сообщений по порядку.

    Сообщения assistant и system пропускаются: цифры и названия моделей
    из прошлых ответов ассистента не должны попадать в сценарий.
    """
    out: list[str] = []
    for m in messages:
        if m.role != "user":
            continue
        text = _text_of(m).strip()
        if text:
            out.append(text)
    return out


def _join_user_history(messages: list[ChatMessage]) -> str:
    """Склеивает все user-сообщения в один промпт для экстрактора сценария.

    messages[] это авторитетный контекст: даже если session.state пуст
    (свежий процесс, нет user, рестарт сервера), сценарий восстанавливается
    из полной истории user-сообщений на каждом запросе.
    """
    texts = _collect_user_texts(messages)
    if not texts:
        for msg in reversed(messages):
            t = _text_of(msg).strip()
            if t:
                return t
        return ""
    if len(texts) == 1:
        return texts[0]
    labelled = [f"Сообщение пользователя #{i + 1}:\n{t}" for i, t in enumerate(texts)]
    return "\n\n".join(labelled)


class ConversationService:
    def __init__(self, config: AppConfig, bundle: Optional[AgentBundle] = None) -> None:
        self._config = config
        self._bundle = bundle or build_agent_bundle(config)
        self._sessions_lock = asyncio.Lock()

    @property
    def bundle(self) -> AgentBundle:
        return self._bundle

    async def _ensure_session(self, session_id: str, user_id: str) -> Session:
        svc = self._bundle.session_service
        session = await svc.get_session(
            app_name=self._bundle.app_name,
            user_id=user_id,
            session_id=session_id,
        )
        if session is None:
            session = await svc.create_session(
                app_name=self._bundle.app_name,
                user_id=user_id,
                session_id=session_id,
            )
        return session

    async def handle_chat(self, request: ChatCompletionRequest) -> tuple[str, dict]:
        started = time.perf_counter()
        session_id = _derive_session_id(request)
        user_id = request.user or "anon"
        await self._ensure_session(session_id, user_id)

        # messages[] авторитетен: собираем все user-сообщения. Assistant
        # сюда не попадает, чтобы цены и имена моделей из предыдущего
        # ответа не загрязняли разбор.
        aggregated_user_text = _join_user_history(request.messages)
        new_content = genai_types.Content(
            role="user",
            parts=[genai_types.Part(text=aggregated_user_text or "")],
        )

        metrics_before = self._bundle.toolbox.fetcher.network_calls
        collected_text = ""
        async for event in self._bundle.runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=new_content,
        ):
            author = event.author or ""
            if author.startswith("Report") and event.content and event.content.parts:
                for part in event.content.parts:
                    text = getattr(part, "text", None)
                    if text:
                        collected_text = text  # ReportAgent возвращает один итоговый текст

        if not collected_text:
            # fallback: забираем отчёт из состояния сессии
            sess = await self._bundle.session_service.get_session(
                app_name=self._bundle.app_name,
                user_id=user_id,
                session_id=session_id,
            )
            if sess is not None:
                collected_text = sess.state.get("final_report", "") or ""

        latency_ms = int((time.perf_counter() - started) * 1000)
        metrics_after = self._bundle.toolbox.fetcher.network_calls
        metrics = {
            "session_id": session_id,
            "user_id": user_id,
            "latency_ms": latency_ms,
            "network_calls_delta": metrics_after - metrics_before,
            "cache_hits": self._bundle.toolbox.fetcher._cache.hits,
        }
        logger.info("chat_completed", extra=metrics)
        return collected_text or "Не удалось собрать отчёт.", metrics

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        """Возвращает итоговый отчёт небольшими фрагментами для SSE."""
        text, _ = await self.handle_chat(request)
        chunk_size = 120
        for i in range(0, len(text), chunk_size):
            yield text[i : i + chunk_size]
