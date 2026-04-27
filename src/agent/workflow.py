from __future__ import annotations

import json
import logging
import re
from decimal import Decimal
from typing import Any, AsyncGenerator, Optional

from google.adk.agents import BaseAgent, InvocationContext, LlmAgent, SequentialAgent
from google.adk.events import Event, EventActions
from google.genai import types as genai_types

from src.agent.prompts import SCENARIO_EXTRACTOR_INSTRUCTION
from src.agent.tools import MwsDocsToolbox
from src.config import AppConfig
from src.domain.recommender import recommend
from src.domain.report_renderer import render_clarification, render_report
from src.domain.scenario import (
    extract_scenario_heuristically,
    missing_critical_fields,
)
from src.domain.schemas import (
    ModelInfo,
    PriceInfo,
    PricingMode,
    QuotaInfo,
    UserScenario,
)

logger = logging.getLogger(__name__)


def _latest_user_text(ctx: InvocationContext) -> str:
    content = getattr(ctx, "user_content", None)
    if content is not None:
        parts = getattr(content, "parts", None) or []
        text = "".join(p.text for p in parts if getattr(p, "text", None))
        if text:
            return text
    # Запасной путь: смотрим в события сессии, если ctx.user_content пуст.
    session = ctx.session
    for ev in reversed(list(session.events or [])):
        role = getattr(ev, "author", None) or (ev.content and ev.content.role)
        if role and str(role).lower() == "user" and ev.content:
            parts = ev.content.parts or []
            text = "".join(p.text for p in parts if getattr(p, "text", None))
            if text:
                return text
    return ""


def _event(agent_name: str, ctx: InvocationContext, *, text: Optional[str] = None,
           state_delta: Optional[dict[str, Any]] = None) -> Event:
    content = None
    if text is not None:
        content = genai_types.Content(role="model", parts=[genai_types.Part(text=text)])
    return Event(
        author=agent_name,
        invocation_id=ctx.invocation_id,
        content=content,
        actions=EventActions(state_delta=state_delta or {}),
    )


class ScenarioExtractorAgent(BaseAgent):
    """Извлекает UserScenario из пользовательских сообщений.

    Эвристический разбор используется всегда, опциональный LLM-шаг
    подключается, если задан GOOGLE_API_KEY.
    """

    model_config = {"arbitrary_types_allowed": True, "extra": "allow"}

    def __init__(self, name: str = "ScenarioExtractor", llm_model: Optional[str] = None,
                 llm_enabled: bool = False) -> None:
        super().__init__(name=name, description="Извлекает UserScenario из сообщений")
        object.__setattr__(self, "_llm_enabled", llm_enabled)
        object.__setattr__(self, "_llm_model", llm_model)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        latest = _latest_user_text(ctx)
        prior_state = ctx.session.state.get("scenario") if ctx.session else None
        prior_scenario = UserScenario.model_validate(prior_state) if prior_state else None
        scenario = extract_scenario_heuristically(latest, prior=prior_scenario)

        llm_clarification: Optional[str] = None
        llm_needs_clarification: Optional[bool] = None
        if self._llm_enabled and self._llm_model and latest.strip():
            llm_result = await _llm_extract_scenario(self._llm_model, latest, prior_scenario)
            if llm_result is not None:
                scenario = _merge_scenarios(scenario, llm_result.get("scenario"))
                llm_needs_clarification = llm_result.get("needs_clarification")
                llm_clarification = llm_result.get("clarification_question")

        missing = missing_critical_fields(scenario)
        needs_clarification = bool(missing) if llm_needs_clarification is None else llm_needs_clarification
        clarification_question = llm_clarification
        if needs_clarification and not clarification_question:
            clarification_question = _default_clarification_question(missing)

        state_delta = {
            "scenario": scenario.model_dump(mode="json"),
            "needs_clarification": needs_clarification,
            "clarification_question": clarification_question,
            "latest_user_text": latest,
        }
        yield _event(self.name, ctx, state_delta=state_delta)


def _merge_scenarios(heuristic: UserScenario, llm_obj: Any) -> UserScenario:
    if not isinstance(llm_obj, dict):
        return heuristic
    merged = heuristic.model_dump()
    for k, v in llm_obj.items():
        if v is None:
            continue
        if k == "budget_rub":
            try:
                merged[k] = Decimal(str(v))
            except Exception:
                continue
        elif k == "quality_requirement" and v in {"low", "medium", "high"}:
            merged[k] = v
        elif k in merged:
            merged[k] = v
    return UserScenario.model_validate(merged)


def _default_clarification_question(missing: list[str]) -> str:
    if not missing:
        return "Уточните, пожалуйста, детали сценария (задача, трафик, бюджет)."
    return "Для точной рекомендации уточните, пожалуйста: " + ", ".join(missing) + "."


async def _llm_extract_scenario(llm_model: str, user_text: str, prior: Optional[UserScenario]) -> Optional[dict[str, Any]]:
    """Разбирает пользовательский текст в JSON с помощью ADK LlmAgent.

    Любая ошибка вызова или парсинга возвращает None, чтобы дальше работал
    эвристический разбор.
    """
    try:
        from google.adk.agents import LlmAgent
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
    except Exception as exc:  # pragma: no cover
        logger.warning("adk_llm_unavailable", extra={"error": str(exc)})
        return None

    prior_json = prior.model_dump(mode="json") if prior else {}
    instruction = (
        SCENARIO_EXTRACTOR_INSTRUCTION
        + "\n\nПредыдущий контекст (если есть):\n"
        + json.dumps(prior_json, ensure_ascii=False)
    )
    agent = LlmAgent(
        name="ScenarioExtractorLLM",
        model=llm_model,
        instruction=instruction,
        tools=[],
    )
    session_service = InMemorySessionService()
    app_name = "mws-scenario-extractor"
    user_id = "llm-ephemeral"
    sess = await session_service.create_session(app_name=app_name, user_id=user_id)
    runner = Runner(app_name=app_name, agent=agent, session_service=session_service)
    new_msg = genai_types.Content(role="user", parts=[genai_types.Part(text=user_text)])
    raw_text = ""
    try:
        async for ev in runner.run_async(user_id=user_id, session_id=sess.id, new_message=new_msg):
            if ev.content and ev.content.parts:
                for p in ev.content.parts:
                    if getattr(p, "text", None):
                        raw_text += p.text
    except Exception as exc:
        logger.warning("llm_scenario_call_failed", extra={"error": str(exc)})
        return None

    json_text = _strip_fenced_json(raw_text)
    try:
        data = json.loads(json_text)
    except Exception:
        logger.warning("llm_scenario_bad_json", extra={"raw": raw_text[:400]})
        return None

    scenario_part = {k: v for k, v in data.items() if k not in {"needs_clarification", "clarification_question"}}
    return {
        "scenario": scenario_part,
        "needs_clarification": data.get("needs_clarification"),
        "clarification_question": data.get("clarification_question"),
    }


def _strip_fenced_json(text: str) -> str:
    t = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", t, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1)
    return t


class DocsFetchAgent(BaseAgent):
    """Загружает страницы MWS, парсит таблицы и кладёт результат в session.state."""

    model_config = {"arbitrary_types_allowed": True, "extra": "allow"}

    def __init__(self, toolbox: MwsDocsToolbox, name: str = "DocsFetch") -> None:
        super().__init__(name=name, description="Загружает и парсит документацию MWS")
        object.__setattr__(self, "_toolbox", toolbox)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        if ctx.session.state.get("needs_clarification"):
            yield _event(self.name, ctx, state_delta={"docs_skipped": True})
            return

        calls_before = self._toolbox.fetcher.network_calls
        errors: list[str] = []
        models: list[ModelInfo] = []
        prices: list[PriceInfo] = []
        quotas: list[QuotaInfo] = []

        try:
            models_payload = self._toolbox.fetch_models()
            models = [ModelInfo.model_validate(m) for m in models_payload["models"]]
        except Exception as exc:
            errors.append(f"models: {exc}")
        try:
            pricing_payload = self._toolbox.fetch_pricing()
            prices = [PriceInfo.model_validate(p) for p in pricing_payload["prices"]]
        except Exception as exc:
            errors.append(f"pricing: {exc}")
        try:
            quotas_payload = self._toolbox.fetch_quotas()
            quotas = [QuotaInfo.model_validate(q) for q in quotas_payload["quotas"]]
        except Exception as exc:
            errors.append(f"quotas: {exc}")

        calls_after = self._toolbox.fetcher.network_calls
        fetched_live = calls_after > calls_before

        state_delta: dict[str, Any] = {
            "models": [m.model_dump(mode="json") for m in models],
            "prices": [p.model_dump(mode="json") for p in prices],
            "quotas": [q.model_dump(mode="json") for q in quotas],
            "fetched_live": fetched_live,
            "fetch_count": calls_after,
            "cache_hits": self._toolbox.fetcher._cache.hits,
            "docs_errors": errors,
        }
        yield _event(self.name, ctx, state_delta=state_delta)


class RecommendationAgent(BaseAgent):
    """Применяет обязательные фильтры и оценивает кандидатов."""

    model_config = {"arbitrary_types_allowed": True, "extra": "allow"}

    def __init__(self, config: AppConfig, name: str = "Recommendation") -> None:
        super().__init__(name=name, description="Фильтрует и ранжирует модели")
        object.__setattr__(self, "_config", config)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        if state.get("needs_clarification"):
            yield _event(self.name, ctx, state_delta={"recommendations": []})
            return
        scenario = UserScenario.model_validate(state.get("scenario", {}))
        models = [ModelInfo.model_validate(m) for m in state.get("models", [])]
        prices = [PriceInfo.model_validate(p) for p in state.get("prices", [])]
        if not models or not prices:
            yield _event(self.name, ctx, state_delta={"recommendations": [], "recommendation_error": "Нет данных о моделях/ценах"})
            return
        override = _parse_pricing_mode(self._config.pricing_mode)
        recs = recommend(
            models,
            prices,
            scenario,
            strategy_name=self._config.billing_strategy,
            pricing_override=override,
        )
        yield _event(self.name, ctx, state_delta={
            "recommendations": [r.model_dump(mode="json") for r in recs],
        })


def _parse_pricing_mode(raw: str) -> PricingMode:
    raw = (raw or "auto").lower()
    if raw == "promotional":
        return PricingMode.PROMOTIONAL
    if raw == "regular":
        return PricingMode.REGULAR
    return PricingMode.AUTO


class ReportAgent(BaseAgent):
    """Собирает финальный отчёт. Полностью детерминированный, без LLM."""

    model_config = {"arbitrary_types_allowed": True, "extra": "allow"}

    def __init__(self, config: AppConfig, name: str = "Report") -> None:
        super().__init__(name=name, description="Собирает финальный отчёт на русском")
        object.__setattr__(self, "_config", config)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        scenario = UserScenario.model_validate(state.get("scenario", {}))
        quotas = [QuotaInfo.model_validate(q) for q in state.get("quotas", [])]
        recs_raw = state.get("recommendations", [])
        from src.domain.schemas import Recommendation
        recs = [Recommendation.model_validate(r) for r in recs_raw]
        fetched_live = bool(state.get("fetched_live"))
        docs_errors = state.get("docs_errors") or []

        if state.get("needs_clarification"):
            question = state.get("clarification_question") or "Уточните детали сценария."
            md = render_clarification(question, scenario)
        elif docs_errors and not recs:
            md = "\n".join([
                "## Входные данные",
                f"- Сценарий: {scenario.workload_type or 'не уточнён'}",
                "",
                "## Рекомендованные модели",
                "_Не удалось получить документацию MWS._",
                "",
                "## Расчеты",
                "_Расчёт не выполнен._",
                "",
                "## Пояснения / ограничения",
                "- Документация MWS недоступна, поэтому честный расчёт цен невозможен.",
                *[f"- Ошибка при загрузке: {e}" for e in docs_errors],
            ])
        else:
            assumptions = []
            if (
                scenario.input_tokens_per_request in (None, 500)
                and state.get("latest_user_text")
                and "токен" not in (state.get("latest_user_text") or "").lower()
            ):
                assumptions.append(
                    "Токены на запрос не указаны явно, использованы значения по умолчанию."
                )
            md = render_report(scenario, recs, quotas, fetched_live=fetched_live, assumptions=assumptions)

        yield _event(self.name, ctx, text=md, state_delta={"final_report": md})


def build_workflow(config: AppConfig, toolbox: MwsDocsToolbox) -> SequentialAgent:
    """Собирает SequentialAgent: extract, fetch, recommend, report."""
    llm_enabled = bool(config.google_api_key)
    extractor = ScenarioExtractorAgent(
        llm_model=config.llm_model if llm_enabled else None,
        llm_enabled=llm_enabled,
    )
    docs = DocsFetchAgent(toolbox=toolbox)
    rec = RecommendationAgent(config=config)
    report = ReportAgent(config=config)
    return SequentialAgent(
        name="MwsAssistant",
        description="Подбор модели MWS GPT Model Hub: разбор, загрузка, ранжирование, отчёт",
        sub_agents=[extractor, docs, rec, report],
    )
