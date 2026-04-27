from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Iterable, Optional

from src.domain.schemas import (
    AssistantReply,
    CostEstimate,
    CostTotals,
    PricingMode,
    QuotaInfo,
    Recommendation,
    UserScenario,
)


def _fmt_rub(value: Optional[Decimal]) -> str:
    if value is None:
        return "-"
    q = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{q} ₽"


def _fmt_int(value: Optional[int]) -> str:
    if value is None:
        return "-"
    return f"{value:,}".replace(",", " ")


ROLE_LABELS = {
    "best": "Оптимальный выбор",
    "budget_alt": "Бюджетная альтернатива",
    "premium_alt": "Премиум-альтернатива",
}


def _render_scenario(scenario: UserScenario) -> str:
    lines = [
        f"- Сценарий: {scenario.workload_type or 'не уточнён'}",
        f"- Формат запросов: {scenario.request_format or 'не уточнён'}",
        f"- Трафик (приблизительно): {scenario.approximate_traffic or (str(scenario.monthly_requests) if scenario.monthly_requests else 'не уточнён')}",
        f"- Токенов на запрос (вход/выход): {_fmt_int(scenario.input_tokens_per_request)} / {_fmt_int(scenario.output_tokens_per_request)}",
        f"- Требования к качеству: {scenario.quality_requirement.value}",
        f"- Бюджет: {_fmt_rub(scenario.budget_rub)}",
    ]
    flags: list[str] = []
    if scenario.needs_image_input:
        flags.append("ввод изображений")
    if scenario.needs_embedding:
        flags.append("эмбеддинги")
    if scenario.code_generation:
        flags.append("генерация кода")
    if scenario.low_latency_required:
        flags.append("низкая задержка")
    if scenario.min_context_tokens:
        flags.append(f"минимальный контекст: {scenario.min_context_tokens}")
    if flags:
        lines.append(f"- Особые требования: {', '.join(flags)}")
    return "\n".join(lines)


def _render_cost(estimate: CostEstimate) -> list[str]:
    lines: list[str] = []
    applicable = estimate.currently_applicable.value
    lines.append(
        f"- Единица биллинга: {estimate.billing_unit_tokens} токенов; "
        f"стратегия округления: {estimate.strategy_name}"
    )
    lines.append(
        f"- Суммарно за период: вход={_fmt_int(estimate.monthly_input_tokens)} ток., "
        f"выход={_fmt_int(estimate.monthly_output_tokens)} ток."
    )

    def fmt_totals(label: str, totals: Optional[CostTotals]) -> None:
        if totals is None:
            lines.append(f"- {label}: цена не опубликована (-)")
            return
        lines.append(
            f"- {label}: вход={_fmt_rub(totals.input_cost)} + "
            f"выход={_fmt_rub(totals.output_cost)} = {_fmt_rub(totals.total_cost)}"
        )

    fmt_totals("По акции", estimate.promo_totals)
    fmt_totals("Обычный тариф", estimate.regular_totals)
    lines.append(f"- Текущий активный тариф: {applicable}")
    if estimate.lower_bound_totals is not None and estimate.upper_bound_totals is not None:
        primary_total = (
            estimate.promo_totals.total_cost
            if applicable == "promotional" and estimate.promo_totals is not None
            else estimate.regular_totals.total_cost
        )
        lines.append(
            "- Диапазон оценки (активный тариф): "
            f"нижняя {_fmt_rub(estimate.lower_bound_totals.total_cost)}, "
            f"основная {_fmt_rub(primary_total)}, "
            f"верхняя {_fmt_rub(estimate.upper_bound_totals.total_cost)}"
        )
        lines.append(
            "- Нижняя - идеальная 30-дневная агрегация; "
            "основная - 24-часовые окна (стратегия daily_window); "
            "верхняя - округление каждого запроса вверх."
        )
    return lines


def _render_recommendations(recs: list[Recommendation]) -> str:
    if not recs:
        return "Подходящих моделей не найдено."
    blocks: list[str] = []
    for r in recs:
        head = ROLE_LABELS.get(r.role, r.role)
        within = "в рамках бюджета" if r.within_budget else "вне бюджета"
        size = r.model.size_b_params if r.model.size_b_params is not None else "-"
        block = [
            f"### {head}: `{r.model.name}`",
            f"- Разработчик: {r.model.developer}; контекст: {r.model.context_thousand_tokens}k токенов; размер: {size}B",
            f"- Вход/выход: {', '.join(r.model.input_formats)} -> {r.model.output_format}",
            f"- Статус по бюджету: {within}",
            "- Почему подходит:",
        ]
        for reason in r.reasons:
            block.append(f"  - {reason}")
        if r.trade_offs:
            block.append("- Компромиссы:")
            for t in r.trade_offs:
                block.append(f"  - {t}")
        block.append("- Стоимость (оценка):")
        block.extend([f"  {line}" for line in _render_cost(r.cost)])
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def _render_calculations(recs: list[Recommendation], scenario: UserScenario) -> str:
    lines: list[str] = []
    lines.append(
        "- Формула: стоимость = (суммарные токены / 1000) * цена_за_1000, "
        "раздельно для входа и выхода, с учётом единицы биллинга."
    )
    lines.append(
        f"- Допущения: monthly_requests={_fmt_int(scenario.monthly_requests)}, "
        f"input_tokens/req={_fmt_int(scenario.input_tokens_per_request)}, "
        f"output_tokens/req={_fmt_int(scenario.output_tokens_per_request)}."
    )
    for r in recs:
        promo = r.cost.promo_totals.total_cost if r.cost.promo_totals else None
        lines.append(
            f"- {r.model.name}: промо={_fmt_rub(promo)}, "
            f"обычный={_fmt_rub(r.cost.regular_totals.total_cost)}, "
            f"активный={r.cost.currently_applicable.value}, "
            f"billing_unit={r.cost.billing_unit_tokens}"
        )
    return "\n".join(lines)


def _render_notes(
    recs: list[Recommendation],
    scenario: UserScenario,
    quotas: list[QuotaInfo],
    fetched_live: bool,
    assumptions: Iterable[str],
) -> str:
    lines: list[str] = []
    lines.append(
        "- Источник данных: "
        + (
            "загрузка документации MWS при обработке запроса"
            if fetched_live
            else "кеш предыдущей загрузки в рамках процесса"
        )
        + "."
    )
    lines.append(
        "- Цены взяты напрямую со страницы MWS Pricing, в коде ничего не захардкожено."
    )
    lines.append(
        "- Оценка приблизительная: токенизаторы у моделей разные, реальные объёмы могут отличаться."
    )
    lines.append(
        "- Это приближение для планирования бюджета, а не бухгалтерский счёт MWS. "
        "Стратегия задаётся переменной BILLING_STRATEGY: daily_window (по умолчанию), "
        "aggregate (нижняя граница), per_request_ceil (верхняя)."
    )
    lines.append(
        "- В отчёте показаны оба тарифа (акция и обычный); активный определяется "
        "по датам промо-окна со страницы."
    )
    if scenario.budget_rub is not None and recs and not any(r.within_budget for r in recs):
        lines.append(
            f"- Важно: бюджета {_fmt_rub(scenario.budget_rub)} не хватает ни одной "
            "из подходящих моделей при заданном объёме."
        )
    for a in assumptions:
        lines.append(f"- {a}")
    for q in quotas[:3]:
        lines.append(f"- Квота из документации: {q.limit_name} = {q.value}")
    return "\n".join(lines)


def render_report(
    scenario: UserScenario,
    recs: list[Recommendation],
    quotas: list[QuotaInfo],
    *,
    fetched_live: bool,
    assumptions: Iterable[str] = (),
) -> str:
    sections = [
        "## Входные данные",
        _render_scenario(scenario),
        "",
        "## Рекомендованные модели",
        _render_recommendations(recs),
        "",
        "## Расчеты",
        _render_calculations(recs, scenario),
        "",
        "## Пояснения / ограничения",
        _render_notes(recs, scenario, quotas, fetched_live, assumptions),
    ]
    return "\n".join(sections)


def render_clarification(question: str, scenario: UserScenario) -> str:
    return "\n".join([
        "## Входные данные",
        _render_scenario(scenario),
        "",
        "## Рекомендованные модели",
        "_Недостаточно данных, требуется уточнение._",
        "",
        "## Расчеты",
        "_Расчёт не выполнен: не хватает исходных данных._",
        "",
        "## Пояснения / ограничения",
        f"- Уточняющий вопрос: {question}",
        "- Отправьте уточнение следующим сообщением в этой же сессии, контекст сохранится.",
    ])


def reply_from(
    scenario: UserScenario,
    recs: list[Recommendation],
    quotas: list[QuotaInfo],
    *,
    fetched_live: bool,
    fetch_count: int,
    cache_hits: int,
    needs_clarification: bool = False,
    clarification_question: Optional[str] = None,
) -> AssistantReply:
    if needs_clarification and clarification_question:
        md = render_clarification(clarification_question, scenario)
    else:
        md = render_report(scenario, recs, quotas, fetched_live=fetched_live)
    return AssistantReply(
        report_markdown=md,
        needs_clarification=needs_clarification,
        clarification_question=clarification_question,
        fetched_live=fetched_live,
        fetch_count=fetch_count,
        cache_hits=cache_hits,
    )
