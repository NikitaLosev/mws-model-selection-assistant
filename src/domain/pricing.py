from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Optional

from src.domain.billing import BillingRoundingStrategy, get_strategy
from src.domain.schemas import (
    CostEstimate,
    CostTotals,
    ModelInfo,
    PriceInfo,
    PricingMode,
    UserScenario,
)


def current_pricing_mode(
    price: PriceInfo,
    *,
    today: Optional[date] = None,
    override: PricingMode = PricingMode.AUTO,
) -> PricingMode:
    if override != PricingMode.AUTO:
        return override
    if price.promo_window is None or price.promo_input_per_1k is None:
        return PricingMode.REGULAR
    today = today or date.today()
    win = price.promo_window
    if win.start_month is None or win.end_month is None:
        return PricingMode.REGULAR
    start = date(today.year, win.start_month, win.start_day or 1)
    end = date(today.year, win.end_month, win.end_day or 28)
    # Поддерживаем окна, переходящие через год (например, декабрь-февраль).
    if start <= end:
        return PricingMode.PROMOTIONAL if start <= today <= end else PricingMode.REGULAR
    return (
        PricingMode.PROMOTIONAL
        if today >= start or today <= end
        else PricingMode.REGULAR
    )


def _derive_monthly_volumes(scenario: UserScenario, model: ModelInfo) -> tuple[int, int, int, int, int]:
    """Возвращает (monthly_requests, in/req, out/req, total_in, total_out).

    Если пользователь не указал количество токенов, подставляем значения
    по умолчанию: 500/500 для генеративных моделей и 500/0 для эмбеддингов.
    """
    requests = scenario.monthly_requests or 0
    inp = scenario.input_tokens_per_request or 0
    out = scenario.output_tokens_per_request or 0
    if inp == 0:
        inp = 500
    if out == 0:
        out = 0 if model.output_format.lower() == "embedding" else 500
    if requests == 0:
        requests = _requests_from_traffic(scenario.approximate_traffic)
    return requests, inp, out, requests * inp, requests * out


_RU_TRAFFIC_UNITS = {
    "тыс": 1_000, "тысяч": 1_000, "thousand": 1_000, "k": 1_000,
    "млн": 1_000_000, "миллион": 1_000_000, "million": 1_000_000, "m": 1_000_000,
}


def _requests_from_traffic(traffic: Optional[str]) -> int:
    if not traffic:
        return 0
    s = traffic.lower().replace(",", ".").replace("\xa0", " ")
    import re
    m = re.search(r"(\d+(?:\.\d+)?)\s*([а-яa-z]*)", s)
    if not m:
        return 0
    try:
        num = float(m.group(1))
    except ValueError:
        return 0
    unit = m.group(2) or ""
    multiplier = 1
    for key, mul in _RU_TRAFFIC_UNITS.items():
        if unit.startswith(key):
            multiplier = mul
            break
    return int(num * multiplier)


def _compute_totals(
    strategy: BillingRoundingStrategy,
    price_in: Optional[Decimal],
    price_out: Optional[Decimal],
    billing_unit: int,
    requests: int,
    tokens_in: int,
    tokens_out: int,
    total_in: int,
    total_out: int,
) -> CostTotals:
    input_res = (
        strategy.compute(total_in, billing_unit, price_in, requests, tokens_in)
        if price_in is not None else None
    )
    output_res = (
        strategy.compute(total_out, billing_unit, price_out, requests, tokens_out)
        if price_out is not None else None
    )
    input_cost = input_res.cost if input_res else Decimal("0")
    output_cost = output_res.cost if output_res else Decimal("0")
    return CostTotals(
        input_cost=input_cost,
        output_cost=output_cost,
        total_cost=input_cost + output_cost,
        billable_input_units=input_res.billable_units if input_res else 0,
        billable_output_units=output_res.billable_units if output_res else 0,
    )


def estimate_cost(
    model: ModelInfo,
    price: PriceInfo,
    scenario: UserScenario,
    *,
    strategy_name: str = "aggregate",
    pricing_override: PricingMode = PricingMode.AUTO,
    today: Optional[date] = None,
) -> CostEstimate:
    strategy = get_strategy(strategy_name)
    requests, inp, out, total_in, total_out = _derive_monthly_volumes(scenario, model)
    regular_totals = _compute_totals(
        strategy,
        price.regular_input_per_1k,
        price.regular_output_per_1k,
        price.billing_unit_tokens,
        requests, inp, out, total_in, total_out,
    )
    promo_totals: Optional[CostTotals] = None
    if price.promo_input_per_1k is not None:
        promo_totals = _compute_totals(
            strategy,
            price.promo_input_per_1k,
            price.promo_output_per_1k,
            price.billing_unit_tokens,
            requests, inp, out, total_in, total_out,
        )
    mode = current_pricing_mode(price, today=today, override=pricing_override)
    if mode == PricingMode.PROMOTIONAL and promo_totals is None:
        mode = PricingMode.REGULAR

    # Когда основная стратегия daily_window, дополнительно считаем нижнюю
    # (aggregate floor) и верхнюю (per_request_ceil) оценки на ценах
    # активного тарифа, чтобы показать диапазон в отчёте.
    lower_bound: Optional[CostTotals] = None
    upper_bound: Optional[CostTotals] = None
    if strategy.name == "daily_window":
        active_in, active_out = _active_prices(price, mode)
        lower_bound = _compute_totals(
            get_strategy("aggregate"),
            active_in, active_out, price.billing_unit_tokens,
            requests, inp, out, total_in, total_out,
        )
        upper_bound = _compute_totals(
            get_strategy("per_request_ceil"),
            active_in, active_out, price.billing_unit_tokens,
            requests, inp, out, total_in, total_out,
        )

    return CostEstimate(
        model_name=model.name,
        billing_unit_tokens=price.billing_unit_tokens,
        monthly_input_tokens=total_in,
        monthly_output_tokens=total_out,
        promo_totals=promo_totals,
        regular_totals=regular_totals,
        currently_applicable=mode,
        strategy_name=strategy.name,
        lower_bound_totals=lower_bound,
        upper_bound_totals=upper_bound,
    )


def _active_prices(price: PriceInfo, mode: PricingMode) -> tuple[Optional[Decimal], Optional[Decimal]]:
    if mode == PricingMode.PROMOTIONAL and price.promo_input_per_1k is not None:
        return price.promo_input_per_1k, price.promo_output_per_1k
    return price.regular_input_per_1k, price.regular_output_per_1k


def applicable_total(estimate: CostEstimate) -> Decimal:
    if estimate.currently_applicable == PricingMode.PROMOTIONAL and estimate.promo_totals is not None:
        return estimate.promo_totals.total_cost
    return estimate.regular_totals.total_cost
