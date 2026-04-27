from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol


@dataclass
class BillingResult:
    billable_units: int
    cost: Decimal


class BillingRoundingStrategy(Protocol):
    name: str

    def compute(
        self,
        total_tokens: int,
        billing_unit: int,
        price_per_1k: Decimal,
        requests: int,
        tokens_per_request: int,
    ) -> BillingResult: ...


class AggregateBillingUnits:
    """Нижняя оценка: суммируем все токены за период и берём floor по
    единице биллинга. Полезна как лучший случай, когда остаток в пределах
    суток успевает поглотиться следующими запросами.
    """

    name = "aggregate"

    def compute(
        self,
        total_tokens: int,
        billing_unit: int,
        price_per_1k: Decimal,
        requests: int,
        tokens_per_request: int,
    ) -> BillingResult:
        if total_tokens <= 0 or price_per_1k is None:
            return BillingResult(billable_units=0, cost=Decimal("0"))
        units = total_tokens // billing_unit
        cost = (Decimal(units) * Decimal(billing_unit) / Decimal(1000)) * price_per_1k
        return BillingResult(billable_units=units, cost=cost)


class PerRequestCeil:
    """Верхняя оценка: каждый запрос округляется вверх до единицы биллинга.
    Намеренно завышает стоимость, остаток внутри 24 часов не учитывается.
    """

    name = "per_request_ceil"

    def compute(
        self,
        total_tokens: int,
        billing_unit: int,
        price_per_1k: Decimal,
        requests: int,
        tokens_per_request: int,
    ) -> BillingResult:
        if requests <= 0 or tokens_per_request <= 0 or price_per_1k is None:
            return BillingResult(billable_units=0, cost=Decimal("0"))
        ceil_units_per_req = -(-tokens_per_request // billing_unit)
        units = ceil_units_per_req * requests
        cost = (Decimal(units) * Decimal(billing_unit) / Decimal(1000)) * price_per_1k
        return BillingResult(billable_units=units, cost=cost)


class DailyWindowConservative:
    """Основная оценка для планирования бюджета.

    Месячный объём разбивается на ``days_in_period`` равных дневных окон
    (по умолчанию 30), и каждое окно округляется вверх до единицы биллинга.
    Это разумное приближение правила MWS: внутри 24 часов остаток
    накапливается, между днями нет. На малых объёмах не схлопывается в ноль.
    """

    name = "daily_window"

    def __init__(self, days_in_period: int = 30) -> None:
        self._days = max(1, int(days_in_period))

    def compute(
        self,
        total_tokens: int,
        billing_unit: int,
        price_per_1k: Decimal,
        requests: int,
        tokens_per_request: int,
    ) -> BillingResult:
        if total_tokens <= 0 or price_per_1k is None:
            return BillingResult(billable_units=0, cost=Decimal("0"))
        days = self._days
        daily_tokens_floor = total_tokens // days
        daily_tokens_extra = total_tokens - daily_tokens_floor * days

        def ceil_units(tokens: int) -> int:
            return -(-tokens // billing_unit) if tokens > 0 else 0

        units = ceil_units(daily_tokens_floor) * (days - 1)
        units += ceil_units(daily_tokens_floor + daily_tokens_extra)
        cost = (Decimal(units) * Decimal(billing_unit) / Decimal(1000)) * price_per_1k
        return BillingResult(billable_units=units, cost=cost)


STRATEGIES: dict[str, BillingRoundingStrategy] = {
    AggregateBillingUnits.name: AggregateBillingUnits(),
    PerRequestCeil.name: PerRequestCeil(),
    DailyWindowConservative.name: DailyWindowConservative(),
}


def get_strategy(name: str | None) -> BillingRoundingStrategy:
    # При None или неизвестном имени берём aggregate, чтобы поведение для
    # библиотечных вызовов оставалось стабильным. Сервисный дефолт
    # (daily_window) задаётся в AppConfig.
    if name is None:
        return STRATEGIES[AggregateBillingUnits.name]
    return STRATEGIES.get(name.lower(), STRATEGIES[AggregateBillingUnits.name])
