from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from src.domain.billing import AggregateBillingUnits, PerRequestCeil
from src.domain.pricing import applicable_total, current_pricing_mode, estimate_cost
from src.domain.schemas import (
    ModelInfo,
    PriceInfo,
    PricingMode,
    PromotionalWindow,
    QualityPreference,
    UserScenario,
)


def make_text_model() -> ModelInfo:
    return ModelInfo(
        name="demo-text",
        developer="Demo",
        input_formats=["Text"],
        output_format="Text",
        context_thousand_tokens=128,
        size_b_params=Decimal("32"),
    )


def make_embedding_model() -> ModelInfo:
    return ModelInfo(
        name="demo-emb",
        developer="Demo",
        input_formats=["Text"],
        output_format="Embedding",
        context_thousand_tokens=8,
        size_b_params=Decimal("0.6"),
    )


def make_price_text() -> PriceInfo:
    return PriceInfo(
        model_name="demo-text",
        promo_input_per_1k=Decimal("0.054"),
        promo_output_per_1k=Decimal("0.219"),
        regular_input_per_1k=Decimal("1.098"),
        regular_output_per_1k=Decimal("1.098"),
        billing_unit_tokens=100,
        promo_window=PromotionalWindow(
            label="с 15 апреля по 15 июля",
            start_day=15, start_month=4, end_day=15, end_month=7,
        ),
    )


def make_price_embedding() -> PriceInfo:
    return PriceInfo(
        model_name="demo-emb",
        promo_input_per_1k=Decimal("0.0006"),
        promo_output_per_1k=None,
        regular_input_per_1k=Decimal("0.0122"),
        regular_output_per_1k=None,
        billing_unit_tokens=1000,
        promo_window=PromotionalWindow(
            label="с 15 апреля по 15 июля",
            start_day=15, start_month=4, end_day=15, end_month=7,
        ),
    )


def test_aggregate_vs_per_request_ceil() -> None:
    strat_agg = AggregateBillingUnits()
    strat_ceil = PerRequestCeil()
    # 10 запросов по 150 токенов, единица биллинга 100 токенов, цена 1 ₽/1k.
    total = 10 * 150
    agg = strat_agg.compute(total, 100, Decimal("1.000"), 10, 150)
    ceil = strat_ceil.compute(total, 100, Decimal("1.000"), 10, 150)
    # aggregate: floor(1500/100)=15 единиц => 15*100=1500 токенов => 1.5 ₽
    assert agg.billable_units == 15
    assert agg.cost == Decimal("1.5")
    # per-request-ceil: ceil(150/100)=2 ед. * 10 = 20 ед. => 20*100=2000 токенов => 2 ₽
    assert ceil.billable_units == 20
    assert ceil.cost == Decimal("2")
    # ceil это верхняя оценка.
    assert ceil.cost >= agg.cost


def test_current_pricing_mode_within_window() -> None:
    price = make_price_text()
    assert current_pricing_mode(price, today=date(2026, 4, 23)) == PricingMode.PROMOTIONAL
    assert current_pricing_mode(price, today=date(2026, 7, 16)) == PricingMode.REGULAR
    assert current_pricing_mode(price, today=date(2026, 1, 1)) == PricingMode.REGULAR


def test_current_pricing_mode_override() -> None:
    price = make_price_text()
    assert current_pricing_mode(price, today=date(2026, 1, 1), override=PricingMode.PROMOTIONAL) == PricingMode.PROMOTIONAL


def test_text_model_cost_computes_both_tariffs() -> None:
    model = make_text_model()
    price = make_price_text()
    scenario = UserScenario(
        monthly_requests=1000,
        input_tokens_per_request=500,
        output_tokens_per_request=500,
        quality_requirement=QualityPreference.MEDIUM,
        budget_rub=Decimal("5000"),
    )
    est = estimate_cost(model, price, scenario, today=date(2026, 4, 23))
    assert est.promo_totals is not None
    assert est.regular_totals.total_cost > est.promo_totals.total_cost
    assert est.currently_applicable == PricingMode.PROMOTIONAL
    # Числовая проверка: 1000 запросов * 500 input токенов = 500 000 токенов.
    # Стоимость входа: (500 000 / 1000) * 1.098 = 500 * 1.098 = 549.
    assert est.regular_totals.input_cost == Decimal("549.000")
    assert est.regular_totals.output_cost == Decimal("549.000")
    assert est.regular_totals.total_cost == Decimal("1098.000")


def test_embedding_model_has_no_output_cost() -> None:
    model = make_embedding_model()
    price = make_price_embedding()
    scenario = UserScenario(
        monthly_requests=1_000_000,
        input_tokens_per_request=500,
        quality_requirement=QualityPreference.LOW,
    )
    est = estimate_cost(model, price, scenario, today=date(2026, 4, 23))
    assert est.regular_totals.output_cost == Decimal("0")
    assert est.regular_totals.input_cost > 0
    assert est.monthly_output_tokens == 0  # для embedding выход по умолчанию 0
    # промо-цена тоже считается
    assert est.promo_totals is not None
    assert est.promo_totals.total_cost < est.regular_totals.total_cost


def test_applicable_total_switches_by_mode() -> None:
    model = make_text_model()
    price = make_price_text()
    scenario = UserScenario(monthly_requests=100, input_tokens_per_request=100, output_tokens_per_request=100)
    est_promo = estimate_cost(model, price, scenario, today=date(2026, 4, 23))
    est_regular = estimate_cost(
        model, price, scenario,
        pricing_override=PricingMode.REGULAR, today=date(2026, 4, 23),
    )
    assert applicable_total(est_promo) == est_promo.promo_totals.total_cost
    assert applicable_total(est_regular) == est_regular.regular_totals.total_cost


def test_per_request_ceil_strategy_larger_or_equal() -> None:
    model = make_text_model()
    price = make_price_text()
    scenario = UserScenario(
        monthly_requests=1000,
        input_tokens_per_request=150,
        output_tokens_per_request=150,
    )
    est_agg = estimate_cost(model, price, scenario, strategy_name="aggregate", today=date(2026, 4, 23))
    est_ceil = estimate_cost(model, price, scenario, strategy_name="per_request_ceil", today=date(2026, 4, 23))
    assert est_ceil.regular_totals.total_cost >= est_agg.regular_totals.total_cost


def test_daily_window_strategy_sits_between_aggregate_and_per_request() -> None:
    model = make_text_model()
    price = make_price_text()
    scenario = UserScenario(
        monthly_requests=3000,
        input_tokens_per_request=150,
        output_tokens_per_request=150,
    )
    est_agg = estimate_cost(model, price, scenario, strategy_name="aggregate", today=date(2026, 4, 23))
    est_daily = estimate_cost(model, price, scenario, strategy_name="daily_window", today=date(2026, 4, 23))
    est_ceil = estimate_cost(model, price, scenario, strategy_name="per_request_ceil", today=date(2026, 4, 23))
    assert est_agg.regular_totals.total_cost <= est_daily.regular_totals.total_cost
    assert est_daily.regular_totals.total_cost <= est_ceil.regular_totals.total_cost
    # daily_window дополнительно заполняет диапазон оценок для активного тарифа.
    assert est_daily.lower_bound_totals is not None
    assert est_daily.upper_bound_totals is not None
    assert est_daily.lower_bound_totals.total_cost <= est_daily.upper_bound_totals.total_cost


def test_daily_window_does_not_silently_round_small_workloads_to_zero() -> None:
    """Aggregate-стратегия обнулила бы нагрузку 50 токенов/сутки при единице
    биллинга 100; daily_window сохраняет ненулевую оценку, потому что один
    запрос на 50 токенов всё равно занимает одну единицу биллинга."""
    model = make_text_model()
    price = make_price_text()
    scenario = UserScenario(
        monthly_requests=30,            # один запрос в сутки
        input_tokens_per_request=3,     # сильно меньше единицы биллинга, всего 90 токенов в месяц
        output_tokens_per_request=0,
    )
    est_agg = estimate_cost(model, price, scenario, strategy_name="aggregate", today=date(2026, 4, 23))
    est_daily = estimate_cost(model, price, scenario, strategy_name="daily_window", today=date(2026, 4, 23))
    # aggregate floor: 90 // 100 = 0 единиц, стоимость занулилась бы.
    assert est_agg.regular_totals.input_cost == Decimal("0")
    # daily_window: ceil(3 / 100) = 1 единица в сутки * 30 = 30 единиц, стоимость > 0.
    assert est_daily.regular_totals.input_cost > Decimal("0")
