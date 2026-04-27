from __future__ import annotations

from datetime import date
from decimal import Decimal

from src.domain.recommender import recommend
from src.domain.schemas import QualityPreference, UserScenario
from src.mws.parser import parse_models, parse_pricing


def test_text_cheap_scenario_picks_generation_model(models_html, pricing_html) -> None:
    models = parse_models(models_html)
    prices = parse_pricing(pricing_html)
    scenario = UserScenario(
        workload_type="summarization",
        monthly_requests=1000,
        input_tokens_per_request=500,
        output_tokens_per_request=500,
        quality_requirement=QualityPreference.LOW,
        budget_rub=Decimal("5000"),
    )
    recs = recommend(models, prices, scenario, today=date(2026, 4, 23))
    assert recs, "должна быть хотя бы одна рекомендация"
    # Среди кандидатов не должно быть моделей-эмбеддингов.
    assert all("embedding" not in r.model.output_format.lower() for r in recs)
    # Первый кандидат помечен как best.
    assert recs[0].role == "best"


def test_multimodal_scenario_restricts_to_image_models(models_html, pricing_html) -> None:
    models = parse_models(models_html)
    prices = parse_pricing(pricing_html)
    scenario = UserScenario(
        workload_type="vision_assistant",
        needs_image_input=True,
        monthly_requests=500,
        input_tokens_per_request=800,
        output_tokens_per_request=300,
        quality_requirement=QualityPreference.HIGH,
        budget_rub=Decimal("20000"),
    )
    recs = recommend(models, prices, scenario, today=date(2026, 4, 23))
    assert recs
    for r in recs:
        assert any("image" in f.lower() for f in r.model.input_formats), r.model.name


def test_embedding_scenario_returns_only_embeddings(models_html, pricing_html) -> None:
    models = parse_models(models_html)
    prices = parse_pricing(pricing_html)
    scenario = UserScenario(
        workload_type="embedding",
        needs_embedding=True,
        monthly_requests=2_000_000,
        input_tokens_per_request=200,
        budget_rub=Decimal("10000"),
    )
    recs = recommend(models, prices, scenario, today=date(2026, 4, 23))
    assert recs
    for r in recs:
        assert "embedding" in r.model.output_format.lower(), r.model.name


def test_code_generation_scenario_boosts_coder_like_model(models_html, pricing_html) -> None:
    models = parse_models(models_html)
    prices = parse_pricing(pricing_html)
    scenario = UserScenario(
        workload_type="code_generation",
        code_generation=True,
        monthly_requests=10_000,
        input_tokens_per_request=800,
        output_tokens_per_request=600,
        quality_requirement=QualityPreference.HIGH,
        budget_rub=Decimal("1000000"),  # большой бюджет, чтобы цена не доминировала в скоре
    )
    recs = recommend(models, prices, scenario, today=date(2026, 4, 23))
    assert recs
    names = [r.model.name for r in recs]
    # В подборке должна оказаться модель, специализированная на коде.
    assert any("coder" in n for n in names), names


def test_long_context_workload_prefers_large_context_window(models_html, pricing_html) -> None:
    models = parse_models(models_html)
    prices = parse_pricing(pricing_html)
    scenario = UserScenario(
        workload_type="rag",
        monthly_requests=5_000,
        input_tokens_per_request=8_000,
        output_tokens_per_request=1_000,
        min_context_tokens=200_000,
        quality_requirement=QualityPreference.HIGH,
        budget_rub=Decimal("500000"),
    )
    recs = recommend(models, prices, scenario, today=date(2026, 4, 23))
    assert recs
    # Победитель должен укладываться в обязательный фильтр min_context_tokens.
    assert recs[0].model.context_thousand_tokens * 1000 >= 200_000


def test_insufficient_budget_still_returns_candidates(models_html, pricing_html) -> None:
    models = parse_models(models_html)
    prices = parse_pricing(pricing_html)
    scenario = UserScenario(
        workload_type="chatbot",
        monthly_requests=100_000,
        input_tokens_per_request=2000,
        output_tokens_per_request=1000,
        quality_requirement=QualityPreference.HIGH,
        budget_rub=Decimal("10"),
    )
    recs = recommend(models, prices, scenario, today=date(2026, 4, 23))
    assert recs, "даже при недостатке бюджета должны вернуться ближайшие кандидаты"
    assert any(not r.within_budget for r in recs)
