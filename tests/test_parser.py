from __future__ import annotations

from decimal import Decimal

from src.mws.parser import parse_models, parse_pricing, parse_quotas


def test_parse_models_structure(models_html: str) -> None:
    models = parse_models(models_html)
    assert len(models) >= 10
    names = {m.name for m in models}
    assert {"bge-m3", "bge-multilingual-gemma2", "gemma-3-27b-it"} <= names


def test_parse_models_multimodal_detection(models_html: str) -> None:
    models = parse_models(models_html)
    gemma = next(m for m in models if m.name == "gemma-3-27b-it")
    assert "Image" in gemma.input_formats
    assert "Text" in gemma.input_formats
    assert gemma.output_format == "Text"
    assert gemma.context_thousand_tokens == 128


def test_parse_models_embedding_output(models_html: str) -> None:
    models = parse_models(models_html)
    bge = next(m for m in models if m.name == "bge-m3")
    assert bge.output_format == "Embedding"
    assert bge.context_thousand_tokens == 8


def test_parse_pricing_regular_and_promo(pricing_html: str) -> None:
    prices = parse_pricing(pricing_html)
    by_name = {p.model_name: p for p in prices}
    ds = by_name["deepseek-r1-distill-qwen-32b"]
    assert ds.regular_input_per_1k == Decimal("1.098")
    assert ds.regular_output_per_1k == Decimal("1.098")
    assert ds.promo_input_per_1k == Decimal("0.054")
    assert ds.promo_output_per_1k == Decimal("0.219")
    assert ds.billing_unit_tokens == 100


def test_parse_pricing_embedding_has_no_output_price(pricing_html: str) -> None:
    prices = parse_pricing(pricing_html)
    by_name = {p.model_name: p for p in prices}
    bge = by_name["bge-m3"]
    assert bge.regular_output_per_1k is None
    assert bge.promo_output_per_1k is None
    assert bge.billing_unit_tokens == 1000
    assert bge.regular_input_per_1k == Decimal("0.0122")


def test_parse_pricing_promo_window(pricing_html: str) -> None:
    prices = parse_pricing(pricing_html)
    assert prices[0].promo_window is not None
    win = prices[0].promo_window
    assert win.start_day == 15 and win.start_month == 4
    assert win.end_day == 15 and win.end_month == 7


def test_parse_quotas(quotas_html: str) -> None:
    quotas = parse_quotas(quotas_html)
    assert any(q.value == "10" and "развернут" in q.limit_name.lower() for q in quotas)
