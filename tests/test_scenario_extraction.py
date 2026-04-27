from __future__ import annotations

from decimal import Decimal

from src.domain.scenario import (
    extract_override_from_text,
    extract_scenario_from_messages,
    normalize_human_number,
)


# normalize_human_number


def test_normalize_human_number_russian_and_english_suffixes() -> None:
    assert normalize_human_number("500") == Decimal(500)
    assert normalize_human_number("500к") == Decimal(500_000)
    assert normalize_human_number("500k") == Decimal(500_000)
    # Пробелы внутри числа допускаются.
    assert normalize_human_number("50 тыс") == Decimal(50_000)
    assert normalize_human_number("50тыс") == Decimal(50_000)
    assert normalize_human_number("1.5млн") == Decimal("1500000.0")
    assert normalize_human_number("0,5 млрд".replace(" ", "")) == Decimal("500000000.0")
    assert normalize_human_number("100M") == Decimal(100_000_000)
    assert normalize_human_number("not-a-number") is None


# Поведение last-explicit-wins по сообщениям


def test_override_budget_from_second_message_wins() -> None:
    s = extract_scenario_from_messages([
        "Нужно 100000 запросов в месяц, бюджет 10000 ₽",
        "Теперь бюджет 50000 ₽",
    ])
    assert s.monthly_requests == 100_000
    assert s.budget_rub == Decimal(50_000)


def test_override_traffic_from_second_message_wins() -> None:
    s = extract_scenario_from_messages([
        "Бюджет 30000 ₽, 10000 запросов в месяц",
        "Обнови: 2 млн запросов",
    ])
    assert s.budget_rub == Decimal(30_000)
    assert s.monthly_requests == 2_000_000


def test_override_context_window_from_second_message_wins() -> None:
    s = extract_scenario_from_messages([
        "Бюджет 30000 ₽, контекст 32к",
        "Поправка: нужно окно контекста 128k",
    ])
    assert s.min_context_tokens == 128_000


# Парные шаблоны вход/выход


def test_pair_russian_vhodyashchie_ishodyashchie() -> None:
    d = extract_override_from_text("500 входящих и 300 исходящих токенов")
    assert d["input_tokens_per_request"] == 500
    assert d["output_tokens_per_request"] == 300


def test_pair_english_input_output_slash() -> None:
    d = extract_override_from_text("1200 input / 300 output")
    assert d["input_tokens_per_request"] == 1200
    assert d["output_tokens_per_request"] == 300


def test_pair_prompt_completion_commas() -> None:
    d = extract_override_from_text("1200 prompt tokens, 300 completion tokens")
    assert d["input_tokens_per_request"] == 1200
    assert d["output_tokens_per_request"] == 300


def test_pair_short_slash_shorthand_with_k_suffix() -> None:
    d = extract_override_from_text("1.2k/400 input/output")
    assert d["input_tokens_per_request"] == 1200
    assert d["output_tokens_per_request"] == 400


def test_pair_alias_first_form() -> None:
    d = extract_override_from_text("in 500 tokens out 200 tokens")
    assert d["input_tokens_per_request"] == 500
    assert d["output_tokens_per_request"] == 200


# Трафик


def test_traffic_ru_short_k_suffix() -> None:
    d = extract_override_from_text("500к запросов в месяц")
    assert d["monthly_requests"] == 500_000


def test_traffic_millions_mixed_locale() -> None:
    d = extract_override_from_text("1.5 млн requests")
    assert d["monthly_requests"] == 1_500_000


def test_rps_translates_to_monthly_estimate() -> None:
    d = extract_override_from_text("100 rps, бюджет 50000 рублей")
    # 100 * 60 * 60 * 24 * 30 = 259 200 000
    assert d["monthly_requests"] == 259_200_000


# Бюджет


def test_budget_short_k_rub() -> None:
    d = extract_override_from_text("бюджет 50к ₽")
    assert d["budget_rub"] == Decimal(50_000)


def test_budget_tysyach_russian_suffix() -> None:
    d = extract_override_from_text("50 тыс руб в месяц")
    assert d["budget_rub"] == Decimal(50_000)


def test_budget_english_prefix_with_words() -> None:
    d = extract_override_from_text("budget 0.5 млн рублей")
    assert d["budget_rub"] == Decimal("500000.0")


# Контекст


def test_context_short_cyrillic_k() -> None:
    d = extract_override_from_text("контекст 32к")
    assert d["min_context_tokens"] == 32_000


def test_context_window_128k_without_token_word() -> None:
    d = extract_override_from_text("нужно окно 128k")
    assert d["min_context_tokens"] == 128_000


# Распознавание типа задачи


def test_embedding_workload_from_search_keyword() -> None:
    d = extract_override_from_text("нужны эмбеддинги для семантического поиска")
    assert d["workload_type"] == "embedding"
    assert d["needs_embedding"] is True


def test_multimodal_workload_from_image_keyword() -> None:
    d = extract_override_from_text("нужен ассистент с OCR по скриншотам")
    assert d["needs_image_input"] is True
    assert d["request_format"] == "text+image"
