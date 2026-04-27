"""Эвристический разбор пользовательского сценария.

Сообщения пользователя обрабатываются по порядку, явные значения из более
поздних сообщений перезаписывают ранние. Поля, которые не удалось
определить уверенно, остаются None и переносятся из prior.

Сообщения ассистента сюда не должны попадать (это ответственность
ConversationService).
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Iterable, Optional

from src.domain.schemas import QualityPreference, UserScenario


_MULT: dict[str, int] = {
    "тыс": 1_000, "тысяч": 1_000,
    "млн": 1_000_000, "миллион": 1_000_000,
    "млрд": 1_000_000_000, "миллиард": 1_000_000_000,
    "к": 1_000, "k": 1_000,
    "m": 1_000_000,
    "b": 1_000_000_000,
    "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000,
}


def normalize_human_number(raw: str) -> Optional[Decimal]:
    """Парсит "500", "500к", "1.5 млн", "50 тыс", "0.5 млрд", "1,2k", "100M".

    Принимает русские и английские суффиксы (тыс/млн/k/m), запятую или
    точку как разделитель дробной части, неразрывные пробелы. Возвращает
    None при неразборчивом вводе.
    """
    if raw is None:
        return None
    s = raw.strip().replace("\xa0", " ").replace(" ", "")
    if not s:
        return None
    # Отделяем суффикс из букв (тыс/млн/k/m), если он есть.
    m = re.match(r"^([\d.,]+)([a-zа-яё]*)$", s, flags=re.IGNORECASE)
    if not m:
        return None
    num_raw, unit = m.group(1), m.group(2).lower()
    num_raw = num_raw.replace(",", ".")
    # Запись "50.000" с точкой как разделителем тысяч встречается редко;
    # если точек больше одной, считаем их разделителем тысяч.
    try:
        if num_raw.count(".") > 1:
            num_raw = num_raw.replace(".", "")
        value = Decimal(num_raw)
    except (InvalidOperation, ValueError):
        return None
    mult = 1
    for key, mul in _MULT.items():
        if unit.startswith(key):
            mult = mul
            break
    return value * Decimal(mult)


def _to_int_or_none(value: Optional[Decimal]) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError, InvalidOperation):
        return None


def extract_scenario_from_messages(
    user_texts: Iterable[str],
    prior: Optional[UserScenario] = None,
) -> UserScenario:
    """Собирает сценарий, применяя каждое user-сообщение как override.

    Последнее явное упоминание поля (бюджет, трафик, токены, контекст,
    качество, флаги) перезаписывает предыдущие.
    """
    scenario = (
        prior.model_copy(deep=True) if prior is not None else UserScenario()
    )
    texts_list = [t for t in user_texts if t and t.strip()]
    if not texts_list:
        return scenario
    for text in texts_list:
        override = extract_override_from_text(text)
        scenario = _apply_override(scenario, override)
    scenario.raw_user_text = texts_list[-1]
    if scenario.approximate_traffic is None and scenario.monthly_requests:
        scenario.approximate_traffic = (
            f"{scenario.monthly_requests} запросов в месяц"
        )
    return scenario


def extract_scenario_heuristically(
    text: str, prior: Optional[UserScenario] = None
) -> UserScenario:
    """Разбор одного промпта (возможно, склейки нескольких user-сообщений).

    ConversationService отдаёт сюда один текст с разделителями вида
    ``Сообщение пользователя #N:``. Если такие разделители есть, текст
    разбивается обратно и применяется last-write-wins по сообщениям.
    """
    splits = _split_joined_history(text)
    if len(splits) > 1:
        return extract_scenario_from_messages(splits, prior=prior)
    return extract_scenario_from_messages([text], prior=prior)


def _split_joined_history(text: str) -> list[str]:
    parts = re.split(r"\n?Сообщение пользователя #\d+:\n", text)
    return [p.strip() for p in parts if p and p.strip()]


def missing_critical_fields(scenario: UserScenario) -> list[str]:
    missing: list[str] = []
    if not scenario.workload_type and not scenario.raw_user_text:
        missing.append("тип нагрузки")
    if scenario.monthly_requests is None and not scenario.approximate_traffic:
        missing.append("примерный объем трафика")
    if scenario.budget_rub is None:
        missing.append("бюджет")
    return missing


def extract_override_from_text(text: str) -> dict:
    """Возвращает только поля, явно упомянутые в этом сообщении.

    Поля, которых нет в тексте, в словарь не попадают, чтобы при слиянии
    сохранилось текущее значение сценария.
    """
    low = text.lower()
    override: dict = {}

    wl = _detect_workload_type(low)
    if wl:
        override["workload_type"] = wl

    rf = _detect_request_format(low)
    if rf:
        override["request_format"] = rf

    if _mentions_any(low, ["эмбеддин", "embedding", "векторизац", "vector search", "семантическ"]):
        override["needs_embedding"] = True
    if _mentions_any(low, ["картин", "изображен", "ocr", "скриншот", "multimodal", "image", "vision"]):
        override["needs_image_input"] = True
        override.setdefault("request_format", "text+image")
    if _mentions_any(low, ["код", "код ", "программ", "coding", "developer assistant"]) or re.search(r"\bcode\b", low):
        override["code_generation"] = True
    if _mentions_any(low, ["low latency", "низкая латент", "низкой латент", "минимальн. задерж", "real-time"]) \
            or ("быстр" in low and "ответ" in low):
        override["low_latency_required"] = True

    q = _detect_quality(low)
    if q is not None:
        override["quality_requirement"] = q

    req = _extract_requests(text)
    if req:
        override["monthly_requests"] = req

    # Парные шаблоны точнее разделяют вход/выход, поэтому пробуем их первыми.
    pair = _extract_input_output_pair(text)
    if pair is not None:
        override["input_tokens_per_request"] = pair[0]
        override["output_tokens_per_request"] = pair[1]
    else:
        ti = _extract_tokens(text, direction="input")
        to = _extract_tokens(text, direction="output")
        if ti is not None:
            override["input_tokens_per_request"] = ti
        if to is not None:
            override["output_tokens_per_request"] = to

    ctx = _extract_context_tokens(text)
    if ctx:
        override["min_context_tokens"] = ctx

    budget = _extract_budget(text)
    if budget is not None:
        override["budget_rub"] = budget

    return override


def _apply_override(scenario: UserScenario, override: dict) -> UserScenario:
    """Возвращает новый UserScenario с применёнными полями override."""
    if not override:
        return scenario
    data = scenario.model_dump()
    for key, value in override.items():
        if value is None:
            continue
        data[key] = value
    return UserScenario.model_validate(data)


_WORKLOAD_KEYWORDS: list[tuple[str, str]] = [
    ("суммариз", "summarization"), ("summariz", "summarization"),
    ("rag", "rag"),
    ("семантическ", "embedding"), ("эмбеддин", "embedding"), ("embedding", "embedding"),
    ("векторизац", "embedding"),
    ("чат-бот", "chatbot"), ("chatbot", "chatbot"),
    ("виртуальн. ассистент", "chatbot"), ("support assistant", "chatbot"),
    ("классиф", "classification"), ("classification", "classification"),
    ("код", "code_generation"), ("coding", "code_generation"),
    ("перевод", "translation"), ("translat", "translation"),
    ("анализ", "analysis"),
]


def _detect_workload_type(low: str) -> Optional[str]:
    # Порядок ключей важен: embedding должен сработать раньше chatbot.
    for key, wl in _WORKLOAD_KEYWORDS:
        if key in low:
            return wl
    return None


def _detect_request_format(low: str) -> Optional[str]:
    if _mentions_any(low, ["multimodal", "картин", "изображен", "image", "vision", "ocr", "скриншот"]):
        return "text+image"
    # Возвращаем "text" только при явном указании, иначе перезатёрли бы
    # значение, оставленное предыдущим сообщением.
    if _mentions_any(low, ["только текст", "text-only", "plain text"]):
        return "text"
    return None


def _detect_quality(low: str) -> Optional[QualityPreference]:
    if _mentions_any(low, ["высок", "премиум", "максимал", "топов", "state-of-the-art"]) and not _mentions_any(
        low, ["эконом", "деш", "простая"]
    ):
        if "качеств" in low or "точност" in low or "премиум" in low or "максимал" in low or "топов" in low:
            return QualityPreference.HIGH
    if _mentions_any(low, ["эконом", "деш", "простая", "low-cost", "cheap"]):
        return QualityPreference.LOW
    return None


def _mentions_any(low: str, keywords: list[str]) -> bool:
    return any(kw in low for kw in keywords)


_UNIT_TOKEN = r"(тыс|тысяч|млн|миллион|млрд|миллиард|k|к|m|b)"


def _extract_requests(text: str) -> Optional[int]:
    """500к запросов, 1 млн requests, 100 rps, 10000 сообщений в месяц."""
    patterns = [
        rf"(\d+[.,]?\d*)\s*{_UNIT_TOKEN}?\s*(?:запрос|request)",
        rf"(\d+[.,]?\d*)\s*{_UNIT_TOKEN}?\s*(?:сообщ|message)",
        rf"(\d+[.,]?\d*)\s*{_UNIT_TOKEN}?\s*(?:вопрос|query)",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return _to_int_or_none(
                normalize_human_number(f"{m.group(1)}{m.group(2) or ''}")
            )
    # "N rps" / "N req/s": экстраполируем на 30 суток.
    m = re.search(r"(\d+[.,]?\d*)\s*(?:rps|req/s|requests?/s)", text, flags=re.IGNORECASE)
    if m:
        per_sec = normalize_human_number(m.group(1)) or Decimal(0)
        return int(per_sec * Decimal(60 * 60 * 24 * 30))
    return None


_IN_ALIASES = ["входящ", "входн", "input", "prompt", "промпт", " in ", "prefill"]
_OUT_ALIASES = ["исходящ", "выходн", "output", "ответ", "respon", " out ", "completion", "генерац"]


def _extract_tokens(text: str, direction: str) -> Optional[int]:
    aliases = _IN_ALIASES if direction == "input" else _OUT_ALIASES
    for alias in aliases:
        token_re = re.escape(alias.strip())
        if not token_re:
            continue
        # "1200 токенов input"
        pat_a = rf"(\d+[.,]?\d*)\s*{_UNIT_TOKEN}?\s*(?:токен|token)[а-яa-z]*\s*(?:на\s+|of\s+)?{token_re}"
        m = re.search(pat_a, text, flags=re.IGNORECASE)
        if m:
            return _to_int_or_none(normalize_human_number(f"{m.group(1)}{m.group(2) or ''}"))
        # "input 500 tokens"
        pat_b = rf"{token_re}[а-яa-z]*\D{{0,30}}?(\d+[.,]?\d*)\s*{_UNIT_TOKEN}?\s*(?:токен|token)"
        m = re.search(pat_b, text, flags=re.IGNORECASE)
        if m:
            return _to_int_or_none(normalize_human_number(f"{m.group(1)}{m.group(2) or ''}"))
        # "1200 входных токенов"
        pat_c = rf"(\d+[.,]?\d*)\s*{_UNIT_TOKEN}?\s*{token_re}[а-яa-z]*\s*(?:токен|token)"
        m = re.search(pat_c, text, flags=re.IGNORECASE)
        if m:
            return _to_int_or_none(normalize_human_number(f"{m.group(1)}{m.group(2) or ''}"))
        # "1200 input" рядом со словом токен.
        pat_d = rf"(\d+[.,]?\d*)\s*{_UNIT_TOKEN}?\s*{token_re}\b"
        m = re.search(pat_d, text, flags=re.IGNORECASE)
        if m and re.search(r"(?:токен|token)", text, flags=re.IGNORECASE):
            return _to_int_or_none(normalize_human_number(f"{m.group(1)}{m.group(2) or ''}"))
    return None


_IN_ADJ = r"(?:вход\w*|input|prompt|промпт|in)"
_OUT_ADJ = r"(?:выход\w*|исход\w*|output|completion|ответ|out|генерац\w*)"


def _extract_input_output_pair(text: str) -> Optional[tuple[int, int]]:
    """Распознаёт парные шаблоны вход/выход.

    Поддерживаются: "500 входящих и 300 исходящих токенов",
    "1200 input / 300 output", "1200/300 input/output",
    "1200 prompt tokens, 300 completion tokens",
    "500 input tokens and 300 output tokens",
    "in 500 tokens, out 200 tokens".
    """
    num = rf"(\d+[.,]?\d*)\s*{_UNIT_TOKEN}?"

    pat = (
        rf"{num}\s*{_IN_ADJ}\s*(?:токен\w*|token[s]?)?\W{{0,12}}?"
        rf"{num}\s*{_OUT_ADJ}\s*(?:токен\w*|token[s]?)"
    )
    m = re.search(pat, text, flags=re.IGNORECASE)
    if m:
        return _pair_from_match(m, [(1, 2), (3, 4)])

    pat = (
        rf"{num}\s*{_IN_ADJ}\s*(?:токен\w*|token[s]?)?"
        rf"\s*(?:и|and|,|/)?\s*"
        rf"{num}\s*{_OUT_ADJ}\s*(?:токен\w*|token[s]?)?"
    )
    m = re.search(pat, text, flags=re.IGNORECASE)
    if m:
        return _pair_from_match(m, [(1, 2), (3, 4)])

    pat = (
        rf"{num}\s*/\s*{num}\s*"
        rf"(?:input\s*/\s*output|in\s*/\s*out|вход\w*\s*/\s*(?:выход|исход)\w*|промпт\s*/\s*ответ)"
    )
    m = re.search(pat, text, flags=re.IGNORECASE)
    if m:
        return _pair_from_match(m, [(1, 2), (3, 4)])

    pat = (
        rf"{_IN_ADJ}\s*{num}\s*(?:токен\w*|token[s]?)\W{{0,20}}?"
        rf"{_OUT_ADJ}\s*{num}\s*(?:токен\w*|token[s]?)"
    )
    m = re.search(pat, text, flags=re.IGNORECASE)
    if m:
        return _pair_from_match(m, [(1, 2), (3, 4)])

    return None


def _pair_from_match(m: "re.Match[str]", groups: list[tuple[int, int]]) -> Optional[tuple[int, int]]:
    values: list[int] = []
    for num_g, unit_g in groups:
        n = normalize_human_number(f"{m.group(num_g)}{m.group(unit_g) or ''}")
        if n is None:
            return None
        values.append(int(n))
    if len(values) != 2:
        return None
    return values[0], values[1]


def _extract_context_tokens(text: str) -> Optional[int]:
    patterns = [
        rf"(?:окн[аео]\s+(?:контекст\w*\s+)?|context\s+window\s+|длинн\w*\s+контекст\w*\s+)(\d+[.,]?\d*)\s*{_UNIT_TOKEN}?",
        rf"(?:контекст|context)\D{{0,20}}?(\d+[.,]?\d*)\s*{_UNIT_TOKEN}?\s*(?:токен|token)?",
        rf"(\d+[.,]?\d*)\s*{_UNIT_TOKEN}?\s*(?:токен|token)\w*\s*контекст\w*",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            n = _to_int_or_none(normalize_human_number(f"{m.group(1)}{m.group(2) or ''}"))
            if n and n >= 1000:
                return n
    return None


def _extract_budget(text: str) -> Optional[Decimal]:
    """Бюджет: "50000 ₽", "бюджет 50к ₽", "50 тыс руб", "0.5 млн рублей",
    "budget 50000 RUB". Признак валюты обязателен, чтобы не перепутать
    с трафиком или токенами.
    """
    pat_anchor = rf"(?:бюджет|budget)\D{{0,25}}?(\d[\d.,\s]*)\s*{_UNIT_TOKEN}?\s*(?:₽|руб\.?|rub|р\.?)?"
    m = re.search(pat_anchor, text, flags=re.IGNORECASE)
    value: Optional[Decimal] = None
    if m:
        value = _parse_money(m.group(1), m.group(2) or "")
    if value is None:
        pat_cur = rf"(\d[\d.,\s]{{0,15}})\s*{_UNIT_TOKEN}?\s*(?:₽|руб\.?|rub)"
        m = re.search(pat_cur, text, flags=re.IGNORECASE)
        if m:
            value = _parse_money(m.group(1), m.group(2) or "")
    return value


def _parse_money(raw_num: str, unit: str) -> Optional[Decimal]:
    raw = raw_num.replace(" ", "").replace("\xa0", "").replace(",", ".")
    try:
        base = Decimal(raw)
    except (InvalidOperation, ValueError):
        return None
    mult = 1
    unit = unit.lower()
    for key, m in _MULT.items():
        if unit.startswith(key):
            mult = m
            break
    return base * Decimal(mult)
