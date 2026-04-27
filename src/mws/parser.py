from __future__ import annotations

import logging
import re
from decimal import Decimal, InvalidOperation
from typing import Optional

from bs4 import BeautifulSoup, Tag

from src.domain.schemas import ModelInfo, PriceInfo, PromotionalWindow, QuotaInfo

logger = logging.getLogger(__name__)


class MwsParseError(RuntimeError):
    pass


_RU_MONTHS = {
    "янв": 1, "фев": 2, "мар": 3, "апр": 4, "мая": 5, "май": 5,
    "июн": 6, "июл": 7, "авг": 8, "сен": 9, "окт": 10, "ноя": 11, "дек": 12,
}

_MODELS_ANCHORS = {
    "name": "параметр",
    "developer": "разработчик",
    "input": "формат ввода",
    "output": "формат вывода",
    "context": "контекст",
    "size": "размер",
}

_PRICING_ANCHORS = {
    "model": "модель",
    "promo_input": ("1000 входящих", "акци"),
    "promo_output": ("1000 исходящих", "акци"),
    "regular_input": ("1000 входящих", "!акц"),
    "regular_output": ("1000 исходящих", "!акц"),
    "billing_unit": "отпускная единица",
}


def _normalize(s: str) -> str:
    return " ".join(s.split()).lower()


def _to_decimal(raw: str) -> Optional[Decimal]:
    if raw is None:
        return None
    s = raw.strip().replace("\xa0", " ")
    s = s.replace("₽", "").replace("руб.", "").replace("р.", "").strip()
    if not s or s in {"–", "—", "-", "−"}:
        return None
    s = s.replace(" ", "").replace(",", ".")
    try:
        return Decimal(s)
    except (InvalidOperation, ValueError):
        return None


def _to_int(raw: str) -> Optional[int]:
    if raw is None:
        return None
    s = raw.strip().replace("\xa0", " ").replace(" ", "")
    s = s.replace(",", ".")
    try:
        # Поддерживаем "128" и "0.6" (размер модели может быть дробным).
        return int(Decimal(s))
    except (InvalidOperation, ValueError):
        return None


def _parse_promo_window(header_text: str) -> Optional[PromotionalWindow]:
    text = header_text.lower()
    # «с 15 апреля по 15 июля»
    m = re.search(r"с\s+(\d{1,2})\s+([а-яё]+)\s+по\s+(\d{1,2})\s+([а-яё]+)", text)
    if not m:
        return None
    d1, mo1, d2, mo2 = m.groups()
    start_month = _RU_MONTHS.get(mo1[:3])
    end_month = _RU_MONTHS.get(mo2[:3])
    if start_month is None or end_month is None:
        return None
    return PromotionalWindow(
        label=f"с {d1} {mo1} по {d2} {mo2}",
        start_day=int(d1), start_month=start_month,
        end_day=int(d2), end_month=end_month,
    )


def _header_cells(table: Tag) -> list[str]:
    # Заголовок может быть как th, так и td в первой строке.
    header_row = table.find("tr")
    if header_row is None:
        return []
    cells = header_row.find_all(["th", "td"])
    return [c.get_text(" ", strip=True) for c in cells]


def _match_index(headers_norm: list[str], anchor) -> Optional[int]:
    if isinstance(anchor, str):
        for i, h in enumerate(headers_norm):
            if anchor in h:
                return i
        return None
    includes = [p for p in anchor if not p.startswith("!")]
    excludes = [p[1:] for p in anchor if p.startswith("!")]
    candidates: list[int] = []
    for i, h in enumerate(headers_norm):
        if all(p in h for p in includes) and all(p not in h for p in excludes):
            candidates.append(i)
    if not candidates:
        return None
    return candidates[0]


def _find_main_table(soup: BeautifulSoup, required_header: str) -> Tag:
    for tbl in soup.find_all("table"):
        headers = [_normalize(h) for h in _header_cells(tbl)]
        if any(required_header in h for h in headers):
            return tbl
    raise MwsParseError(f"Не найдена таблица с колонкой содержащей '{required_header}'")


def parse_models(html: str) -> list[ModelInfo]:
    soup = BeautifulSoup(html, "lxml")
    table = _find_main_table(soup, "параметр")
    headers = [_normalize(h) for h in _header_cells(table)]
    idx = {key: _match_index(headers, anchor) for key, anchor in _MODELS_ANCHORS.items()}
    missing = [k for k, v in idx.items() if v is None]
    if missing:
        raise MwsParseError(f"Не удалось найти колонки моделей: {missing}")

    models: list[ModelInfo] = []
    for row in table.find_all("tr")[1:]:
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
        if len(cells) < max(i for i in idx.values() if i is not None) + 1:
            continue
        try:
            name = cells[idx["name"]].strip()
            if not name:
                continue
            input_formats_raw = cells[idx["input"]].strip()
            input_formats = [
                p.strip() for p in re.split(r"[,/;]+", input_formats_raw) if p.strip()
            ]
            context = _to_int(cells[idx["context"]])
            size = _to_decimal(cells[idx["size"]])
            if context is None:
                logger.warning("models_row_skipped_bad_context", extra={"row": cells})
                continue
            models.append(ModelInfo(
                name=name,
                developer=cells[idx["developer"]].strip(),
                input_formats=input_formats,
                output_format=cells[idx["output"]].strip(),
                context_thousand_tokens=context,
                size_b_params=size,
            ))
        except Exception as exc:
            logger.warning("models_row_parse_error", extra={"row": cells, "error": str(exc)})
    if not models:
        raise MwsParseError("Не удалось распарсить ни одной строки моделей")
    return models


def parse_pricing(html: str) -> list[PriceInfo]:
    soup = BeautifulSoup(html, "lxml")
    table = _find_main_table(soup, "модель")
    raw_headers = _header_cells(table)
    headers = [_normalize(h) for h in raw_headers]
    idx = {key: _match_index(headers, anchor) for key, anchor in _PRICING_ANCHORS.items()}
    if idx["model"] is None or idx["regular_input"] is None or idx["billing_unit"] is None:
        raise MwsParseError(f"Не удалось найти обязательные колонки прайса: {idx}")

    promo_window: Optional[PromotionalWindow] = None
    promo_idx = idx.get("promo_input")
    if promo_idx is not None:
        promo_window = _parse_promo_window(raw_headers[promo_idx])

    prices: list[PriceInfo] = []
    for row in table.find_all("tr")[1:]:
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
        if len(cells) < max(v for v in idx.values() if v is not None) + 1:
            continue
        model_name = cells[idx["model"]].strip()
        if not model_name:
            continue
        try:
            regular_input = _to_decimal(cells[idx["regular_input"]])
            if regular_input is None:
                logger.warning("price_row_skipped_no_regular", extra={"row": cells})
                continue
            regular_output = (
                _to_decimal(cells[idx["regular_output"]])
                if idx.get("regular_output") is not None else None
            )
            promo_input = (
                _to_decimal(cells[idx["promo_input"]])
                if idx.get("promo_input") is not None else None
            )
            promo_output = (
                _to_decimal(cells[idx["promo_output"]])
                if idx.get("promo_output") is not None else None
            )
            billing_unit = _to_int(cells[idx["billing_unit"]])
            if billing_unit is None or billing_unit <= 0:
                logger.warning("price_row_bad_billing_unit", extra={"row": cells})
                continue
            prices.append(PriceInfo(
                model_name=model_name,
                regular_input_per_1k=regular_input,
                regular_output_per_1k=regular_output,
                promo_input_per_1k=promo_input,
                promo_output_per_1k=promo_output,
                billing_unit_tokens=billing_unit,
                promo_window=promo_window,
            ))
        except Exception as exc:
            logger.warning("price_row_parse_error", extra={"row": cells, "error": str(exc)})
    if not prices:
        raise MwsParseError("Не удалось распарсить ни одной строки прайса")
    return prices


def parse_quotas(html: str) -> list[QuotaInfo]:
    soup = BeautifulSoup(html, "lxml")
    try:
        table = _find_main_table(soup, "ограничение")
    except MwsParseError:
        logger.warning("quotas_table_not_found")
        return []
    quotas: list[QuotaInfo] = []
    for row in table.find_all("tr")[1:]:
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
        if len(cells) < 2:
            continue
        name = cells[0].strip()
        value = cells[1].strip()
        if name and value:
            quotas.append(QuotaInfo(limit_name=name, value=value))
    return quotas
