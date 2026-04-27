from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Optional

from src.domain.pricing import applicable_total, estimate_cost
from src.domain.schemas import (
    CostEstimate,
    ModelInfo,
    PriceInfo,
    PricingMode,
    QualityPreference,
    Recommendation,
    UserScenario,
)


@dataclass
class _Candidate:
    model: ModelInfo
    price: PriceInfo
    cost: CostEstimate
    score: float
    reasons: list[str]
    trade_offs: list[str]
    within_budget: bool


def _has_image_input(model: ModelInfo) -> bool:
    return any("image" in fmt.lower() for fmt in model.input_formats)


def _is_embedding(model: ModelInfo) -> bool:
    return "embedding" in model.output_format.lower()


def _hard_filter(models: list[ModelInfo], scenario: UserScenario) -> list[ModelInfo]:
    res: list[ModelInfo] = []
    for m in models:
        if scenario.needs_embedding and not _is_embedding(m):
            continue
        if not scenario.needs_embedding and _is_embedding(m):
            # Эмбеддинги не предлагаем для задач генерации.
            continue
        if scenario.needs_image_input and not _has_image_input(m):
            continue
        if scenario.min_context_tokens is not None and m.context_thousand_tokens * 1000 < scenario.min_context_tokens:
            continue
        res.append(m)
    return res


def _quality_score(model: ModelInfo, quality: QualityPreference) -> float:
    # Размер модели используется как сигнал, не как гарантия качества.
    # Магнитуды ограничены, чтобы один признак не доминировал в финальной
    # сортировке.
    size = float(model.size_b_params or 0)
    if quality == QualityPreference.LOW:
        return -min(size, 200.0) / 10.0
    if quality == QualityPreference.HIGH:
        return min(size, 200.0) / 20.0
    return -abs(size - 70.0) / 70.0


def _budget_score(total: Decimal, budget: Optional[Decimal]) -> float:
    if budget is None:
        return -float(total) / 1000.0
    if total <= budget:
        headroom = float(budget - total) / max(float(budget), 1.0)
        return 10.0 + min(headroom, 1.0) * 2.0
    over = float(total - budget) / max(float(budget), 1.0)
    return -5.0 - over * 5.0


def _price_efficiency_score(price: PriceInfo) -> float:
    """Поощряет модели с более низкой ценой за 1k токенов на активном тарифе."""
    ref = price.promo_input_per_1k or price.regular_input_per_1k
    if ref is None or float(ref) <= 0:
        return 0.0
    return max(-2.0, min(2.0, 1.0 / (float(ref) + 0.01)))


def _context_score(model: ModelInfo, scenario: UserScenario) -> float:
    req = scenario.min_context_tokens or (
        (scenario.input_tokens_per_request or 0) + (scenario.output_tokens_per_request or 0)
    )
    if req <= 0:
        return min(model.context_thousand_tokens / 128.0, 1.0)
    headroom = model.context_thousand_tokens * 1000 - req
    if headroom < 0:
        return -5.0
    return 2.0 + min(headroom / 100_000.0, 2.0)


_CODER_HINTS = ("coder", "code", "codellama", "qwen-coder", "deepseek-coder")
_LONG_CTX_WORDLOADS = {"rag", "summarization", "analysis", "long_context"}


def _capability_match_score(model: ModelInfo, scenario: UserScenario) -> float:
    """Соответствие возможностей модели задаче, без оглядки на размер."""
    score = 0.0
    name_low = model.name.lower()
    is_embed = _is_embedding(model)
    has_image = _has_image_input(model)

    if scenario.needs_embedding:
        score += 6.0 if is_embed else -6.0
    elif is_embed:
        score -= 4.0

    if scenario.needs_image_input:
        score += 4.0 if has_image else -8.0
    elif has_image and scenario.workload_type not in {"multimodal"}:
        # Vision-модель для текстовой задачи: лёгкий штраф за избыточность.
        score -= 0.5

    if scenario.code_generation and any(k in name_low for k in _CODER_HINTS):
        score += 3.5

    if scenario.workload_type in _LONG_CTX_WORDLOADS:
        score += min(model.context_thousand_tokens / 128.0, 2.0)

    if scenario.low_latency_required:
        size = float(model.size_b_params or 0)
        if size >= 200:
            score -= 1.5
        elif size <= 40:
            score += 0.5

    return score


def _build_candidate(
    model: ModelInfo,
    price_by_name: dict[str, PriceInfo],
    scenario: UserScenario,
    strategy_name: str,
    pricing_override: PricingMode,
    today: Optional[date],
) -> Optional[_Candidate]:
    price = price_by_name.get(model.name)
    if price is None:
        return None
    cost = estimate_cost(
        model, price, scenario,
        strategy_name=strategy_name,
        pricing_override=pricing_override,
        today=today,
    )
    total = applicable_total(cost)
    within = scenario.budget_rub is None or total <= scenario.budget_rub
    reasons: list[str] = []
    trade_offs: list[str] = []
    if _is_embedding(model):
        reasons.append("модель эмбеддингов, подходит для векторизации текста")
    else:
        reasons.append(f"модель генерации ({model.output_format}), {model.context_thousand_tokens}k контекст")
    if _has_image_input(model):
        reasons.append("принимает изображения на входе")
    if scenario.budget_rub is not None:
        if within:
            reasons.append(f"укладывается в бюджет ({total:.2f} ₽ <= {scenario.budget_rub} ₽)")
        else:
            trade_offs.append(f"превышает бюджет на {total - scenario.budget_rub:.2f} ₽")
    if scenario.quality_requirement == QualityPreference.HIGH and (model.size_b_params or 0) < 32:
        trade_offs.append("относительно небольшая модель для высоких требований качества")
    if scenario.quality_requirement == QualityPreference.LOW and (model.size_b_params or 0) > 200:
        trade_offs.append("избыточная для простой задачи, возможно дороже необходимого")
    if scenario.code_generation and any(k in model.name.lower() for k in _CODER_HINTS):
        reasons.append("специализация на генерации кода (по имени модели)")
    if scenario.workload_type in _LONG_CTX_WORDLOADS and model.context_thousand_tokens >= 128:
        reasons.append(f"большое окно контекста {model.context_thousand_tokens}k, подходит для длинных документов / RAG")

    score = (
        _budget_score(total, scenario.budget_rub)
        + _quality_score(model, scenario.quality_requirement)
        + _context_score(model, scenario)
        + _capability_match_score(model, scenario)
        + _price_efficiency_score(price)
    )
    return _Candidate(
        model=model, price=price, cost=cost,
        score=score, reasons=reasons, trade_offs=trade_offs,
        within_budget=within,
    )


def recommend(
    models: list[ModelInfo],
    prices: list[PriceInfo],
    scenario: UserScenario,
    *,
    strategy_name: str = "aggregate",
    pricing_override: PricingMode = PricingMode.AUTO,
    today: Optional[date] = None,
) -> list[Recommendation]:
    filtered = _hard_filter(models, scenario)
    if not filtered:
        # Если жёсткие фильтры обнулили список, оставляем хотя бы модели,
        # совпадающие по типу выхода (embedding или текст).
        filtered = [m for m in models if _is_embedding(m) == scenario.needs_embedding]
    if not filtered:
        filtered = models[:]

    price_by_name = {p.model_name: p for p in prices}
    candidates = [
        _build_candidate(m, price_by_name, scenario, strategy_name, pricing_override, today)
        for m in filtered
    ]
    candidates = [c for c in candidates if c is not None]
    if not candidates:
        return []
    candidates.sort(key=lambda c: c.score, reverse=True)

    best = candidates[0]
    selected: list[_Candidate] = [best]

    cheaper = [c for c in candidates[1:] if applicable_total(c.cost) < applicable_total(best.cost)]
    cheaper.sort(key=lambda c: applicable_total(c.cost))
    if cheaper and cheaper[0].model.name != best.model.name:
        selected.append(cheaper[0])

    bigger = [
        c for c in candidates[1:]
        if (c.model.size_b_params or 0) > (best.model.size_b_params or 0)
        and c.model.name not in {s.model.name for s in selected}
    ]
    bigger.sort(key=lambda c: (c.model.size_b_params or 0), reverse=True)
    if bigger:
        selected.append(bigger[0])

    roles = ["best", "budget_alt", "premium_alt"]
    out: list[Recommendation] = []
    for role, cand in zip(roles, selected):
        out.append(Recommendation(
            model=cand.model,
            price=cand.price,
            cost=cand.cost,
            score=round(cand.score, 3),
            reasons=cand.reasons,
            trade_offs=cand.trade_offs,
            within_budget=cand.within_budget,
            role=role,
        ))
    return out
