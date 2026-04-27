from __future__ import annotations

from decimal import Decimal
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class PricingMode(str, Enum):
    AUTO = "auto"
    PROMOTIONAL = "promotional"
    REGULAR = "regular"


class OutputFormat(str, Enum):
    TEXT = "Text"
    EMBEDDING = "Embedding"
    OTHER = "Other"


class QualityPreference(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class UserScenario(BaseModel):
    model_config = ConfigDict(extra="ignore")

    use_case: Optional[str] = None
    workload_type: Optional[str] = None
    request_format: Optional[str] = None
    approximate_traffic: Optional[str] = None
    monthly_requests: Optional[int] = None
    input_tokens_per_request: Optional[int] = None
    output_tokens_per_request: Optional[int] = None
    quality_requirement: QualityPreference = QualityPreference.MEDIUM
    budget_rub: Optional[Decimal] = None
    time_horizon: Optional[str] = None
    needs_image_input: bool = False
    needs_embedding: bool = False
    min_context_tokens: Optional[int] = None
    low_latency_required: bool = False
    code_generation: bool = False
    raw_user_text: Optional[str] = None


class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    developer: str
    input_formats: list[str]
    output_format: str
    context_thousand_tokens: int
    size_b_params: Optional[Decimal] = None


class PromotionalWindow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    label: str
    start_day: Optional[int] = None
    start_month: Optional[int] = None
    end_day: Optional[int] = None
    end_month: Optional[int] = None


class PriceInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model_name: str
    promo_input_per_1k: Optional[Decimal] = None
    promo_output_per_1k: Optional[Decimal] = None
    regular_input_per_1k: Decimal
    regular_output_per_1k: Optional[Decimal] = None
    billing_unit_tokens: int
    currency: str = "RUB"
    promo_window: Optional[PromotionalWindow] = None


class QuotaInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    limit_name: str
    value: str


class CostTotals(BaseModel):
    model_config = ConfigDict(extra="ignore")

    input_cost: Decimal
    output_cost: Decimal
    total_cost: Decimal
    billable_input_units: int
    billable_output_units: int


class CostEstimate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model_name: str
    billing_unit_tokens: int
    monthly_input_tokens: int
    monthly_output_tokens: int
    promo_totals: Optional[CostTotals] = None
    regular_totals: CostTotals
    currently_applicable: PricingMode
    strategy_name: str
    # Дополнительные нижняя и верхняя оценки вокруг основной (когда
    # выбрана стратегия daily_window).
    lower_bound_totals: Optional[CostTotals] = None
    upper_bound_totals: Optional[CostTotals] = None


class Recommendation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: ModelInfo
    price: PriceInfo
    cost: CostEstimate
    score: float
    reasons: list[str]
    trade_offs: list[str]
    within_budget: bool
    role: str  # "best" | "budget_alt" | "premium_alt"


class AssistantReply(BaseModel):
    model_config = ConfigDict(extra="ignore")

    report_markdown: str
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    fetched_live: bool = False
    fetch_count: int = 0
    cache_hits: int = 0


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str
    content: str | list[dict] | None = None
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: bool = False
    user: Optional[str] = None


class ChatCompletionMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    model_config = ConfigDict(extra="ignore")

    index: int = 0
    message: ChatCompletionMessage
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
