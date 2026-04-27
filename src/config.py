from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    val = os.environ.get(key)
    return val if val not in (None, "") else default


def _int_env(key: str, default: int) -> int:
    raw = _env(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float_env(key: str, default: float) -> float:
    raw = _env(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class AppConfig:
    host: str = "0.0.0.0"
    port: int = 8080
    mws_models_url: str = "https://mws.ru/docs/cloud-platform/gpt/general/gpt-models.html"
    mws_pricing_url: str = "https://mws.ru/docs/cloud-platform/gpt/general/pricing.html"
    mws_quotas_url: str = "https://mws.ru/docs/cloud-platform/gpt/general/quotas-limits.html"
    mws_cache_ttl_seconds: int = 900
    mws_http_timeout: float = 15.0
    mws_http_retries: int = 2
    billing_strategy: str = "daily_window"
    pricing_mode: str = "auto"
    llm_model: str = "gemini-2.0-flash"
    google_api_key: Optional[str] = None
    log_level: str = "INFO"


def load_config() -> AppConfig:
    return AppConfig(
        host=_env("HOST", "0.0.0.0"),
        port=_int_env("PORT", 8080),
        mws_models_url=_env("MWS_MODELS_URL", AppConfig.mws_models_url),
        mws_pricing_url=_env("MWS_PRICING_URL", AppConfig.mws_pricing_url),
        mws_quotas_url=_env("MWS_QUOTAS_URL", AppConfig.mws_quotas_url),
        mws_cache_ttl_seconds=_int_env("MWS_CACHE_TTL_SECONDS", AppConfig.mws_cache_ttl_seconds),
        mws_http_timeout=_float_env("MWS_HTTP_TIMEOUT", AppConfig.mws_http_timeout),
        mws_http_retries=_int_env("MWS_HTTP_RETRIES", AppConfig.mws_http_retries),
        billing_strategy=_env("BILLING_STRATEGY", "daily_window"),
        pricing_mode=_env("PRICING_MODE", "auto"),
        llm_model=_env("LLM_MODEL", "gemini-2.0-flash"),
        google_api_key=_env("GOOGLE_API_KEY"),
        log_level=_env("LOG_LEVEL", "INFO"),
    )
