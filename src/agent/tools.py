from __future__ import annotations

import logging
from typing import Any

from src.config import AppConfig
from src.mws.cache import MwsCache
from src.mws.fetcher import MwsFetcher
from src.mws.parser import parse_models, parse_pricing, parse_quotas

logger = logging.getLogger(__name__)


class MwsDocsToolbox:
    """Тонкая обёртка над загрузкой и парсингом страниц MWS с кешированием.

    Используется DocsFetchAgent. При необходимости методы можно подключить
    как ADK FunctionTools к LlmAgent.
    """

    def __init__(self, config: AppConfig, fetcher: MwsFetcher) -> None:
        self._config = config
        self._fetcher = fetcher

    @classmethod
    def build_default(cls, config: AppConfig) -> "MwsDocsToolbox":
        cache = MwsCache(ttl_seconds=config.mws_cache_ttl_seconds)
        fetcher = MwsFetcher(
            cache=cache,
            timeout_seconds=config.mws_http_timeout,
            retries=config.mws_http_retries,
        )
        return cls(config=config, fetcher=fetcher)

    @property
    def fetcher(self) -> MwsFetcher:
        return self._fetcher

    def fetch_models(self) -> dict[str, Any]:
        result = self._fetcher.fetch(self._config.mws_models_url)
        models = parse_models(result.text)
        return {
            "url": result.url,
            "from_cache": result.from_cache,
            "models": [m.model_dump(mode="json") for m in models],
        }

    def fetch_pricing(self) -> dict[str, Any]:
        result = self._fetcher.fetch(self._config.mws_pricing_url)
        prices = parse_pricing(result.text)
        return {
            "url": result.url,
            "from_cache": result.from_cache,
            "prices": [p.model_dump(mode="json") for p in prices],
        }

    def fetch_quotas(self) -> dict[str, Any]:
        result = self._fetcher.fetch(self._config.mws_quotas_url)
        quotas = parse_quotas(result.text)
        return {
            "url": result.url,
            "from_cache": result.from_cache,
            "quotas": [q.model_dump(mode="json") for q in quotas],
        }
