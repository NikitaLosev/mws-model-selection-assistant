from __future__ import annotations

import logging
import pathlib
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import unquote, urlparse

import requests

from src.mws.cache import MwsCache

logger = logging.getLogger(__name__)


class MwsFetchError(RuntimeError):
    pass


@dataclass
class FetchResult:
    url: str
    text: str
    from_cache: bool


class MwsFetcher:
    def __init__(
        self,
        cache: MwsCache,
        timeout_seconds: float = 15.0,
        retries: int = 2,
        user_agent: str = "mws-model-selection-assistant/0.1",
    ) -> None:
        self._cache = cache
        self._timeout = timeout_seconds
        self._retries = retries
        self._user_agent = user_agent
        self._network_calls = 0

    @property
    def network_calls(self) -> int:
        return self._network_calls

    def reset_metrics(self) -> None:
        self._network_calls = 0
        self._cache.reset_metrics()

    def fetch(self, url: str) -> FetchResult:
        cached = self._cache.get(url)
        if cached is not None:
            logger.info("mws_fetch_cache_hit", extra={"url": url})
            return FetchResult(url=url, text=cached, from_cache=True)

        if url.startswith("file://"):
            text = self._fetch_file(url)
            self._cache.set(url, text)
            return FetchResult(url=url, text=text, from_cache=False)

        last_err: Optional[Exception] = None
        for attempt in range(self._retries + 1):
            try:
                logger.info(
                    "mws_fetch_network",
                    extra={"url": url, "attempt": attempt + 1},
                )
                self._network_calls += 1
                resp = requests.get(
                    url,
                    timeout=self._timeout,
                    headers={"User-Agent": self._user_agent, "Accept-Language": "ru,en;q=0.8"},
                )
                resp.raise_for_status()
                resp.encoding = "utf-8"
                text = resp.text
                self._cache.set(url, text)
                return FetchResult(url=url, text=text, from_cache=False)
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "mws_fetch_attempt_failed",
                    extra={"url": url, "attempt": attempt + 1, "error": str(exc)},
                )
                if attempt < self._retries:
                    time.sleep(0.5 * (attempt + 1))
        raise MwsFetchError(f"Не удалось загрузить {url}: {last_err}") from last_err

    # --- file:// support ---------------------------------------------------
    def _fetch_file(self, url: str) -> str:
        """Read a file:// URL as UTF-8. Counts as a "network" call for metrics
        symmetry (makes cache-hit vs cold-load telemetry consistent)."""
        path = _file_url_to_path(url)
        if not path.exists():
            raise MwsFetchError(f"Локальный файл не найден: {path} (из {url})")
        if not path.is_file():
            raise MwsFetchError(f"Путь не является файлом: {path} (из {url})")
        self._network_calls += 1
        logger.info(
            "mws_fetch_file",
            extra={"url": url, "path": str(path)},
        )
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise MwsFetchError(f"Не удалось прочитать {path}: {exc}") from exc


def _file_url_to_path(url: str) -> pathlib.Path:
    """Преобразует file:// URL в pathlib.Path.

    Поддерживается ``file:///absolute/path`` и ``file://localhost/absolute/path``.
    Относительные пути в file:// URL не поддерживаются (используйте абсолютный).
    """
    parsed = urlparse(url)
    raw = unquote(parsed.path or "")
    if parsed.netloc and parsed.netloc.lower() not in ("", "localhost"):
        # Например, file://server/share/path: netloc считается частью пути.
        raw = "/" + parsed.netloc.rstrip("/") + raw
    return pathlib.Path(raw)
