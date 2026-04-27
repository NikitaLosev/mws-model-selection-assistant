from __future__ import annotations

import pathlib

import pytest

from src.mws.cache import MwsCache
from src.mws.fetcher import FetchResult, MwsFetchError, MwsFetcher, _file_url_to_path

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def _fetcher() -> MwsFetcher:
    return MwsFetcher(cache=MwsCache(ttl_seconds=60))


def test_file_url_is_read_from_disk() -> None:
    target = FIXTURES / "mws_models.html"
    url = f"file://{target}"

    fetcher = _fetcher()
    result = fetcher.fetch(url)

    assert isinstance(result, FetchResult)
    assert result.url == url
    assert result.from_cache is False
    assert "<table" in result.text.lower() or "table" in result.text.lower()
    # Загрузка из файла учитывается в счётчике, как и сетевая.
    assert fetcher.network_calls == 1


def test_file_url_second_call_is_cached() -> None:
    target = FIXTURES / "mws_pricing.html"
    url = f"file://{target}"

    fetcher = _fetcher()
    first = fetcher.fetch(url)
    second = fetcher.fetch(url)

    assert first.from_cache is False
    assert second.from_cache is True
    # При попадании в кеш повторного обращения к файлу быть не должно.
    assert fetcher.network_calls == 1
    assert first.text == second.text


def test_file_url_missing_raises_clear_error() -> None:
    url = f"file://{FIXTURES / 'does_not_exist.html'}"
    fetcher = _fetcher()
    with pytest.raises(MwsFetchError, match="не найден"):
        fetcher.fetch(url)


def test_file_url_to_path_parses_triple_slash() -> None:
    path = _file_url_to_path("file:///tmp/x.html")
    assert str(path) == "/tmp/x.html"


def test_file_url_to_path_ignores_localhost_host() -> None:
    path = _file_url_to_path("file://localhost/tmp/x.html")
    assert str(path) == "/tmp/x.html"
