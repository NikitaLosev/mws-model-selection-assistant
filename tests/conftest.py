from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture
def models_html() -> str:
    return (FIXTURES / "mws_models.html").read_text(encoding="utf-8")


@pytest.fixture
def pricing_html() -> str:
    return (FIXTURES / "mws_pricing.html").read_text(encoding="utf-8")


@pytest.fixture
def quotas_html() -> str:
    return (FIXTURES / "mws_quotas.html").read_text(encoding="utf-8")
