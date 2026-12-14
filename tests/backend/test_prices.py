"""Live mandi-price tests — data.gov.in access, scope fallback and honesty.

The live feed is known to reject the default python-requests User-Agent and to
have no quote for every commodity in every district, so these tests pin the
browser UA, the district → state → national widening, and the reference
fallback when nothing live is available.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from src.services.chatbot import FarmChatbot
from src.services.price_model import CommodityPriceModel

WHEAT_DISTRICT = {
    "state": "Maharashtra",
    "district": "Pune",
    "market": "APMC Pune",
    "commodity": "Wheat",
    "variety": "Sharbati",
    "arrival_date": "07/12/2026",
    "min_price": 2500,
    "max_price": 3100,
    "modal_price": 2800,
}

WHEAT_STATE = {
    "state": "Maharashtra",
    "district": "Nagpur",
    "market": "APMC Nagpur",
    "commodity": "Wheat",
    "variety": "Other",
    "arrival_date": "07/12/2026",
    "min_price": 2700,
    "max_price": 3200,
    "modal_price": 2993,
}


class _FakeResponse:
    def __init__(self, records: List[Dict[str, Any]]) -> None:
        self._records = records

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Dict[str, Any]:
        return {"records": self._records, "total": len(self._records)}


def _model() -> CommodityPriceModel:
    model = CommodityPriceModel.__new__(CommodityPriceModel)
    model.settings = SimpleNamespace(
        price_live_enabled=True,
        price_api_key="test-key",
        price_api_url="https://example.test/resource",
    )
    model._data = None
    model._meta = {}
    model._live_cache = {}
    return model


def test_live_request_uses_a_browser_user_agent(monkeypatch) -> None:
    calls: List[Dict[str, Any]] = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append({"params": params or {}, "headers": headers or {}, "timeout": timeout})
        return _FakeResponse([WHEAT_DISTRICT])

    monkeypatch.setattr("requests.get", fake_get)

    price = _model().get_price("wheat", district="Pune", state="Maharashtra")

    assert price["source"] == "live"
    assert calls, "no live request was made"
    user_agent = calls[0]["headers"].get("User-Agent", "")
    assert user_agent.startswith("Mozilla/5.0"), (
        "data.gov.in stalls the default python-requests UA; a browser UA is required"
    )
    assert calls[0]["params"]["filters[commodity]"].lower() == "wheat"


def test_district_quote_is_used_when_the_local_mandi_reports(monkeypatch) -> None:
    monkeypatch.setattr("requests.get", lambda *args, **kwargs: _FakeResponse([WHEAT_DISTRICT]))

    price = _model().get_price("wheat", district="Pune", state="Maharashtra")

    assert price["source"] == "live"
    assert price["estimated"] is False
    assert price["scope"] == "district"
    assert price["market"] == "APMC Pune"
    assert price["modal_price"] == 2800.0
    assert price["date"] == "2026-12-07"


def test_missing_district_quote_widens_to_state_and_says_so(monkeypatch) -> None:
    def fake_get(url, params=None, headers=None, timeout=None):
        if "filters[district]" in params:
            return _FakeResponse([])  # Pune did not report wheat today
        if "filters[state]" in params:
            return _FakeResponse([WHEAT_STATE])
        raise AssertionError("should not fall through to the national query")

    monkeypatch.setattr("requests.get", fake_get)

    price = _model().get_price("wheat", district="Pune", state="Maharashtra")

    assert price["source"] == "live", "a live state quote must beat the reference estimate"
    assert price["scope"] == "state"
    assert price["market"] == "APMC Nagpur"
    assert price["modal_price"] == 2993.0


def test_no_live_records_anywhere_falls_back_to_reference(monkeypatch) -> None:
    monkeypatch.setattr("requests.get", lambda *args, **kwargs: _FakeResponse([]))

    price = _model().get_price("wheat", district="Pune", state="Maharashtra")

    assert price["source"] == "reference"
    assert price["estimated"] is True
    assert "reference estimate" in (price["message"] or "")


def test_live_quote_is_the_median_of_the_newest_day_not_the_highest(monkeypatch) -> None:
    records = [
        {**WHEAT_DISTRICT, "market": "Pune(Khadiki)", "modal_price": 1900},
        {**WHEAT_DISTRICT, "market": "APMC Pune", "modal_price": 2650},
        {**WHEAT_DISTRICT, "market": "Pune(Pimpri)", "modal_price": 3800},
        {**WHEAT_DISTRICT, "market": "Old Mandi", "arrival_date": "01/12/2026", "modal_price": 9000},
    ]
    monkeypatch.setattr("requests.get", lambda *args, **kwargs: _FakeResponse(records))

    price = _model().get_price("wheat", district="Pune", state="Maharashtra")

    assert price["modal_price"] == 2650.0, "the highest quote is an outlier, not the market price"
    assert price["market"] == "APMC Pune"
    assert price["date"] == "2026-12-07", "older arrivals must not be quoted as today's price"


def test_live_quotes_are_cached_per_location(monkeypatch) -> None:
    calls = {"count": 0}

    def fake_get(url, params=None, headers=None, timeout=None):
        calls["count"] += 1
        return _FakeResponse([WHEAT_DISTRICT])

    monkeypatch.setattr("requests.get", fake_get)
    model = _model()

    first = model.get_price("wheat", district="Pune", state="Maharashtra")
    second = model.get_price("wheat", district="Pune", state="Maharashtra")

    assert first == second
    assert calls["count"] == 1, "repeated screens must not re-hit the API"


class _StubPriceModel:
    def __init__(self, payload: Dict[str, Any]) -> None:
        self.payload = payload
        self.calls: List[Dict[str, Any]] = []

    def get_price(self, commodity, district=None, state=None):
        self.calls.append({"commodity": commodity, "district": district, "state": state})
        return self.payload


def _live_payload(scope: str, market: str) -> Dict[str, Any]:
    return {
        "available": True,
        "estimated": False,
        "modal_price": 2800.0,
        "min_price": 2500.0,
        "max_price": 3100.0,
        "unit": "INR/quintal",
        "date": "2026-12-07",
        "source": "live",
        "market": market,
        "state": "Maharashtra",
        "scope": scope,
    }


def test_chat_quotes_the_live_mandi_instead_of_a_reference_estimate() -> None:
    bot = FarmChatbot.__new__(FarmChatbot)
    bot.price_model = _StubPriceModel(_live_payload("district", "APMC Pune"))

    response = bot._get_price_information("wheat price", district="Pune", state="Maharashtra")

    assert "Live mandi quote from APMC Pune, Maharashtra." in response["response_text"]
    assert "reference estimate" not in response["response_text"]
    assert bot.price_model.calls == [
        {"commodity": "wheat", "district": "Pune", "state": "Maharashtra"}
    ]


def test_chat_discloses_when_the_quote_came_from_another_mandi() -> None:
    bot = FarmChatbot.__new__(FarmChatbot)
    bot.price_model = _StubPriceModel(_live_payload("state", "APMC Nagpur"))

    response = bot._get_price_information("wheat price", district="Pune", state="Maharashtra")

    assert "No live quote from your district today" in response["response_text"]
    assert "APMC Nagpur" in response["response_text"]
    assert "reference estimate" not in response["response_text"]
