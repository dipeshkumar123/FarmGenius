"""Weather tests: Open-Meteo mapping, live/synthetic switching and source labels.

The root ``network_calls`` fixture blocks outbound traffic for every test, so
``requests.get`` is replaced with a fake Open-Meteo responder here. Each test
therefore covers the parsing/mapping logic and the live-data switch, not the
network itself.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import pytest

from src.services import weather_model as wm

API = "/api"
LOCATION = "Pune, Maharashtra, India"

CURRENT: Dict[str, Any] = {
    "time": "2026-12-07T06:30",
    "temperature_2m": 24.7,
    "relative_humidity_2m": 52,
    "precipitation": 0.4,
    "weather_code": 2,  # Partly Cloudy
    "wind_speed_10m": 12.3,
    "wind_direction_10m": 225,  # SW
}

DAILY: Dict[str, List[Any]] = {
    "time": ["2026-12-07", "2026-12-08", "2026-12-09"],
    "weather_code": [0, 95, 45],
    "temperature_2m_max": [31.3, 28.0, 26.5],
    "temperature_2m_min": [19.4, 20.1, 21.0],
    "precipitation_sum": [0.0, 24.6, 0.0],
    "precipitation_probability_max": [5, 80, 10],
    "wind_speed_10m_max": [6.0, 18.4, 9.1],
    "relative_humidity_2m_mean": [55, 82, 90],
}

# The Maharashtra row is deliberately second: the district/state pair must win
# over the first geocoding hit.
GEOCODE: Dict[str, Any] = {
    "results": [
        {"name": "Pune", "latitude": 19.1, "longitude": 74.2, "admin1": "Karnataka"},
        {"name": "Pune", "latitude": 18.5, "longitude": 73.8, "admin1": "Maharashtra"},
    ]
}


def _payload(current: Optional[Dict[str, Any]] = None, daily: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "current": dict(CURRENT if current is None else current),
        "daily": dict(DAILY if daily is None else daily),
    }


class _FakeResponse:
    def __init__(self, payload: Any, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)[:400]

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._payload


def _install_open_meteo(
    monkeypatch: pytest.MonkeyPatch,
    *,
    forecast: Optional[Dict[str, Any]] = None,
    forecast_error: Optional[Exception] = None,
    geocode: Optional[Dict[str, Any]] = None,
    geocode_sequence: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Replace ``requests.get`` with a fake Open-Meteo responder."""
    calls: List[Dict[str, Any]] = []
    state = {"geocode_calls": 0}

    def fake_get(url: str, params: Optional[Dict[str, Any]] = None, timeout: Any = None) -> _FakeResponse:
        calls.append({"url": url, "params": dict(params or {})})
        if url == wm.OPEN_METEO_GEOCODE_URL:
            state["geocode_calls"] += 1
            if geocode_sequence is not None:
                index = min(state["geocode_calls"] - 1, len(geocode_sequence) - 1)
                return _FakeResponse(geocode_sequence[index])
            return _FakeResponse(GEOCODE if geocode is None else geocode)
        if url == wm.OPEN_METEO_FORECAST_URL:
            if forecast_error is not None:
                raise forecast_error
            return _FakeResponse(_payload() if forecast is None else forecast)
        raise AssertionError(f"unexpected outbound URL: {url}")

    monkeypatch.setattr(wm.requests, "get", fake_get)
    return calls


def _model(monkeypatch: pytest.MonkeyPatch, *, live: bool) -> wm.WeatherModel:
    monkeypatch.setenv("USE_LIVE_WEATHER_DATA", "true" if live else "false")
    return wm.WeatherModel()


# ---------------------------------------------------------------------------
# Open-Meteo mapping
# ---------------------------------------------------------------------------
def test_open_meteo_current_conditions_are_mapped(monkeypatch):
    calls = _install_open_meteo(monkeypatch)
    model = _model(monkeypatch, live=True)

    current = model.get_current_weather(LOCATION)

    assert current["data_source"] == "live_api"
    assert current["location"] == "Pune, Maharashtra"
    assert current["condition"] == "Partly Cloudy"
    assert current["temperature_c"] == pytest.approx(24.7)
    assert current["temperature_f"] == pytest.approx(76.5)
    assert current["humidity"] == 52
    assert current["wind_speed_kmh"] == pytest.approx(12.3)
    assert current["wind_direction"] == "SW"
    assert current["precipitation_mm"] == pytest.approx(0.4)

    geocode_call, forecast_call = calls
    assert geocode_call["params"]["name"] == "Pune"
    assert geocode_call["params"]["countryCode"] == "IN"
    # Coordinates come from the row whose admin1 matches the requested state.
    assert forecast_call["params"]["latitude"] == pytest.approx(18.5)
    assert forecast_call["params"]["longitude"] == pytest.approx(73.8)
    assert forecast_call["params"]["wind_speed_unit"] == "kmh"
    assert "temperature_2m" in forecast_call["params"]["current"]
    assert "precipitation_probability_max" in forecast_call["params"]["daily"]


def test_open_meteo_forecast_days_are_mapped(monkeypatch):
    _install_open_meteo(monkeypatch)
    model = _model(monkeypatch, live=True)

    data = model.get_weather_forecast(LOCATION, days=3)["forecast_data"]

    assert data["data_source"] == "live_api"
    days = data["forecast_days"]
    assert [day["date"] for day in days] == ["2026-12-07", "2026-12-08", "2026-12-09"]
    assert [day["condition"] for day in days] == ["Clear", "Thunderstorm", "Foggy"]
    assert [day["temp_c_max"] for day in days] == pytest.approx([31.3, 28.0, 26.5])
    assert [day["temp_c_min"] for day in days] == pytest.approx([19.4, 20.1, 21.0])
    assert [day["precipitation_mm"] for day in days] == pytest.approx([0.0, 24.6, 0.0])
    assert days[1]["precipitation_chance"] == 80
    assert days[1]["humidity"] == 82
    assert days[2]["wind_speed_kmh"] == pytest.approx(9.1)


def test_forecast_is_not_padded_with_synthetic_days(monkeypatch):
    """A shorter live forecast stays short instead of inventing extra days."""
    _install_open_meteo(monkeypatch)
    model = _model(monkeypatch, live=True)

    data = model.get_weather_forecast(LOCATION, days=5)["forecast_data"]

    assert data["data_source"] == "live_api"
    assert len(data["forecast_days"]) == 3


@pytest.mark.parametrize(
    "code,expected",
    [
        (0, "Clear"),
        (2, "Partly Cloudy"),
        (3, "Overcast"),
        (45, "Foggy"),
        (61, "Light Rain"),
        (82, "Violent Showers"),
        (96, "Thunderstorm with Hail"),
        (42, "Unknown"),
    ],
)
def test_wmo_weather_codes_map_to_labels(monkeypatch, code, expected):
    payload = _payload(current={**CURRENT, "weather_code": code})
    _install_open_meteo(monkeypatch, forecast=payload)
    model = _model(monkeypatch, live=True)

    assert model.get_current_weather(LOCATION)["condition"] == expected


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
def test_live_payload_is_cached_per_location(monkeypatch):
    calls = _install_open_meteo(monkeypatch)
    model = _model(monkeypatch, live=True)

    first = model.get_current_weather(LOCATION)
    second = model.get_current_weather(LOCATION)
    model.get_weather_forecast(LOCATION, days=3)

    assert first == second
    assert len(calls) == 2, "one geocode + one forecast request, then served from cache"

    model.get_current_weather("Nagpur, Maharashtra, India")
    assert len(calls) == 4, "a different district must fetch again"


# ---------------------------------------------------------------------------
# Synthetic fallback
# ---------------------------------------------------------------------------
def test_live_failure_falls_back_to_labelled_synthetic(monkeypatch):
    calls = _install_open_meteo(monkeypatch, forecast_error=RuntimeError("network down"))
    model = _model(monkeypatch, live=True)

    current = model.get_current_weather(LOCATION)
    forecast = model.get_weather_forecast(LOCATION, days=5)["forecast_data"]

    assert current["data_source"] == "synthetic"
    assert forecast["data_source"] == "synthetic"
    assert len(forecast["forecast_days"]) == 5
    assert all(day["temp_c_max"] >= day["temp_c_min"] for day in forecast["forecast_days"])
    assert 0 <= current["humidity"] <= 100

    # The fallback is cached, so current conditions and the forecast agree and
    # the failing endpoint is not hammered on every request.
    calls_after_first = len(calls)
    assert model.get_current_weather(LOCATION)["temperature_c"] == pytest.approx(current["temperature_c"])
    model.get_weather_forecast(LOCATION, days=5)
    assert len(calls) == calls_after_first


def test_synthetic_fallback_uses_short_cache_ttl(monkeypatch):
    _install_open_meteo(monkeypatch, forecast_error=RuntimeError("network down"))
    model = _model(monkeypatch, live=True)
    model.get_current_weather(LOCATION)

    expires_at, payload = model.weather_cache[model._get_cache_key(LOCATION)]
    remaining = expires_at - datetime.now()

    assert payload["data_source"] == "synthetic"
    assert wm.SYNTHETIC_CACHE_TTL <= model.cache_expiry
    assert timedelta(0) < remaining <= wm.SYNTHETIC_CACHE_TTL


def test_live_disabled_never_calls_the_network(monkeypatch):
    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("no outbound request may be made with live data disabled")

    monkeypatch.setattr(wm.requests, "get", fail)
    model = _model(monkeypatch, live=False)

    current = model.get_current_weather(LOCATION)
    forecast = model.get_weather_forecast(LOCATION, days=4)["forecast_data"]

    assert current["data_source"] == "synthetic"
    assert forecast["data_source"] == "synthetic"
    assert len(forecast["forecast_days"]) == 4


def test_incomplete_live_payload_falls_back(monkeypatch):
    _install_open_meteo(monkeypatch, forecast={})
    model = _model(monkeypatch, live=True)

    assert model.get_current_weather(LOCATION)["data_source"] == "synthetic"


def test_geocode_failure_is_retried_not_cached(monkeypatch):
    calls = _install_open_meteo(
        monkeypatch,
        geocode_sequence=[{"results": []}, GEOCODE],
    )
    model = _model(monkeypatch, live=True)

    assert model._geocode(LOCATION) is None
    assert model._geocode(LOCATION) is not None

    geocode_calls = [call for call in calls if call["url"] == wm.OPEN_METEO_GEOCODE_URL]
    assert len(geocode_calls) == 2, "a failed lookup must be retried, not cached"


# ---------------------------------------------------------------------------
# Route labelling
# ---------------------------------------------------------------------------
def _patch_weather_model(monkeypatch: pytest.MonkeyPatch, model: wm.WeatherModel) -> None:
    import src.routes as routes

    monkeypatch.setattr(routes, "get_weather_model", lambda: model)


def test_weather_endpoint_reports_live_source(client, monkeypatch):
    _install_open_meteo(monkeypatch)
    _patch_weather_model(monkeypatch, _model(monkeypatch, live=True))

    response = client.get(
        f"{API}/weather",
        params={"district": "Pune", "state": "Maharashtra", "days": 3},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source"] == "live"
    assert body["location"] == {"district": "Pune", "state": "Maharashtra"}
    assert body["current"] == {
        "temp_c": 24.7,
        "humidity": 52,
        "condition": "Partly Cloudy",
        "wind_kmh": 12.3,
        "precipitation_mm": 0.4,
    }
    assert len(body["forecast"]) == 3
    assert body["forecast"][1] == {
        "date": "2026-12-08",
        "max_temp": 28.0,
        "min_temp": 20.1,
        "rainfall_mm": 24.6,
        "wind_kmh": 18.4,
    }
    assert any("Heavy rain" in advisory for advisory in body["advisories"])


def test_weather_endpoint_reports_synthetic_when_live_fails(client, monkeypatch):
    _install_open_meteo(monkeypatch, forecast_error=RuntimeError("network down"))
    _patch_weather_model(monkeypatch, _model(monkeypatch, live=True))

    response = client.get(
        f"{API}/weather",
        params={"district": "Pune", "state": "Maharashtra", "days": 5},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source"] == "synthetic"
    assert len(body["forecast"]) == 5
    assert body["advisories"], "a synthetic forecast must still explain conditions"


# ---------------------------------------------------------------------------
# Location words
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "query,expected",
    [
        ("will it rain tomorrow in Pune", "Pune, India"),
        ("weather forecast for the next 3 days", LOCATION),
        ("will it rain tomorrow", LOCATION),
        ("weather in Nashik today", "Nashik"),
    ],
)
def test_location_extraction_ignores_time_and_weather_words(monkeypatch, query, expected):
    """A question about tomorrow must not look up the place "tomorrow"."""
    model = _model(monkeypatch, live=False)

    assert model._extract_location_from_query(query, default_location=LOCATION) == expected
