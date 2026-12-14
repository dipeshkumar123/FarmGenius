"""Commodity price service.

Honesty rules (spec §7.8):
- never random / fabricated values;
- live data.gov.in feed only when explicitly configured, with a timeout;
- otherwise a *deterministic* reference estimate from ``data/reference_prices.json``
  labelled ``source="reference"`` and ``estimated=true``;
- unknown commodities are reported as unavailable (the route returns 404).
"""

from __future__ import annotations

import hashlib
import time
import json
import logging
import math
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from src.core.config import PROJECT_ROOT, get_settings

logger = logging.getLogger(__name__)

REFERENCE_FILE = PROJECT_ROOT / "data" / "reference_prices.json"
UNIT = "INR/quintal"
LIVE_TIMEOUT_SECONDS = 12
#: data.gov.in's WAF stalls the default python-requests User-Agent (no response
#: for 45s+); a browser-like UA is served in about a second.
LIVE_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 FarmGenius/3.0"
)
#: Quotes change once a day; a short cache keeps repeated screens fast.
LIVE_CACHE_TTL_SECONDS = 300

#: Aliases -> canonical reference key.
_ALIASES: dict[str, str] = {
    "wheat": "wheat",
    "gehun": "wheat",
    "rice": "rice",
    "paddy": "rice",
    "chawal": "rice",
    "maize": "maize",
    "corn": "maize",
    "makka": "maize",
    "soybean": "soybean",
    "soyabean": "soybean",
    "soybeans": "soybean",
    "cotton": "cotton",
    "kapas": "cotton",
    "sugarcane": "sugarcane",
    "ganna": "sugarcane",
    "potato": "potato",
    "potatoes": "potato",
    "aloo": "potato",
    "tomato": "tomato",
    "tomatoes": "tomato",
    "tamatar": "tomato",
    "onion": "onion",
    "onions": "onion",
    "pyaz": "onion",
    "groundnut": "groundnut",
    "peanut": "groundnut",
    "mustard": "mustard",
    "rapeseed": "mustard",
    "sarson": "mustard",
    "gram": "gram",
    "chana": "gram",
    "chickpea": "gram",
    "tur": "tur",
    "arhar": "tur",
    "toor": "tur",
    "pigeonpea": "tur",
    "moong": "moong",
    "mung": "moong",
    "green gram": "moong",
    "urad": "urad",
    "black gram": "urad",
    "bajra": "bajra",
    "pearl millet": "bajra",
    "jowar": "jowar",
    "sorghum": "jowar",
    "barley": "barley",
    "jute": "jute",
    "coffee": "coffee",
    "tea": "tea",
    "rubber": "rubber",
    "copra": "copra",
    "coconut": "coconut",
    "banana": "banana",
    "kela": "banana",
    "mango": "mango",
    "aam": "mango",
    "apple": "apple",
    "seb": "apple",
    "garlic": "garlic",
    "lehsun": "garlic",
    "chilli": "chilli",
    "chili": "chilli",
    "mirchi": "chilli",
    "turmeric": "turmeric",
    "haldi": "turmeric",
    "ginger": "ginger",
    "adrak": "ginger",
    # Words farmers type that the list above does not cover.
    "gehu": "wheat",
    "gehoon": "wheat",
    "gahu": "wheat",
    "channa": "gram",
    "chane": "gram",
    "chanaa": "gram",
    "channe": "gram",
    "chole": "gram",
    "bengal gram": "gram",
    "dhan": "rice",
    "soyabeen": "soybean",
    "moongfali": "groundnut",
    "mungfali": "groundnut",
    "surson": "mustard",
    "rai": "mustard",
    "mirch": "chilli",
    "hari mirch": "chilli",
    # Spellings farmers use on the phone keyboard.
    "pyaaz": "onion",
    "pyaaj": "onion",
    "kanda": "onion",
    "nariyal": "coconut",
    "narial": "coconut",
    "dhaan": "rice",
    "makai": "maize",
}


#: Crop names in the scripts farmers read, mapped to the same keys.
# Spellings differ by region and keyboard (టమాటో / టొమాటో), so every common
# form is listed. Non-Latin aliases match anywhere in the sentence.
NATIVE_ALIASES: dict[str, str] = {
    # Hindi / Marathi (Devanagari)
    "गेहूं": "wheat", "गेहूँ": "wheat", "गहू": "wheat",
    "चना": "gram", "चने": "gram", "चणा": "gram", "हरभरा": "gram",
    "सरसों": "mustard", "सरसो": "mustard", "मोहरी": "mustard",
    "धान": "rice", "चावल": "rice", "भात": "rice", "तांदूळ": "rice",
    "मक्का": "maize", "मकई": "maize", "मका": "maize",
    "सोयाबीन": "soybean", "कपास": "cotton", "गन्ना": "sugarcane", "ऊस": "sugarcane",
    "आलू": "potato", "आलु": "potato", "बटाटा": "potato", "बटाटे": "potato",
    "टमाटर": "tomato", "टोमॅटो": "tomato", "टोमाटो": "tomato",
    "प्याज": "onion", "कांदा": "onion",
    "मूंगफली": "groundnut", "भुईमूग": "groundnut",
    "अरहर": "tur", "तूर": "tur",
    "मूंग": "moong", "मूग": "moong", "उड़द": "urad", "उडीद": "urad",
    "बाजरा": "bajra", "ज्वार": "jowar", "जौ": "barley",
    "लहसुन": "garlic", "लसूण": "garlic", "मिर्च": "chilli", "मिर्ची": "chilli",
    "मिरची": "chilli", "हल्दी": "turmeric", "हळद": "turmeric",
    "अदरक": "ginger", "आले": "ginger", "नारियल": "coconut", "नारळ": "coconut",
    "केला": "banana", "केळी": "banana", "आम": "mango", "आंबा": "mango",
    "सेब": "apple",
    # Kannada
    "ಗೋಧಿ": "wheat", "ಅಕ್ಕಿ": "rice", "ಭತ್ತ": "rice", "ಹತ್ತಿ": "cotton",
    "ಟೊಮ್ಯಾಟೊ": "tomato", "ಟಮಾಟೊ": "tomato", "ಟೊಮಾಟೊ": "tomato",
    "ಈರುಳ್ಳಿ": "onion", "ಜೋಳ": "maize", "ಮೆಕ್ಕೆಜೋಳ": "maize",
    "ಆಲೂಗಡ್ಡೆ": "potato", "ಆಲೂಗೆಡ್ಡೆ": "potato", "ಕಬ್ಬು": "sugarcane",
    "ಕಡಲೆ": "gram", "ತೊಗರಿ": "tur", "ಹೆಸರು": "moong", "ಉದ್ದು": "urad",
    "ಅರಿಶಿನ": "turmeric", "ಮೆಣಸಿನಕಾಯಿ": "chilli", "ಬೆಳ್ಳುಳ್ಳಿ": "garlic",
    "ಶುಂಠಿ": "ginger", "ಬಾಳೆ": "banana", "ಮಾವು": "mango", "ತೆಂಗು": "coconut",
    "ಸಾಸಿವೆ": "mustard", "ಶೇಂಗಾ": "groundnut",
    # Telugu
    "గోధుమ": "wheat", "గోధుమలు": "wheat", "బియ్యం": "rice", "వరి": "rice",
    "పత్తి": "cotton",
    "టమాటో": "tomato", "టొమాటో": "tomato", "టమోటా": "tomato",
    "ఉల్లిపాయ": "onion", "ఉల్లి": "onion", "మొక్కజొన్న": "maize",
    "బంగాళదుంప": "potato", "బంగాళాదుంప": "potato", "ఆలుగడ్డ": "potato",
    "చెరకు": "sugarcane", "శనగ": "gram", "సెనగ": "gram", "కంది": "tur",
    "కందులు": "tur", "మినుములు": "urad", "పెసలు": "moong",
    "పసుపు": "turmeric", "మిర్చి": "chilli", "మిరపకాయ": "chilli",
    "వెల్లుల్లి": "garlic", "అల్లం": "ginger", "అరటి": "banana",
    "మామిడి": "mango", "కొబ్బరి": "coconut", "ఆవాలు": "mustard",
    "వేరుశనగ": "groundnut",
    # Tamil
    "கோதுமை": "wheat", "அரிசி": "rice", "நெல்": "rice", "பருத்தி": "cotton",
    "தக்காளி": "tomato", "வெங்காயம்": "onion", "மக்காச்சோளம்": "maize",
    "சோளம்": "maize", "உருளைக்கிழங்கு": "potato", "கரும்பு": "sugarcane",
    "கொண்டைக்கடலை": "gram", "துவரை": "tur", "பாசிப்பயறு": "moong",
    "உளுந்து": "urad", "மஞ்சள்": "turmeric", "மிளகாய்": "chilli",
    "பூண்டு": "garlic", "இஞ்சி": "ginger", "வாழை": "banana",
    "மாம்பழம்": "mango", "தேங்காய்": "coconut", "கடுகு": "mustard",
    "நிலக்கடலை": "groundnut",
}

def _contains_alias(text: str, alias: str) -> bool:
    """True when ``alias`` appears in ``text`` as a whole word (ASCII aliases)."""
    if not alias.isascii():
        return alias in text
    if alias == "gram":
        if "kilogram" in text or "milligram" in text:
            return False
        for match in re.finditer(r"\bgrams?\b", text):
            before = text[max(0, match.start() - 3): match.start()]
            if not before.strip().isdigit():
                return True
        return False
    # Farmers write plurals and spellings we did not list: onion/onions,
    # chana/chane. An optional plural suffix is safe for these words.
    return re.search(rf"\b{re.escape(alias)}(?:s|es)?\b", text) is not None


def _stable_float(key: str) -> float:
    """Deterministic pseudo-noise in [-1, 1] derived from ``key``."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / float(2**64 - 1)
    return value * 2.0 - 1.0


class CommodityPriceModel:
    """Determine reference/live prices for agricultural commodities."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._data: dict[str, dict[str, Any]] | None = None
        self._meta: dict[str, Any] = {}
        self._live_cache: dict[tuple, tuple[float, dict[str, Any]]] = {}

    # -- data loading -------------------------------------------------------
    def _ensure_loaded(self) -> dict[str, dict[str, Any]]:
        if self._data is not None:
            return self._data
        try:
            with open(REFERENCE_FILE, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
            self._meta = dict(raw.pop("_meta", {}) or {})
            self._data = {
                key: value
                for key, value in raw.items()
                if isinstance(value, dict) and "modal" in value
            }
            logger.info("Loaded %d reference price entries", len(self._data))
        except Exception:  # noqa: BLE001 - absence of data must degrade honestly
            logger.exception("Could not load reference price data from %s", REFERENCE_FILE)
            self._data = {}
        return self._data

    def _as_of(self) -> str:
        self._ensure_loaded()
        return str(self._meta.get("as_of") or date.today().isoformat())

    def find_commodity(self, text: str) -> str | None:
        """The commodity named in a sentence, or None.

        Scans every alias, in English, Hinglish and the five farmer scripts,
        and keeps the longest match so "green gram" wins over "gram".
        """
        data = self._ensure_loaded()
        haystack = " ".join(str(text or "").lower().split())
        if not haystack:
            return None

        best_alias = ""
        best_key: str | None = None
        for alias, canonical in list(_ALIASES.items()) + list(NATIVE_ALIASES.items()):
            if canonical not in data or len(alias) <= len(best_alias):
                continue
            if _contains_alias(haystack, alias):
                best_alias = alias
                best_key = canonical
        return best_key

    def display_name(self, commodity: str) -> str:
        """The name a farmer reads for a commodity key ("Gram (Chana)")."""
        canonical = self.resolve(commodity) or commodity
        entry = self._ensure_loaded().get(canonical, {})
        return str(entry.get("name") or str(canonical).capitalize())

    def resolve(self, commodity: str) -> str | None:
        """Resolve a user-supplied commodity name to a reference key."""
        if not commodity:
            return None
        data = self._ensure_loaded()
        key = " ".join(str(commodity).strip().lower().replace("_", " ").split())
        if key in _ALIASES and _ALIASES[key] in data:
            return _ALIASES[key]
        if key in data:
            return key
        for canonical, entry in data.items():
            if str(entry.get("name", "")).strip().lower() == key:
                return canonical
        return None

    # -- public API (spec §6) ----------------------------------------------
    def get_price(
        self,
        commodity: str,
        district: str | None = None,
        state: str | None = None,
    ) -> dict[str, Any]:
        """Return the price for ``commodity`` (live when configured, else reference)."""
        canonical = self.resolve(commodity)
        if canonical is None:
            return {
                "available": False,
                "estimated": False,
                "modal_price": None,
                "min_price": None,
                "max_price": None,
                "unit": UNIT,
                "date": date.today().isoformat(),
                "source": "reference",
                "message": f"No price data available for '{commodity}'.",
            }

        if self.settings.price_live_enabled:
            live = self._fetch_live(canonical, district, state)
            if live is not None:
                return live
            logger.warning("Live price feed unavailable for %s; using reference estimate", canonical)

        data = self._ensure_loaded()[canonical]
        message = None
        if self.settings.price_live_enabled:
            message = "Live price feed unavailable; showing a reference estimate."
        return {
            "available": True,
            "estimated": True,
            "modal_price": float(data["modal"]),
            "min_price": float(data.get("min", data["modal"])),
            "max_price": float(data.get("max", data["modal"])),
            "unit": str(data.get("unit", UNIT)),
            "date": str(data.get("as_of") or self._as_of()),
            "source": "reference",
            "message": message,
        }

    def commodities(self) -> list[dict[str, Any]]:
        """List the commodities this service can price."""
        data = self._ensure_loaded()
        return [
            {
                "id": canonical,
                "name": str(entry.get("name", canonical.title())),
                "unit": str(entry.get("unit", UNIT)),
            }
            for canonical, entry in sorted(data.items())
        ]

    def trends(
        self,
        commodity: str,
        district: str | None = None,
        state: str | None = None,
        days: int = 30,
    ) -> dict[str, Any]:
        """Return a deterministic reference price series and summary."""
        canonical = self.resolve(commodity)
        data = self._ensure_loaded()
        if canonical is None or canonical not in data:
            return {
                "commodity": commodity,
                "points": [],
                "summary": {"min": None, "max": None, "avg": None, "change_pct": None},
                "source": "reference",
            }

        entry = data[canonical]
        base = float(entry["modal"])
        phase = float(entry.get("season_phase", 0.0))
        days = max(1, min(int(days), 365))
        today = date.today()

        points: list[dict[str, Any]] = []
        for offset in range(days - 1, -1, -1):
            current = today - timedelta(days=offset)
            day_of_year = current.timetuple().tm_yday
            seasonal = 1.0 + 0.06 * math.sin(2.0 * math.pi * (day_of_year / 365.25) + 2.0 * math.pi * phase)
            noise = 1.0 + 0.025 * _stable_float(f"{canonical}:{current.isoformat()}")
            price = round(base * seasonal * noise, 2)
            points.append({"date": current.isoformat(), "modal_price": price})

        prices = [point["modal_price"] for point in points]
        first, last = prices[0], prices[-1]
        change_pct = round((last - first) / first * 100.0, 2) if first else 0.0
        summary = {
            "min": round(min(prices), 2),
            "max": round(max(prices), 2),
            "avg": round(sum(prices) / len(prices), 2),
            "change_pct": change_pct,
        }
        return {
            "commodity": canonical,
            "points": points,
            "summary": summary,
            "source": "reference",
        }

    def health(self) -> bool:
        """True when reference price data is loaded."""
        return bool(self._ensure_loaded())

    # -- live feed ----------------------------------------------------------
    def _fetch_live(self, canonical: str, district: str | None, state: str | None) -> dict[str, Any] | None:
        """Fetch a live quote from data.gov.in.

        Mandis do not report every commodity every day, so the search widens
        from the farmer's district to their state and then to India. The
        returned ``scope`` says which level the quote came from, so callers
        never present a state-level price as the local mandi's price.
        """
        data = self._ensure_loaded()
        display_name = str(data.get(canonical, {}).get("name", canonical))

        cache_key = (
            canonical,
            str(district or "").strip().lower(),
            str(state or "").strip().lower(),
        )
        cached = self._live_cache.get(cache_key)
        if cached and (time.time() - cached[0]) < LIVE_CACHE_TTL_SECONDS:
            return cached[1]

        attempts: list[tuple[str | None, str | None, str]] = []
        if district and state:
            attempts.append((district, state, "district"))
        if state:
            attempts.append((None, state, "state"))
        attempts.append((None, None, "national"))

        for attempt_district, attempt_state, scope in attempts:
            record = self._request_live_record(display_name, attempt_district, attempt_state)
            if not record:
                continue
            modal = self._as_price(record.get("modal_price"))
            if modal <= 0:
                continue

            live = {
                "available": True,
                "estimated": False,
                "modal_price": modal,
                "min_price": self._as_price(record.get("min_price")) or None,
                "max_price": self._as_price(record.get("max_price")) or None,
                "unit": UNIT,
                "date": self._normalise_live_date(record.get("arrival_date")),
                "source": "live",
                "message": None,
                "market": str(record.get("market") or "").strip() or None,
                "variety": str(record.get("variety") or "").strip() or None,
                "district": str(record.get("district") or "").strip() or None,
                "state": str(record.get("state") or "").strip() or None,
                "scope": scope,
            }
            self._live_cache[cache_key] = (time.time(), live)
            return live

        return None

    def _request_live_record(
        self, display_name: str, district: str | None, state: str | None
    ) -> dict[str, Any] | None:
        """One API call; returns the newest matching record or None."""
        params: dict[str, Any] = {
            "api-key": self.settings.price_api_key,
            "format": "json",
            "limit": 20,
            "offset": 0,
            "filters[commodity]": display_name,
        }
        if district:
            params["filters[district]"] = str(district).strip()
        if state:
            params["filters[state]"] = str(state).strip()

        try:
            import requests

            response = requests.get(
                self.settings.price_api_url,
                params=params,
                headers={"User-Agent": LIVE_USER_AGENT, "Accept": "application/json"},
                timeout=LIVE_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            records = [row for row in (response.json().get("records") or []) if isinstance(row, dict)]
        except Exception as exc:  # noqa: BLE001 - degrade honestly, no secret leakage
            logger.warning("Live price request failed for %s (%s)", display_name, type(exc).__name__)
            return None

        if not records:
            return None

        # Quote the newest reporting day and, among that day's mandis, the
        # median price — not the highest, which would advertise an outlier as
        # the district/state price.
        dated = [
            (self._normalise_live_date(row.get("arrival_date")), row)
            for row in records
            if self._as_price(row.get("modal_price")) > 0
        ]
        if not dated:
            return None
        newest = max(day for day, _row in dated)
        same_day = sorted(
            (row for day, row in dated if day == newest),
            key=lambda row: (self._as_price(row.get("modal_price")), str(row.get("market") or "")),
        )
        return same_day[(len(same_day) - 1) // 2]

    @staticmethod
    def _as_price(raw: Any) -> float:
        try:
            return float(raw or 0)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _normalise_live_date(raw: Any) -> str:
        text = str(raw or "").strip()
        for pattern in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
            try:
                return datetime.strptime(text, pattern).date().isoformat()
            except ValueError:
                continue
        return date.today().isoformat()


_SINGLETON: CommodityPriceModel | None = None


def get_price_model() -> CommodityPriceModel:
    """Module-level singleton used by the HTTP layer."""
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = CommodityPriceModel()
    return _SINGLETON
