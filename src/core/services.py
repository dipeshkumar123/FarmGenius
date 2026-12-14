"""Lazy service singletons.

Importing the HTTP layer must be fast: the ML/LLM services are constructed on
first use inside the request path (or in the health check), not at import
time.  Each service is instantiated once per process.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_instances: dict[str, Any] = {}


def _get(name: str, factory: Callable[[], Any]) -> Any:
    instance = _instances.get(name)
    if instance is not None:
        return instance
    with _lock:
        instance = _instances.get(name)
        if instance is None:
            logger.info("Initialising service: %s", name)
            instance = factory()
            _instances[name] = instance
    return instance


def get_chatbot():
    from src.services.chatbot import FarmChatbot

    return _get("chatbot", FarmChatbot)


def get_crop_model():
    from src.services.crop_model import CropRecommendationModel

    return _get("crop_model", CropRecommendationModel)


def get_disease_model():
    from src.services.disease_model import DiseaseModel

    return _get("disease_model", DiseaseModel)


def get_price_model():
    from src.services.price_model import CommodityPriceModel

    return _get("price_model", CommodityPriceModel)


def get_weather_model():
    from src.services.weather_model import WeatherModel

    return _get("weather_model", WeatherModel)


def get_language_model():
    from src.services.language_model import LanguageModel

    return _get("language_model", LanguageModel)


def model_health() -> dict[str, bool]:
    """Return an honest health snapshot for the ML/chat features."""
    checks = {"crop": False, "disease": False, "faq": False}
    try:
        features = get_chatbot().feature_health()
        checks = {name: bool(features.get(name, False)) for name in checks}
    except Exception:  # noqa: BLE001 - health must never raise
        logger.exception("Could not determine chatbot feature health")
    return checks


def reset_service_cache() -> None:
    """Drop cached service instances (tests)."""
    with _lock:
        _instances.clear()
