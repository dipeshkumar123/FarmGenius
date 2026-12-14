"""Compatibility shim: re-exports the aggregated router and service getters.

Endpoint implementations live in ``src.routers``. This module is kept so that
existing imports (``from src.routes import router``) and test monkeypatches
(``src.routes.get_weather_model`` etc.) keep working.
"""
from __future__ import annotations

from src.routers.main import *  # noqa: F401,F403
from src.routers.main import router  # noqa: F401
from src.core.services import (  # noqa: F401
    get_chatbot,
    get_crop_model,
    get_disease_model,
    get_language_model,
    get_price_model,
    get_weather_model,
)
