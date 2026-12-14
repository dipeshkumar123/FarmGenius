"""Routers package. Endpoints live in domain modules; src.routes re-exports them."""
from src.routers.main import router

__all__ = ["router"]
