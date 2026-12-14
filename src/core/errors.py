"""Uniform error handling.

Every non-2xx response uses the documented envelope::

    {"error": {"code": "...", "message": "...", "request_id": "..."}}

and always carries the ``X-Request-ID`` response header.  Internal exception
text is never echoed to clients (only the request id allows correlating logs).
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

# Fallback mapping from HTTP status to the documented error codes.
_STATUS_CODES: dict[int, str] = {
    400: "validation_error",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    503: "insufficient_data",
}


class APIError(StarletteHTTPException):
    """HTTP error carrying an explicit documented error code."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=message, headers=headers)
        self.code = code


def get_request_id(request: Request) -> str:
    """Return the request id assigned by the middleware (or a fresh one)."""
    request_id = getattr(request.state, "request_id", None)
    if isinstance(request_id, str) and request_id:
        return request_id
    request_id = uuid.uuid4().hex
    request.state.request_id = request_id
    return request_id


def error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build a JSON error response with the documented envelope."""
    request_id = get_request_id(request)
    response_headers = {"X-Request-ID": request_id}
    if headers:
        response_headers.update(headers)
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
        headers=response_headers,
    )


def _message_from_detail(detail: Any) -> str:
    if isinstance(detail, str) and detail.strip():
        return detail
    if isinstance(detail, dict):
        value = detail.get("message")
        if isinstance(value, str) and value.strip():
            return value
    return "Request could not be completed."


def _format_validation_error(exc: RequestValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors()[:3]:
        location = [
            str(part) for part in error.get("loc", ()) if str(part) not in {"body", "query", "path", "header"}
        ]
        field = ".".join(location)
        message = str(error.get("msg", "invalid value"))
        parts.append(f"{field}: {message}" if field else message)
    summary = "; ".join(parts) if parts else "Request validation failed"
    return f"Invalid request — {summary}"


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = getattr(exc, "code", None) or _STATUS_CODES.get(exc.status_code, "internal_error")
    return error_response(request, exc.status_code, code, _message_from_detail(exc.detail), exc.headers)


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return error_response(request, 422, "validation_error", _format_validation_error(exc))


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    # Log the exception (with traceback) but never leak str(exc) to clients.
    logger.exception(
        "Unhandled exception for %s %s [request_id=%s]",
        request.method,
        request.url.path,
        get_request_id(request),
    )
    return error_response(
        request,
        500,
        "internal_error",
        "An unexpected internal error occurred. Please try again later.",
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach the shared handlers to a FastAPI application."""
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
