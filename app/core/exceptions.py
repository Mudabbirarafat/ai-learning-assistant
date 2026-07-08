"""
Custom exception hierarchy + FastAPI exception handlers.

Keeping these separate from business logic means every service can raise a
meaningful, typed error and the API layer decides how to translate that into
an HTTP response, instead of scattering try/except + status codes everywhere.
"""
import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base class for all application-raised errors."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    default_message = "An unexpected error occurred."

    def __init__(self, message: str | None = None):
        self.message = message or self.default_message
        super().__init__(self.message)


class RoadmapNotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    default_message = "Roadmap not found."


class InvalidRequestError(AppError):
    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
    default_message = "Invalid request."


class LLMGenerationError(AppError):
    """Raised when the LLM fails to produce a usable, valid response
    after all retries are exhausted."""

    status_code = status.HTTP_502_BAD_GATEWAY
    default_message = "The AI provider failed to generate a valid response."


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        logger.warning("Handled AppError: %s (%s)", exc.message, type(exc).__name__)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": type(exc).__name__, "message": exc.message},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "InternalServerError", "message": "Something went wrong."},
        )
