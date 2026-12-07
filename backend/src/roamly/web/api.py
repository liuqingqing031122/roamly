"""HTTP routes of the web API (M6.1), for local use on 127.0.0.1 only.

Every error has the form {"error": {"code": ..., "message": ...}}; messages are short
and safe (no exception text, traceback, API key, or local path). Requests larger than
`MAX_BODY_BYTES` are refused, and only local Host names are accepted, which also
blocks DNS rebinding from web pages.
"""

import logging
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from roamly.web.runs import ApiError, WebRuns
from roamly.web.schemas import (
    ConfirmationRequest,
    ConfirmationResponse,
    CreateRunRequest,
    CreateRunResponse,
    ErrorResponse,
    PlacesResponse,
    ResultsResponse,
    RunStatusResponse,
    SearchRequest,
    SearchResponse,
    TranslationRequest,
    TranslationResponse,
)

logger = logging.getLogger(__name__)

# A 30,000-character guide is at most ~180 kB of JSON, even with escaped characters.
MAX_BODY_BYTES = 256 * 1024
LOCAL_HOSTS = ["127.0.0.1", "localhost"]

ERRORS: dict[int | str, dict[str, Any]] = {
    code: {"model": ErrorResponse} for code in (404, 409, 413, 422, 429, 500, 502, 503)
}


def error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code, content={"error": {"code": code, "message": message}}
    )


def build_router(runs: WebRuns) -> APIRouter:
    router = APIRouter(prefix="/api", responses=ERRORS)

    @router.post("/runs", status_code=202, response_model=CreateRunResponse)
    def create_run(request: CreateRunRequest) -> CreateRunResponse:
        return runs.create(request.guide_text, request.destination)

    @router.get("/runs/{run_id}", response_model=RunStatusResponse)
    def get_run(run_id: str) -> RunStatusResponse:
        return runs.status(run_id)

    @router.get("/runs/{run_id}/places", response_model=PlacesResponse)
    def get_places(run_id: str) -> PlacesResponse:
        return runs.places(run_id)

    @router.post("/runs/{run_id}/places/{index}/search", response_model=SearchResponse)
    def search_place(run_id: str, index: int, request: SearchRequest) -> SearchResponse:
        if index < 0:
            raise ApiError(404, "place_not_found", f"There is no place {index}.")
        return runs.search(run_id, index, request.name)

    @router.put("/runs/{run_id}/confirmation", response_model=ConfirmationResponse)
    def confirm(run_id: str, request: ConfirmationRequest) -> ConfirmationResponse:
        return runs.confirm(run_id, request.decisions)

    @router.post("/runs/{run_id}/verify", status_code=202, response_model=RunStatusResponse)
    def verify(run_id: str) -> RunStatusResponse:
        return runs.verify(run_id)

    @router.post("/runs/{run_id}/retry", status_code=202, response_model=RunStatusResponse)
    def retry(run_id: str) -> RunStatusResponse:
        return runs.retry(run_id)

    @router.get("/runs/{run_id}/results", response_model=ResultsResponse)
    def results(run_id: str) -> ResultsResponse:
        return runs.results(run_id)

    @router.post("/runs/{run_id}/translations", response_model=TranslationResponse)
    def translate(run_id: str, request: TranslationRequest) -> TranslationResponse:
        return runs.translate(run_id, request.language)

    @router.get("/runs/{run_id}/report.md", response_class=PlainTextResponse)
    def report(run_id: str) -> PlainTextResponse:
        return PlainTextResponse(runs.report(run_id), media_type="text/markdown; charset=utf-8")

    return router


class BodySizeLimit:
    """Refuses request bodies over `max_bytes`, by Content-Length or while reading."""

    def __init__(self, app: Any, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Callable[[], Awaitable[MutableMapping[str, Any]]],
        send: Callable[[MutableMapping[str, Any]], Awaitable[None]],
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        too_large = error_response(413, "request_too_large", "The request is too large.")
        for name, value in scope.get("headers", []):
            if name == b"content-length" and value.isdigit() and int(value) > self.max_bytes:
                await too_large(scope, receive, send)
                return
        received = 0

        async def limited_receive() -> MutableMapping[str, Any]:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLarge:
            await too_large(scope, receive, send)


class _BodyTooLarge(Exception):
    pass


class LocalHostOnly:
    """Accepts only requests whose Host is one of `allowed_hosts` (port ignored)."""

    def __init__(self, app: Any, allowed_hosts: list[str]) -> None:
        self.app = app
        self.allowed_hosts = {host.casefold() for host in allowed_hosts}

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Callable[[], Awaitable[MutableMapping[str, Any]]],
        send: Callable[[MutableMapping[str, Any]], Awaitable[None]],
    ) -> None:
        if scope["type"] == "http":
            headers = dict(scope.get("headers", []))
            host = headers.get(b"host", b"").decode("latin-1").rsplit(":", 1)[0].casefold()
            if host not in self.allowed_hosts:
                response = error_response(400, "invalid_host", "Only local requests are accepted.")
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError) -> JSONResponse:
        return error_response(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Field locations and messages only; the submitted values are never echoed.
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'][1:]) or 'body'}: "
            f"{str(error['msg']).removeprefix('Value error, ')}"
            for error in exc.errors()
        )
        return error_response(422, "invalid_request", details or "The request is not valid.")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return error_response(exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unexpected error for %s %s", request.method, request.url.path)
        return error_response(500, "internal_error", "Internal server error.")


def add_web_api(
    app: FastAPI, runs: WebRuns | None = None, *, allowed_hosts: list[str] | None = None
) -> None:
    """Mount the API routes, error handlers, body limit, and Host check on `app`."""
    app.include_router(build_router(runs or WebRuns()))
    install_error_handlers(app)
    app.add_middleware(BodySizeLimit)
    app.add_middleware(LocalHostOnly, allowed_hosts=allowed_hosts or LOCAL_HOSTS)
