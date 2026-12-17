"""Async HTTP client for the local Roamly API, used by the MCP server's tools.

Every failure becomes a `RoamlyAPIError` with a short code and a message that is safe
to show to an MCP client:

- The API's own errors keep its `error.code` and `error.message` (they never contain
  keys, local paths, or exception text; see `roamly.web.api`).
- Other non-2xx answers (for example from nginx when the API is down) become
  `api_error` with the status code only; their bodies are never shown.
- Connection failures and timeouts become `api_unreachable` and `api_timeout`.
- Redirects are never followed (`unexpected_redirect`), so a request cannot leave the
  configured loopback origin; proxy settings from the environment are ignored for the
  same reason.

The client sends no credentials: the API key stays with the API process.
"""

import logging
import re
from typing import Any, Self

import httpx

from roamly.mcp_server.config import MCPConfig

logger = logging.getLogger(__name__)

USER_AGENT = "roamly-mcp/0.1"
MAX_MESSAGE_CHARS = 500

# Paths are built by the server's own tools, from validated values; anything else is a
# programming error, refused before a request is made.
_API_PATH = re.compile(r"\A/api(?:/[A-Za-z0-9._~-]+)+\Z")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")


class RoamlyAPIError(Exception):
    """A failed request to the Roamly API. `code` and `message` are safe to show."""

    def __init__(self, code: str, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "status_code": self.status_code}


class RoamlyClient:
    """One shared `httpx.AsyncClient` for the configured API origin."""

    def __init__(self, config: MCPConfig, *, transport: httpx.AsyncBaseTransport | None = None):
        self.api_url = config.api_url
        self._client = httpx.AsyncClient(
            base_url=config.api_url,
            timeout=config.timeout_seconds,
            follow_redirects=False,
            trust_env=False,  # no HTTP(S)_PROXY, netrc, or other environment settings
            headers={"Accept": "application/json", "User-Agent": USER_AGENT},
            transport=transport,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def get_json(self, path: str) -> dict[str, Any]:
        return _json_object(await self._request("GET", path))

    async def post_json(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        return _json_object(await self._request("POST", path, body))

    async def put_json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return _json_object(await self._request("PUT", path, body))

    async def get_text(self, path: str) -> str:
        return (await self._request("GET", path)).text

    async def _request(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> httpx.Response:
        if not _API_PATH.match(path) or ".." in path:
            raise ValueError(f"not a Roamly API path: {path!r}")
        try:
            response = await self._client.request(method, path, json=body)
        except httpx.TimeoutException as exc:
            raise RoamlyAPIError(
                "api_timeout", f"The Roamly API at {self.api_url} did not answer in time."
            ) from exc
        except httpx.TransportError as exc:
            # Connection refused, DNS, reset, protocol errors: all mean "not reachable".
            logger.warning("Roamly API request failed: %s", type(exc).__name__)
            raise RoamlyAPIError(
                "api_unreachable",
                f"The Roamly API is not reachable at {self.api_url}. Start it with "
                "`docker compose up` (or `uv run roamly-web` and "
                "ROAMLY_API_URL=http://127.0.0.1:8000).",
            ) from exc
        if response.is_redirect:
            raise RoamlyAPIError(
                "unexpected_redirect",
                "The Roamly API answered with a redirect, which is not followed.",
                response.status_code,
            )
        if not response.is_success:
            raise _api_error(response)
        return response


def _api_error(response: httpx.Response) -> RoamlyAPIError:
    """The API's own {"error": {"code", "message"}}, or a generic error by status."""
    status = response.status_code
    try:
        error = response.json().get("error")
        code, message = error["code"], error["message"]
    except (ValueError, AttributeError, TypeError, KeyError):
        code = message = None
    if isinstance(code, str) and isinstance(message, str) and code and message:
        return RoamlyAPIError(_clean(code, 64), _clean(message, MAX_MESSAGE_CHARS), status)
    return RoamlyAPIError("api_error", f"The Roamly API answered with HTTP {status}.", status)


def _json_object(response: httpx.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:  # includes JSONDecodeError and bad encodings
        data = None
    if not isinstance(data, dict):
        raise RoamlyAPIError(
            "invalid_response",
            "The Roamly API answered with an unexpected response.",
            response.status_code,
        )
    return data


def _clean(text: str, limit: int) -> str:
    text = _CONTROL.sub(" ", text).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"
