"""Configuration of the MCP server: the address of the local Roamly API.

ROAMLY_API_URL (default http://127.0.0.1:8080, the Docker frontend) must be a plain
HTTP origin on a loopback name: scheme `http`, host `127.0.0.1` or `localhost`, an
optional port, and at most a trailing "/". Credentials, paths, query strings,
fragments, other hosts (including other spellings of loopback addresses), whitespace,
and control characters are refused, so guide texts are only ever sent to this machine.
"""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

API_URL_ENV = "ROAMLY_API_URL"
DEFAULT_API_URL = "http://127.0.0.1:8080"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})
DEFAULT_TIMEOUT_SECONDS = 30.0

# Only the characters an http://host:port origin needs.
_ORIGIN_CHARS = re.compile(r"\A[A-Za-z0-9.:/\[\]-]+\Z")


class ConfigError(ValueError):
    """The MCP server's configuration is not acceptable. The message is safe to show."""


@dataclass(frozen=True)
class MCPConfig:
    api_url: str  # normalized origin, e.g. "http://127.0.0.1:8080"
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


def parse_api_url(value: str) -> str:
    """The normalized origin `http://<loopback host>:<port>`, or ConfigError."""
    url = value.strip()
    if not url:
        raise ConfigError(f"{API_URL_ENV} is empty.")
    if not _ORIGIN_CHARS.match(url):
        # Also catches "@" (credentials), "?", "#", "%", "\", spaces, and controls.
        raise ConfigError(
            f"{API_URL_ENV} must be a plain http://127.0.0.1:<port> or "
            "http://localhost:<port> address, without credentials, query, or fragment."
        )
    parts = urlsplit(url)
    if parts.scheme.lower() != "http":
        raise ConfigError(f"{API_URL_ENV} must use http:// (the API is only served locally).")
    host = (parts.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        raise ConfigError(f"{API_URL_ENV} must point to 127.0.0.1 or localhost.")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ConfigError(f"{API_URL_ENV} must be an origin only, without a path.")
    try:
        port = parts.port
    except ValueError as exc:
        raise ConfigError(f"{API_URL_ENV} has an invalid port.") from exc
    if port == 0:
        raise ConfigError(f"{API_URL_ENV} has an invalid port.")
    return f"http://{host}:{port or 80}"


def load_config(environ: Mapping[str, str] | None = None) -> MCPConfig:
    """The configuration from the environment (only ROAMLY_API_URL is read)."""
    env = os.environ if environ is None else environ
    raw = env.get(API_URL_ENV)
    return MCPConfig(api_url=parse_api_url(DEFAULT_API_URL if raw is None else raw))
