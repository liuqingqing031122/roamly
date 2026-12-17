"""ROAMLY_API_URL validation of the MCP server: loopback HTTP origins only."""

import pytest

from roamly.mcp_server.config import (
    DEFAULT_API_URL,
    ConfigError,
    MCPConfig,
    load_config,
    parse_api_url,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("http://127.0.0.1:8080", "http://127.0.0.1:8080"),
        ("http://127.0.0.1:8080/", "http://127.0.0.1:8080"),
        ("  http://localhost:8000  ", "http://localhost:8000"),
        ("HTTP://LOCALHOST:8000", "http://localhost:8000"),
        ("http://127.0.0.1", "http://127.0.0.1:80"),
    ],
)
def test_loopback_origins_are_accepted_and_normalized(value: str, expected: str) -> None:
    assert parse_api_url(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        # other schemes
        "https://127.0.0.1:8080",
        "ftp://127.0.0.1",
        "file:///etc/passwd",
        "127.0.0.1:8080",
        "//127.0.0.1:8080",
        # other hosts, and other spellings of loopback
        "http://example.com",
        "http://192.168.1.10:8080",
        "http://0.0.0.0:8080",
        "http://[::1]:8080",
        "http://127.1:8080",
        "http://127.0.0.2:8080",
        "http://2130706433:8080",
        "http://localhost.:8080",
        "http://localhost.example.com:8080",
        "http://127.0.0.1.nip.io:8080",
        # credentials, which could also hide the real host
        "http://user:pass@127.0.0.1:8080",
        "http://127.0.0.1:8080@example.com",
        "http://example.com#@127.0.0.1",
        # paths, queries, fragments, encodings
        "http://127.0.0.1:8080/api",
        "http://127.0.0.1:8080/?x=1",
        "http://127.0.0.1:8080?",
        "http://127.0.0.1:8080#top",
        "http://127.0.0.1%3A8080",
        "http://127.0.0.1:8080\\@example.com",
        # whitespace and control characters inside
        "http://127.0.0.1 :8080",
        "http://127.0.0.1\n:8080",
        "http://127.0.0.1:8080\r\nX: y",
        # bad ports
        "http://127.0.0.1:0",
        "http://127.0.0.1:99999",
        "http://127.0.0.1:80a",
        "http://127.0.0.1:8080:9090",
    ],
)
def test_unsafe_or_non_loopback_urls_are_refused(value: str) -> None:
    with pytest.raises(ConfigError, match="ROAMLY_API_URL"):
        parse_api_url(value)


def test_default_is_the_docker_frontend() -> None:
    assert load_config({}) == MCPConfig(api_url=DEFAULT_API_URL)
    assert load_config({}).api_url == "http://127.0.0.1:8080"


def test_environment_value_is_used_and_an_empty_one_is_an_error() -> None:
    assert load_config({"ROAMLY_API_URL": "http://localhost:8000"}).api_url == (
        "http://localhost:8000"
    )
    with pytest.raises(ConfigError, match="empty"):
        load_config({"ROAMLY_API_URL": ""})


def test_errors_do_not_echo_the_value() -> None:
    secret_looking = "http://user:hunter2@example.com"
    with pytest.raises(ConfigError) as info:
        parse_api_url(secret_looking)
    assert "hunter2" not in str(info.value)
