"""Roamly MCP server (Phase 4): a thin stdio MCP layer over the local Roamly HTTP API.

The server never runs the pipeline itself and never holds an LLM key: every operation
is an HTTP request to the running web API (`docker compose up` or `roamly-web`), which
owns the runs, their locks, and all secrets. `config` and `client` depend only on httpx;
the MCP SDK (the optional `mcp` extra) is imported by `server` alone.
"""
