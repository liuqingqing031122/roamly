"""Settings and trace records of the evidence agent (Phase 2).

Kept apart from `agent.py` so that `evidence.py` can store a trace on each claim
without importing the agent loop.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AgentSettings(BaseModel):
    """Limits of the evidence agent; recorded in `evidence.json`.

    Each field can be overridden with ROAMLY_AGENT_<FIELD> (`agent_settings_from_env`).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Per claim.
    max_iterations: int = Field(default=6, ge=1, le=20)  # LLM turns
    max_tool_calls: int = Field(default=10, ge=1, le=50)
    max_invalid_calls: int = Field(default=3, ge=1, le=10)  # unknown tools, bad arguments
    max_tokens_per_claim: int = Field(default=30_000, ge=1_000)
    claim_time_budget_seconds: float = Field(default=90.0, gt=0, le=900)
    max_selected_chunks: int = Field(default=5, ge=1, le=10)
    max_result_chars: int = Field(default=4_000, ge=500, le=20_000)  # per tool result
    # Per place: pages the agent may fetch beyond those of step 4, and their depth.
    max_pages_per_place: int = Field(default=3, ge=0, le=10)
    max_depth: int = Field(default=2, ge=1, le=3)
    # Per run.
    max_run_tokens: int = Field(default=300_000, ge=1_000)
    # Optional prices (USD per million tokens) for a cost estimate; None: no estimate.
    input_price_per_mtok: float | None = Field(default=None, ge=0)
    output_price_per_mtok: float | None = Field(default=None, ge=0)


ToolStatus = Literal["ok", "error", "duplicate"]  # duplicate: repeated call, result reused
StopReason = Literal[
    "submitted",  # the agent submitted its chunk selection
    "no_submit",  # the model answered without calling a tool
    "iteration_limit",
    "tool_call_limit",
    "invalid_calls",
    "time_budget",
    "token_budget",
    "run_token_budget",  # the run's token budget was used up before or during this claim
    "llm_error",
]


class AgentToolCall(BaseModel):
    """One tool call the model requested and what happened to it."""

    iteration: int
    # The id the provider gave the call in its native `tool_calls` (e.g. "call_..."),
    # which shows the call came from function calling and not from parsed text.
    call_id: str = ""
    name: str
    arguments: dict[str, Any] | str  # the raw text when it is not a JSON object
    status: ToolStatus
    error: str | None = None
    result: str  # the JSON text returned to the model (bounded)


class AgentTrace(BaseModel):
    """How the agent gathered evidence for one claim, to reproduce and debug it."""

    outcome: Literal["agent", "fallback"]  # fallback: fixed multi-page RAG was used
    stop_reason: StopReason
    error: str | None = None
    iterations: int
    tool_calls: list[AgentToolCall]
    pages_fetched: list[str]  # final URLs fetched by the agent for this claim
    selected_chunk_ids: list[str]
    assessment: Literal["sufficient", "insufficient"] | None = None
    note: str | None = None
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float | None = None
