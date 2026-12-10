"""Provider-independent interface for structured LLM calls."""

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel


class LLMError(Exception):
    """Base class for failed LLM calls."""


class LLMAPIError(LLMError):
    """The request did not succeed: network failure, timeout, or HTTP error status."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMResponseError(LLMError):
    """The response was received but is unusable: empty, truncated, invalid JSON,
    or not matching the requested schema."""


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported for one LLM call."""

    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class StructuredResponse[T: BaseModel]:
    """A validated LLM output together with its token usage."""

    output: T
    usage: TokenUsage


class LLMClient(Protocol):
    """Anything that can answer a prompt with an instance of a Pydantic model.

    Implementations must return output validated against `response_model`, and
    raise `LLMError` instead of returning partial or empty output on failure.
    Untrusted content belongs in `user_prompt`, never in `system_prompt`.
    """

    def complete_structured[T: BaseModel](
        self, *, system_prompt: str, user_prompt: str, response_model: type[T]
    ) -> StructuredResponse[T]: ...


# --- Native tool (function) calling ------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    """A function the model may call: name, description, and JSON Schema of arguments."""

    name: str
    description: str
    parameters: dict[str, Any]

    def as_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ToolCall:
    """One tool call requested by the model. `arguments` is the raw JSON text, unvalidated."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ToolTurn:
    """One assistant turn of a tool-use conversation."""

    content: str | None
    tool_calls: list[ToolCall]
    usage: TokenUsage = TokenUsage()

    def as_message(self) -> dict[str, Any]:
        """The assistant message to send back in the next request."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in self.tool_calls
            ]
        return message


class ToolCallingClient(Protocol):
    """An LLM that supports native tool calling over a chat message list.

    `messages` use the OpenAI chat format (system, user, assistant with `tool_calls`,
    and `tool` messages with `tool_call_id`). Raises `LLMError` on failure.
    """

    def complete_with_tools(
        self, *, messages: list[dict[str, Any]], tools: Sequence[ToolSpec]
    ) -> ToolTurn: ...


class LLMUsage(BaseModel):
    """LLM use of one pipeline step, saved with its output file.

    `api_calls` and the token counts cover requests sent to the provider only;
    responses served from a step's cache are counted in `cache_hits` and add no
    tokens. `failed_calls` were sent but raised an error (their tokens are unknown).
    """

    api_calls: int = 0
    failed_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class UsageMeter:
    """Wraps an LLM client and counts its structured calls and their tokens.

    Tool-calling turns are passed through uncounted: the agent records them in its
    traces. Cache hits never reach the client, so they are not counted here.
    """

    def __init__(self, client: Any) -> None:
        self.client = client
        self.usage = LLMUsage()

    @property
    def settings(self) -> Any:
        return self.client.settings

    def complete_structured[T: BaseModel](
        self, *, system_prompt: str, user_prompt: str, response_model: type[T]
    ) -> StructuredResponse[T]:
        try:
            response = self.client.complete_structured(
                system_prompt=system_prompt, user_prompt=user_prompt, response_model=response_model
            )
        except Exception:
            self.usage.failed_calls += 1
            raise
        self.usage.api_calls += 1
        self.usage.input_tokens += response.usage.input_tokens
        self.usage.output_tokens += response.usage.output_tokens
        return response

    def complete_with_tools(
        self, *, messages: list[dict[str, Any]], tools: Sequence[ToolSpec]
    ) -> ToolTurn:
        return self.client.complete_with_tools(messages=messages, tools=tools)  # type: ignore[no-any-return]


@dataclass(frozen=True)
class LLMCall:
    """The arguments of one call made to `FakeLLMClient`."""

    system_prompt: str
    user_prompt: str
    response_model: type[BaseModel]


@dataclass
class FakeLLMClient:
    """Test double that returns predefined outputs in order and records calls."""

    outputs: list[BaseModel]
    calls: list[LLMCall] = field(default_factory=list)
    # Tool-calling turns, returned in order by `complete_with_tools`.
    turns: list[ToolTurn | Exception] = field(default_factory=list)
    # The messages and tool names of each `complete_with_tools` call (copied).
    tool_requests: list[tuple[list[dict[str, Any]], list[str]]] = field(default_factory=list)

    def complete_structured[T: BaseModel](
        self, *, system_prompt: str, user_prompt: str, response_model: type[T]
    ) -> StructuredResponse[T]:
        self.calls.append(LLMCall(system_prompt, user_prompt, response_model))
        if len(self.calls) > len(self.outputs):
            raise RuntimeError("FakeLLMClient has no more predefined outputs")
        output = self.outputs[len(self.calls) - 1]
        if not isinstance(output, response_model):
            raise TypeError(
                f"Expected {response_model.__name__}, "
                f"but the next predefined output is {type(output).__name__}"
            )
        return StructuredResponse(output=output, usage=TokenUsage())

    def complete_with_tools(
        self, *, messages: list[dict[str, Any]], tools: Sequence[ToolSpec]
    ) -> ToolTurn:
        self.tool_requests.append((copy.deepcopy(messages), [t.name for t in tools]))
        if len(self.tool_requests) > len(self.turns):
            raise RuntimeError("FakeLLMClient has no more predefined tool turns")
        turn = self.turns[len(self.tool_requests) - 1]
        if isinstance(turn, Exception):
            raise turn
        return turn
