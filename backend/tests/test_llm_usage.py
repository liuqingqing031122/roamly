"""Recorded LLM usage of evidence extraction and verification, and BM25 vs agent order."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from test_agent import HOURS, HOURS_CHUNK, evidence, run, submit
from test_run_pipeline import Harness, ScriptedLLM, load

from roamly.evidence_cli import EvidenceFile
from roamly.llm import (
    FakeLLMClient,
    LLMAPIError,
    LLMUsage,
    StructuredResponse,
    TokenUsage,
    ToolTurn,
    UsageMeter,
)
from roamly.verification_cli import VerificationFile


class CountingLLM(ScriptedLLM):
    """ScriptedLLM that reports 100 input and 10 output tokens per call."""

    def complete_structured[T: BaseModel](
        self, *, system_prompt: str, user_prompt: str, response_model: type[T]
    ) -> StructuredResponse[T]:
        response = super().complete_structured(
            system_prompt=system_prompt, user_prompt=user_prompt, response_model=response_model
        )
        return StructuredResponse(output=response.output, usage=TokenUsage(100, 10))


@pytest.fixture(autouse=True)
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def usages(run_dir: Path) -> tuple[LLMUsage | None, LLMUsage | None]:
    return (
        load(run_dir / "evidence.json", EvidenceFile).usage,
        load(run_dir / "verification.json", VerificationFile).usage,
    )


def test_real_calls_and_cache_hits_are_counted_apart(tmp_path: Path) -> None:
    first = Harness(llm=CountingLLM())
    first.run(tmp_path / "first")

    # 3 fetched pages: one evidence call each; 4 claims with evidence: one verdict each.
    assert usages(tmp_path / "first") == (
        LLMUsage(api_calls=3, input_tokens=300, output_tokens=30),
        LLMUsage(api_calls=4, input_tokens=400, output_tokens=40),
    )
    assert any("LLM: 3 API calls, 0 cache hits; 300 input / 30" in line for line in first.lines)

    # The same inputs again: every response comes from the caches, no new usage.
    second = Harness(llm=CountingLLM())
    second.run(tmp_path / "second")
    assert usages(tmp_path / "second") == (LLMUsage(cache_hits=3), LLMUsage(cache_hits=4))
    assert second.llm.calls == []  # no API call at all: every step is cached


def test_without_cache_every_call_is_new(tmp_path: Path) -> None:
    Harness(llm=CountingLLM()).run(tmp_path / "a", use_cache=False)
    Harness(llm=CountingLLM()).run(tmp_path / "b", use_cache=False)

    evidence, verification = usages(tmp_path / "b")
    assert evidence is not None and (evidence.api_calls, evidence.cache_hits) == (3, 0)
    assert verification is not None and verification.api_calls == 4


def test_failed_calls_are_counted_without_tokens(tmp_path: Path) -> None:
    llm = CountingLLM(fail={"claim-3": LLMAPIError("down", status_code=503)})
    Harness(llm=llm).run(tmp_path / "run")

    _, verification = usages(tmp_path / "run")
    assert verification == LLMUsage(api_calls=3, failed_calls=1, input_tokens=300, output_tokens=30)


def test_files_without_usage_still_load(tmp_path: Path) -> None:
    Harness().run(tmp_path / "run")
    path = tmp_path / "run" / "verification.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("usage")
    data["evidence"].pop("usage")

    old = VerificationFile.model_validate(data)
    assert old.usage is None and old.evidence.usage is None


def test_meter_counts_structured_calls_only() -> None:
    turn = ToolTurn(content="done", tool_calls=[], usage=TokenUsage(50, 5))
    client = FakeLLMClient(outputs=[evidence("claim-1")], turns=[turn])
    meter = UsageMeter(client)

    meter.complete_with_tools(messages=[], tools=[])
    meter.complete_structured(
        system_prompt="s", user_prompt="u", response_model=type(evidence("claim-1"))
    )

    assert meter.usage == LLMUsage(api_calls=1)  # the fake reports no tokens
    assert len(client.tool_requests) == 1


# --- BM25 rank vs the agent's order ---------------------------------------------------


def test_fixed_retrieval_ranks_are_bm25_ranks() -> None:
    from rag_support import Site, make_fetcher, resolution

    from roamly.evidence import extract_evidence_retrieved
    from roamly.retrieval import RetrievalSettings
    from roamly.site_crawl import CrawlSettings, fetch_official_sites

    pages, _ = fetch_official_sites(
        [resolution(claim_ids=["claim-2"])], make_fetcher(Site()), CrawlSettings()
    )
    [record], _ = extract_evidence_retrieved(
        [HOURS], pages, FakeLLMClient(outputs=[evidence("claim-2")]), settings=RetrievalSettings()
    )

    assert record.retrieval is not None and record.retrieval.order == "bm25"
    assert [h.bm25_rank for h in record.retrieval.hits] == [h.rank for h in record.retrieval.hits]


def test_agent_order_keeps_the_bm25_rank() -> None:
    # Find the initial top-k, then submit it in reverse.
    probe = FakeLLMClient(outputs=[], turns=[submit(assessment="insufficient")])
    run(probe, [HOURS])
    context = probe.tool_requests[0][0][1]["content"]
    passages: list[dict[str, Any]] = json.loads(
        context.split("<context>\n")[1].split("\n</context>")[0]
    )["initial_retrieval"]["passages"]
    ids = [p["chunk_id"] for p in passages]
    assert HOURS_CHUNK in ids and len(ids) >= 2

    client = FakeLLMClient(outputs=[evidence("claim-2")], turns=[submit(*reversed(ids))])
    [record] = run(client, [HOURS])[0].claims

    trace = record.retrieval
    assert trace is not None and trace.order == "agent"
    assert [h.chunk_id for h in trace.hits] == list(reversed(ids))
    assert [h.rank for h in trace.hits] == list(range(1, len(ids) + 1))
    assert [h.bm25_rank for h in trace.hits] == list(range(len(ids), 0, -1))
    scores = [p["score"] for p in reversed(passages)]
    assert [h.score for h in trace.hits] == scores
