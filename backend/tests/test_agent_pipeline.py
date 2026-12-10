"""Agent mode in the end-to-end run, the CLI, and the web API (fake LLM and websites)."""

import json
from pathlib import Path
from typing import Any

import pytest
from test_rag_pipeline import TOWER_HOURS, TolerantLLM, multi_page
from test_run_pipeline import GUIDE, Harness, load
from test_web_api import Backend

from roamly.agent_models import AgentSettings
from roamly.evidence_cli import EvidenceFile
from roamly.llm import LLMAPIError, TokenUsage, ToolCall, ToolSpec, ToolTurn
from roamly.run_cli import default_services as cli_services
from roamly.run_cli import main
from roamly.run_pipeline import (
    RETRIEVAL_ENV,
    RunError,
    agent_settings_from_env,
    retrieval_mode_from_env,
    retrieval_settings,
)
from roamly.verification_cli import VerificationFile
from roamly.web.runs import default_services as web_services
from roamly.web_fetch_cli import SourcePageFile


class AgentLLM(TolerantLLM):
    """Submits the passages of the first message at once; or fails every agent call."""

    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.fail_agent = fail
        self.agent_calls = 0

    def complete_with_tools(
        self, *, messages: list[dict[str, Any]], tools: list[ToolSpec]
    ) -> ToolTurn:
        self.agent_calls += 1
        if self.fail_agent:
            raise LLMAPIError("unavailable", status_code=503)
        context = messages[1]["content"].split("<context>\n")[1].split("\n</context>")[0]
        ids = [p["chunk_id"] for p in json.loads(context)["initial_retrieval"]["passages"]]
        arguments = json.dumps({"chunk_ids": ids, "assessment": "sufficient"})
        call = ToolCall(id="c1", name="submit_evidence", arguments=arguments)
        return ToolTurn(content=None, tool_calls=[call], usage=TokenUsage(50, 5))


def agent_mode(llm: AgentLLM | None = None) -> Harness:
    harness = multi_page(Harness(llm=llm or AgentLLM()))
    harness.services.agent = AgentSettings()
    return harness


@pytest.fixture(autouse=True)
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def verdicts(run_dir: Path) -> dict[str, tuple[str, str | None, list[str]]]:
    verification = load(run_dir / "verification.json", VerificationFile)
    return {
        c.claim_id: (c.status, c.verdict, [str(u) for u in c.source_urls])
        for c in verification.claims
    }


def test_agent_run_records_mode_links_and_traces(tmp_path: Path) -> None:
    harness = agent_mode()
    result = harness.run(tmp_path / "agent")

    pages = load(tmp_path / "agent" / "pages.json", SourcePageFile)
    assert pages.site_links is not None
    assert TOWER_HOURS in [link.url for link in pages.site_links]
    evidence = load(tmp_path / "agent" / "evidence.json", EvidenceFile)
    assert evidence.agent == AgentSettings() and evidence.agent_prompt_version == "agent-v1"
    traces = [c.agent for c in evidence.claims if c.status != "page_unavailable"]
    assert traces and all(t is not None and t.outcome == "agent" for t in traces)
    assert any("agent:" in line and "fell back" in line for line in harness.lines)
    # Verdict semantics and citations are those of the multi-page run here.
    multi_page().run(tmp_path / "multi")
    assert verdicts(tmp_path / "agent") == verdicts(tmp_path / "multi")
    assert verdicts(tmp_path / "agent")["claim-3"] == ("completed", "supported", [TOWER_HOURS])
    assert TOWER_HOURS in result.report_path.read_text(encoding="utf-8")


def test_agent_failure_falls_back_to_multi_page_for_every_claim(tmp_path: Path) -> None:
    llm = AgentLLM(fail=True)
    agent_mode(llm).run(tmp_path / "agent")
    multi_page().run(tmp_path / "multi")

    evidence = load(tmp_path / "agent" / "evidence.json", EvidenceFile)
    traces = [c.agent for c in evidence.claims if c.agent is not None]
    assert traces and {(t.outcome, t.stop_reason) for t in traces} == {("fallback", "llm_error")}
    assert llm.agent_calls == len(traces)
    assert verdicts(tmp_path / "agent") == verdicts(tmp_path / "multi")


def test_resume_keeps_the_mode(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    agent_mode().run(run_dir)

    with pytest.raises(RunError, match="agent retrieval mode, but the current mode is multi-page"):
        multi_page().run(run_dir, resume=True)
    changed = agent_mode()
    changed.services.agent = AgentSettings(max_iterations=2)
    with pytest.raises(RunError, match="evidence.json was made with other agent settings"):
        changed.run(run_dir, resume=True)

    harness = agent_mode()
    harness.run(run_dir, resume=True)
    assert "      reused evidence.json" in harness.lines
    assert isinstance(harness.llm, AgentLLM) and harness.llm.agent_calls == 0


def test_multi_page_files_cannot_be_resumed_as_agent_runs(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    multi_page().run(run_dir)

    with pytest.raises(RunError, match="pages.json has no link index"):
        agent_mode().run(run_dir, resume=True)


def test_place_confirmation_still_comes_first(tmp_path: Path) -> None:
    harness = agent_mode()
    harness.services.interactive = False

    with pytest.raises(RunError, match="need manual confirmation"):
        harness.run(tmp_path / "run")

    assert not (tmp_path / "run" / "pages.json").exists()
    assert isinstance(harness.llm, AgentLLM) and harness.llm.agent_calls == 0


# --- CLI and web -----------------------------------------------------------------------


def test_cli_flag_selects_agent_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    harness = multi_page(Harness(llm=AgentLLM()))
    args = [str(GUIDE), "--destination", "Porto, Portugal", "--run-dir", str(tmp_path / "r")]

    assert main([*args, "--retrieval", "agent"], harness.services) == 0

    assert "Retrieval: agent" in capsys.readouterr().out
    assert load(tmp_path / "r" / "evidence.json", EvidenceFile).agent == AgentSettings()


def test_agent_mode_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RETRIEVAL_ENV, raising=False)
    assert retrieval_mode_from_env() == "multi-page"
    assert cli_services().agent is None and web_services().agent is None

    monkeypatch.setenv(RETRIEVAL_ENV, "agent")
    assert cli_services().agent == AgentSettings()
    assert web_services().agent == AgentSettings()
    assert web_services().retrieval is not None and web_services().crawl is not None


def test_cli_flag_overrides_agent_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    harness = multi_page(Harness(llm=AgentLLM()))
    harness.services.agent = AgentSettings()  # as if ROAMLY_RETRIEVAL=agent
    args = [str(GUIDE), "--destination", "Porto, Portugal", "--run-dir", str(tmp_path / "r")]

    assert main([*args, "--retrieval", "multi-page"], harness.services) == 0

    assert load(tmp_path / "r" / "evidence.json", EvidenceFile).agent is None
    assert isinstance(harness.llm, AgentLLM) and harness.llm.agent_calls == 0


def test_web_workflow_in_agent_mode(tmp_path: Path) -> None:
    backend = Backend(tmp_path / "web", llm=AgentLLM())
    backend.services.crawl = multi_page().services.crawl
    backend.services.retrieval = multi_page().services.retrieval
    backend.services.agent = AgentSettings()

    run_id = backend.create()
    backend.complete(run_id)

    assert backend.status(run_id)["status"] == "completed"
    evidence = load(tmp_path / "web" / run_id / "evidence.json", EvidenceFile)
    assert evidence.agent == AgentSettings()
    assert backend.client.get(f"/api/runs/{run_id}/results").status_code == 200


# --- Smoke-test limits from the environment -----------------------------------------

SMOKE_LIMITS = {
    "ROAMLY_AGENT_MAX_ITERATIONS": "3",
    "ROAMLY_AGENT_MAX_TOOL_CALLS": "6",
    "ROAMLY_AGENT_MAX_TOKENS_PER_CLAIM": "8000",
    "ROAMLY_AGENT_MAX_PAGES_PER_PLACE": "2",
    "ROAMLY_AGENT_CLAIM_TIME_BUDGET_SECONDS": "60",
}
SMOKE_SETTINGS = AgentSettings(
    max_iterations=3,
    max_tool_calls=6,
    max_tokens_per_claim=8000,
    max_pages_per_place=2,
    claim_time_budget_seconds=60,
)


def test_agent_limits_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert agent_settings_from_env() == AgentSettings()  # production defaults
    for name, value in SMOKE_LIMITS.items():
        monkeypatch.setenv(name, value)

    assert agent_settings_from_env() == SMOKE_SETTINGS
    assert retrieval_settings("agent")["agent"] == SMOKE_SETTINGS
    assert retrieval_settings("multi-page")["agent"] is None  # other modes unaffected
    monkeypatch.setenv(RETRIEVAL_ENV, "agent")
    assert cli_services().agent == SMOKE_SETTINGS and web_services().agent == SMOKE_SETTINGS


@pytest.mark.parametrize(
    ("name", "value"),
    [("ROAMLY_AGENT_MAX_ITERATIONS", "0"), ("ROAMLY_AGENT_MAX_TOOL_CALLS", "many")],
)
def test_invalid_agent_limits_are_refused(
    name: str, value: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        agent_settings_from_env()

    harness = multi_page(Harness(llm=AgentLLM()))
    args = [str(GUIDE), "--destination", "Porto, Portugal", "--retrieval", "agent"]
    assert main(args, harness.services) == 1
    assert name in capsys.readouterr().err


def test_smoke_limits_are_printed_recorded_and_checked_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, value in SMOKE_LIMITS.items():
        monkeypatch.setenv(name, value)
    llm = AgentLLM()
    harness = multi_page(Harness(llm=llm))
    run_dir = tmp_path / "r"
    args = [str(GUIDE), "--destination", "Porto, Portugal", "--run-dir", str(run_dir)]

    assert main([*args, "--retrieval", "agent"], harness.services) == 0

    out = capsys.readouterr().out
    assert "per claim: 3 LLM turns, 6 tool calls, 8000 tokens, 60 s; 2 extra pages" in out
    evidence = load(run_dir / "evidence.json", EvidenceFile)
    assert evidence.agent == SMOKE_SETTINGS
    # Each tool call keeps the provider's call id from the native tool_calls.
    calls = [c for claim in evidence.claims if claim.agent for c in claim.agent.tool_calls]
    assert calls and {c.call_id for c in calls} == {"c1"}
    # Resuming with the production defaults is refused.
    monkeypatch.delenv("ROAMLY_AGENT_MAX_ITERATIONS")
    assert main([*args, "--retrieval", "agent", "--resume"], harness.services) == 1
    assert "other agent settings" in capsys.readouterr().err
