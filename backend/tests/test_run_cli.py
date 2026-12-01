import io
import json
from pathlib import Path

import httpx
import pytest
from test_run_pipeline import GUIDE, Harness

from roamly.llm.deepseek import DeepSeekClient
from roamly.run_cli import (
    EXIT_CANCELLED,
    EXIT_CONFIRMATION_REQUIRED,
    EXIT_ERROR,
    default_services,
    main,
)

API_KEY = "sk-test-secret-key"


@pytest.fixture(autouse=True)
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(harness: Harness, *args: str) -> int:
    return main([str(GUIDE), "--destination", "Porto, Portugal", *args], harness.services)


def test_completed_run_prints_progress_and_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = tmp_path / "porto"

    code = run(Harness(), "--run-dir", str(run_dir))

    out = capsys.readouterr().out
    assert code == 0
    for n, title in enumerate(
        ["Extracting claims", "Resolving places", "Confirming places"], start=1
    ):
        assert f"[{n}/7] {title}..." in out
    assert "[7/7] Generating report..." in out
    assert "Pipeline completed." in out
    assert f"Report:              {run_dir / 'report.md'}" in out
    assert "Total claims:        5" in out
    assert "Supported:           3" in out
    assert "Contradicted:        0" in out
    assert "Unable to Verify:    2" in out
    assert "Not Verified:        0" in out
    assert "Verification Failed: 0" in out
    assert "Comprar Bilhete" not in out  # no evidence or LLM output is printed


def test_default_run_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(Harness()) == 0

    [run_dir] = (tmp_path / ".roamly_runs").iterdir()
    assert run_dir.name.endswith("-porto_guide")
    assert (run_dir / "report.md").exists()
    assert f"Run directory: {Path('.roamly_runs') / run_dir.name}" in capsys.readouterr().out


def test_resume(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = str(tmp_path / "porto")
    run(Harness(), "--run-dir", run_dir)
    capsys.readouterr()
    harness = Harness(answers=[])

    assert run(harness, "--run-dir", run_dir, "--resume") == 0
    assert "reused verification.json" in capsys.readouterr().out
    assert harness.llm.calls == []


def test_resume_needs_a_run_dir(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        run(Harness(), "--resume")

    assert excinfo.value.code == 2
    assert "--resume needs --run-dir" in capsys.readouterr().err


def test_cancelled_confirmation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = run(Harness(["q"]), "--run-dir", str(tmp_path / "porto"))

    captured = capsys.readouterr()
    assert code == EXIT_CANCELLED
    assert "Place confirmation cancelled; no report was written" in captured.err
    assert "Pipeline completed" not in captured.out


def test_non_interactive_terminal(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = run(Harness(interactive=False), "--run-dir", str(tmp_path / "porto"))

    captured = capsys.readouterr()
    assert code == EXIT_CONFIRMATION_REQUIRED
    assert "need manual confirmation" in captured.err
    assert "Pipeline completed" not in captured.out


def test_existing_run_directory_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = str(tmp_path / "porto")
    run(Harness(), "--run-dir", run_dir)
    capsys.readouterr()

    assert run(Harness(), "--run-dir", run_dir) == EXIT_ERROR
    assert "Run directory is not empty" in capsys.readouterr().err


def test_llm_failure_names_the_step_and_hides_the_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {API_KEY}"
        return httpx.Response(401, json={"error": {"message": f"Invalid key {API_KEY}"}})

    harness = Harness()
    harness.services.client_factory = lambda: DeepSeekClient(
        API_KEY, transport=httpx.MockTransport(handler)
    )
    run_dir = tmp_path / "porto"

    code = run(harness, "--run-dir", str(run_dir))

    captured = capsys.readouterr()
    assert code == EXIT_ERROR
    assert (
        "error: Step 1/7 (extracting claims) failed: the LLM call failed: LLMAPIError (HTTP 401)"
    ) in captured.err
    assert f"Files written so far are kept in {run_dir}" in captured.err
    assert "Pipeline completed" not in captured.out
    assert API_KEY not in captured.out + captured.err
    for path in run_dir.iterdir():
        assert API_KEY not in path.read_text(encoding="utf-8")


def test_saved_files_and_caches_do_not_contain_the_key(tmp_path: Path) -> None:
    harness = Harness()
    harness.llm.settings = DeepSeekClient(API_KEY).settings  # real, non-secret settings
    run_dir = tmp_path / "porto"

    assert run(harness, "--run-dir", str(run_dir)) == 0
    files = [*run_dir.iterdir(), *(tmp_path / ".roamly_cache").rglob("*.json")]
    assert len(files) > 9
    for path in files:
        assert API_KEY not in path.read_text(encoding="utf-8")
    saved = json.loads((run_dir / "verification.json").read_text(encoding="utf-8"))
    assert saved["model_settings"]["provider"] == "deepseek"


@pytest.mark.parametrize("tty", [True, False])
def test_interactive_follows_the_terminal(tty: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    stdin = io.StringIO()
    stdin.isatty = lambda: tty  # type: ignore[method-assign]
    monkeypatch.setattr("sys.stdin", stdin)

    assert default_services().interactive is tty
