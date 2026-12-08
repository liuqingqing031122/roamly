from pathlib import Path

import pytest
from verification_eval_support import (
    HOURS,
    ScriptedClient,
    api_error,
    case,
    evidence_output,
    verdict_output,
    write_dataset,
)

from roamly.evaluation.verification_cli import EXIT_CASES_FAILED, EXIT_ERROR, main
from roamly.evaluation.verification_runner import load_eval_run

SHIPPED = Path(__file__).parents[1] / "eval_data" / "verification_v1" / "dataset.json"


def no_client() -> ScriptedClient:
    raise AssertionError("no LLM client may be created")


def test_check_lists_cases_without_llm(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", str(SHIPPED)], client_factory=no_client) == 0

    out = capsys.readouterr().out
    assert "26 (0 reviewed, 26 pending review, 0 rejected)" in out
    assert "Scorable: 0 reviewed cases" in out
    assert "ver-026" in out


def test_check_reports_invalid_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = case()
    data["claim"]["original_excerpt"] = "Not in the guide."
    path = write_dataset(tmp_path, [data])

    assert main(["check", str(path)], client_factory=no_client) == EXIT_ERROR
    assert "original_excerpt is not in the guide text" in capsys.readouterr().err


def test_run_refuses_when_nothing_is_reviewed(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", str(SHIPPED), "--yes"], client_factory=no_client) == EXIT_ERROR
    assert "no case is reviewed yet" in capsys.readouterr().err


def test_run_needs_confirmation_before_llm_calls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_dataset(tmp_path, [case()])
    args = ["run", str(path), "--output-dir", str(tmp_path / "out"), "--no-cache"]

    assert main(args, client_factory=no_client, interactive=lambda: False) == EXIT_ERROR
    assert "Pass --yes" in capsys.readouterr().err
    assert (
        main(args, client_factory=no_client, input_fn=lambda _: "n", interactive=lambda: True) == 0
    )
    assert "no LLM call was made" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_run_writes_json_and_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write_dataset(tmp_path, [case("a"), case("b", claim_type="admission_pricing")])
    client = ScriptedClient([evidence_output(HOURS), verdict_output("supported", "claim-1-ev-1")])
    out_dir = tmp_path / "out"
    args = ["run", str(path), "--output-dir", str(out_dir), "--no-cache", "--yes"]
    args += ["--input-price", "0.5", "--output-price", "2"]

    assert main(args, client_factory=lambda: client) == 0

    captured = capsys.readouterr()
    assert "2 cases selected; up to 2 LLM calls." in captured.err
    json_path, md_path = (Path(line) for line in captured.out.split())
    saved = load_eval_run(json_path)
    assert saved.metrics.accuracy.numerator == 1
    assert saved.metrics.usage.cost is not None
    report = md_path.read_text(encoding="utf-8")
    assert "| Verdict accuracy | 50.0% (1/2) |" in report
    assert "| b | reviewed | supported | not_checked | **wrong** |" in report
    assert "PROVISIONAL" not in report
    assert "Estimated cost | $0.0002 at $0.5/M input" in report


def test_run_with_failed_cases_exits_2_and_lists_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_dataset(tmp_path, [case()])
    client = ScriptedClient([evidence_output(HOURS), api_error()])
    args = ["run", str(path), "--output-dir", str(tmp_path / "out"), "--no-cache", "--yes"]

    assert main(args, client_factory=lambda: client) == EXIT_CASES_FAILED
    md_path = Path(capsys.readouterr().out.split()[1])
    report = md_path.read_text(encoding="utf-8")
    assert "- case-1: failed: LLM call failed" in report
    assert "sk-" not in report


def test_provisional_run_is_marked(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write_dataset(tmp_path, [case(status="pending_review")])
    client = ScriptedClient([evidence_output(HOURS), verdict_output("supported", "claim-1-ev-1")])
    args = [
        "run",
        str(path),
        "--include-pending",
        "--output-dir",
        str(tmp_path / "out"),
        "--no-cache",
        "--yes",
    ]

    assert main(args, client_factory=lambda: client) == 0
    md_path = Path(capsys.readouterr().out.split()[1])
    assert "**PROVISIONAL.**" in md_path.read_text(encoding="utf-8")


def test_report_is_rendered_again_offline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_dataset(tmp_path, [case()])
    client = ScriptedClient([evidence_output(HOURS), verdict_output("supported", "claim-1-ev-1")])
    args = ["run", str(path), "--output-dir", str(tmp_path / "out"), "--no-cache", "--yes"]
    assert main(args, client_factory=lambda: client) == 0
    json_path, md_path = (Path(line) for line in capsys.readouterr().out.split())
    first = md_path.read_text(encoding="utf-8")
    md_path.unlink()

    assert main(["report", str(json_path)], client_factory=no_client) == 0
    assert md_path.read_text(encoding="utf-8") == first


def test_prices_must_be_given_together(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write_dataset(tmp_path, [case()])
    assert (
        main(["run", str(path), "--input-price", "1", "--yes"], client_factory=no_client)
        == EXIT_ERROR
    )
    assert "--input-price and --output-price" in capsys.readouterr().err
