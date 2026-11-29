import socket
from pathlib import Path

import pytest

from roamly.report_cli import EXIT_ERROR, main

FIXTURE = Path(__file__).parent / "fixtures" / "porto_verification.json"


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """No API key, and any network access fails the test."""
    for name in ("ROAMLY_LLM_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("roamly-report must not access the network")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)


def test_saves_the_report_and_prints_a_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "runs" / "report.md"

    code = main([str(FIXTURE), "--output", str(output)])

    out = capsys.readouterr().out
    assert code == 0
    assert (
        "Claims: 5 (3 supported, 0 contradicted, 2 unable to verify, "
        "0 not verified, 0 verification failed)"
    ) in out
    assert f"Saved: {output}" in out
    text = output.read_bytes().decode("utf-8")
    assert text.startswith("# Roamly Verification Report\n")
    assert text.endswith("ODbL 1.0\n")
    assert "> ★ Aberto de Segunda a Sábado das 9:00h às 23:00h ★" in text


def test_without_output_prints_the_report(capsys: pytest.CaptureFixture[str]) -> None:
    code = main([str(FIXTURE)])

    out = capsys.readouterr().out
    assert code == 0
    assert out.startswith("# Roamly Verification Report\n")
    assert "## Limitations" in out


def test_existing_output_is_kept(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "report.md"
    output.write_text("keep", encoding="utf-8")

    code = main([str(FIXTURE), "--output", str(output)])

    assert code == EXIT_ERROR
    assert "already exists" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "keep"


def test_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "report.md"
    output.write_text("old", encoding="utf-8")

    assert main([str(FIXTURE), "--output", str(output), "--overwrite"]) == 0
    assert output.read_text(encoding="utf-8").startswith("# Roamly Verification Report")


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "File not found"),
        (b"{not json", "Not a verification file"),
        (b'{"format_version": 1, "claims": []}', "Not a verification file"),
        (b"\xff\xfe", "not valid UTF-8"),
    ],
    ids=["missing", "invalid_json", "evidence_file_shape", "not_utf8"],
)
def test_invalid_input(
    content: bytes | None, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "verification.json"
    if content is not None:
        path.write_bytes(content)
    output = tmp_path / "report.md"

    code = main([str(path), "--output", str(output)])

    assert code == EXIT_ERROR
    assert message in capsys.readouterr().err
    assert not output.exists()


def test_inconsistent_file_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = FIXTURE.read_text(encoding="utf-8").replace(
        '"evidence_ids": [\n        "claim-3-ev-1"', '"evidence_ids": [\n        "claim-3-ev-9"'
    )
    assert "claim-3-ev-9" in text
    path = tmp_path / "verification.json"
    path.write_text(text, encoding="utf-8")

    code = main([str(path)])

    assert code == EXIT_ERROR
    assert "Inconsistent verification file" in capsys.readouterr().err
