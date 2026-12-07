"""POST /api/runs/{id}/translations, with a fake translating model (no real API calls)."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from test_web_api import Backend, error_of

from roamly.cli import CLIError
from roamly.llm import LLMAPIError, StructuredResponse, TokenUsage
from roamly.translation import TranslationOutput, TranslationOutputItem

SECRET = "sk-test-secret-key"


class Translator:
    """Answers translation calls by tagging each text; records what was sent."""

    settings = {"provider": "fake", "model": "translator"}

    def __init__(self, translate: Any = None, fail: Exception | None = None) -> None:
        self.translate = translate or (lambda text: f"[zh] {text}")
        self.fail = fail
        self.sent: list[list[str]] = []

    def complete_structured[T: BaseModel](
        self, *, system_prompt: str, user_prompt: str, response_model: type[T]
    ) -> StructuredResponse[T]:
        assert response_model is TranslationOutput
        texts = json.loads(user_prompt.split("<texts>\n")[1].split("\n</texts>")[0])
        self.sent.append([t["text"] for t in texts])
        if self.fail is not None:
            raise self.fail
        items = [
            TranslationOutputItem(id=t["id"], text=self.translate(t["text"]), same_language=False)
            for t in texts
        ]
        output = TranslationOutput(items=items)
        assert isinstance(output, response_model)
        return StructuredResponse(output=output, usage=TokenUsage())


@pytest.fixture(autouse=True)
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / ".roamly_runs" / "web"


def completed(root: Path, translator: Translator) -> tuple[Backend, str]:
    backend = Backend(root)
    run_id = backend.create()
    backend.complete(run_id)
    assert backend.status(run_id)["status"] == "completed"
    backend.services.client_factory = lambda: translator  # type: ignore[assignment, return-value]
    return backend, run_id


def translate(backend: Backend, run_id: str, language: str) -> Any:
    return backend.client.post(f"/api/runs/{run_id}/translations", json={"language": language})


def snapshot(directory: Path) -> dict[str, str]:
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def shown_texts(results: dict[str, Any]) -> dict[str, str]:
    texts: dict[str, str] = {}
    for claim in results["claims"]:
        for kind in ("explanation", "reason"):
            text = claim["explanation" if kind == "explanation" else "reason_text"]
            if text:
                texts[f"{claim['claim_id']}/{kind}"] = text
        for evidence in claim["evidence"]:
            texts[f"{claim['claim_id']}/evidence/{evidence['evidence_id']}"] = evidence["excerpt"]
    return texts


def test_translates_every_shown_text_without_changing_the_run(root: Path) -> None:
    translator = Translator()
    backend, run_id = completed(root, translator)
    results = backend.client.get(f"/api/runs/{run_id}/results").json()
    before = snapshot(root / run_id)

    response = translate(backend, run_id, "zh-Hans")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["run_id"] == run_id and body["language"] == "zh-Hans"
    texts = shown_texts(results)
    assert texts and any("/evidence/" in key for key in texts)
    assert {item["id"]: item for item in body["items"]} == {
        key: {"id": key, "status": "translated", "text": f"[zh] {text}"}
        for key, text in texts.items()
    }
    # Presentation only: no run file changes, and the results are the same.
    assert snapshot(root / run_id) == before
    assert backend.client.get(f"/api/runs/{run_id}/results").json() == results


def test_switching_back_uses_the_cache(root: Path) -> None:
    translator = Translator()
    backend, run_id = completed(root, translator)

    first = translate(backend, run_id, "zh-Hans").json()
    calls = len(translator.sent)
    again = translate(backend, run_id, "zh-Hans").json()

    assert calls >= 1 and len(translator.sent) == calls
    assert again == first


def test_english_readers_get_evidence_translated_but_not_the_english_explanations(
    root: Path,
) -> None:
    translator = Translator(lambda text: f"[en] {text}")
    backend, run_id = completed(root, translator)
    results = backend.client.get(f"/api/runs/{run_id}/results").json()

    items = {i["id"]: i for i in translate(backend, run_id, "en").json()["items"]}

    # Only the website excerpts were sent; the explanations are written in English.
    sent = {text for batch in translator.sent for text in batch}
    excerpts = {e["excerpt"] for c in results["claims"] for e in c["evidence"]}
    assert sent == excerpts
    for key in shown_texts(results):
        if "/evidence/" in key:
            assert items[key]["status"] == "translated"
        else:
            assert items[key] == {"id": key, "status": "same_language", "text": None}


def test_a_translation_that_changes_a_number_is_not_shown(root: Path) -> None:
    # The fake model adds a number to every text that has one: those must be dropped.
    translator = Translator(lambda t: f"{t} 10" if any(c.isdigit() for c in t) else f"[zh] {t}")
    backend, run_id = completed(root, translator)

    results = backend.client.get(f"/api/runs/{run_id}/results").json()
    items = {i["id"]: i for i in translate(backend, run_id, "zh-Hans").json()["items"]}

    texts = shown_texts(results)
    assert any(any(c.isdigit() for c in t) for t in texts.values())
    for key, text in texts.items():
        if any(c.isdigit() for c in text):
            assert items[key] == {"id": key, "status": "unavailable", "text": None}
        else:
            assert items[key]["status"] == "translated"


def test_a_failed_model_call_is_an_error_without_details(root: Path) -> None:
    backend, run_id = completed(root, Translator(fail=LLMAPIError(f"HTTP 401 key {SECRET}")))

    response = translate(backend, run_id, "fr")

    assert error_of(response) == (502, "translation_failed")
    assert SECRET not in response.text
    # The results stay available.
    assert backend.client.get(f"/api/runs/{run_id}/results").status_code == 200


def test_translation_needs_a_configured_model_unless_cached(root: Path) -> None:
    translator = Translator()
    backend, run_id = completed(root, translator)
    translate(backend, run_id, "de")

    def unconfigured() -> Any:
        raise CLIError("Environment variable ROAMLY_LLM_API_KEY is not set")

    backend.services.client_factory = unconfigured  # type: ignore[assignment]
    assert translate(backend, run_id, "de").status_code == 200  # all cached: no client
    assert error_of(translate(backend, run_id, "ja")) == (503, "not_configured")


def test_only_completed_runs_and_known_languages(root: Path) -> None:
    backend = Backend(root)
    run_id = backend.create()
    assert error_of(translate(backend, run_id, "zh-Hans")) == (409, "not_completed")
    assert error_of(translate(backend, "20261201-093000-abcdef", "zh-Hans")) == (
        404,
        "run_not_found",
    )
    assert error_of(translate(backend, run_id, "xx")) == (422, "invalid_request")
    response = backend.client.post(
        f"/api/runs/{run_id}/translations", json={"language": "fr", "text": "anything"}
    )
    assert error_of(response) == (422, "invalid_request")
