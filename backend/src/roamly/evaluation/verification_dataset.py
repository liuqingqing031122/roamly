"""Loading and validation of the verification evaluation dataset (Phase 0).

A case is one claim from a travel guide, the official source text it must be checked
against, and the human-reviewed expected verdict with the passages that justify it.
The format and the annotation rules are described in
`docs/verification_evaluation.md`.

Ground truth is relative to frozen source snapshots: the expected verdict is what a
correct checker should conclude from the official text as it was retrieved, not a
claim about the venue today. Snapshots are stored next to the dataset with their
SHA-256, so every run reads exactly the same text and needs no network.

Validation has two levels:

- Errors make the whole file unusable (`DatasetError`): malformed records, unknown
  fields, duplicate ids, a guide excerpt or evidence quote that is not in its text, a
  missing or changed snapshot, or a `reviewed` case that is not complete.
- Incomplete `pending_review` cases are allowed (they are drafts) and are listed in
  `LoadedVerificationDataset.incomplete`. Only `reviewed` cases are ever scored as
  ground truth.
"""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal, Self, get_args

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    ValidationError,
    model_validator,
)

from roamly.domain import ClaimType
from roamly.evaluation.dataset import DatasetError, format_validation_error
from roamly.extraction import find_excerpt
from roamly.places import PlaceCandidate
from roamly.verification import FactVerdict

# Claim types the dataset can describe. Types the pipeline does not support yet are
# kept so that Phase 1 can be measured against the same cases; the runner reports
# them as not checked.
DatasetClaimType = Literal[ClaimType, "admission_pricing"]
PIPELINE_CLAIM_TYPES: frozenset[str] = frozenset(get_args(ClaimType))

Category = Literal[
    "opening_hours",
    "closing_days",
    "reservation",
    "admission_pricing",
    "ambiguous_place",
    "insufficient_evidence",
]
CATEGORIES: tuple[str, ...] = get_args(Category)

ReviewStatus = Literal["pending_review", "reviewed", "rejected"]


class _DatasetModel(BaseModel):
    # Unknown fields are rejected so that typos in annotations are not silently ignored.
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceSnapshot(_DatasetModel):
    """One official page, frozen as the readable text the pipeline extracted from it."""

    id: str
    place_name: str
    url: HttpUrl
    title: str
    retrieved_at: AwareDatetime
    language: str
    # Path of the text file, relative to the dataset file.
    snapshot: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    # How the snapshot was obtained, e.g. which run fetched it.
    origin: str


class CaseInput(_DatasetModel):
    guide_text: str
    destination: str
    # "real_run": text a person checked with Roamly; "written_for_evaluation": a short
    # guide sentence written for this dataset.
    origin: Literal["real_run", "written_for_evaluation"]


class CaseClaim(_DatasetModel):
    """The claim to verify, as claim extraction would produce it."""

    place_name: str
    claim_type: DatasetClaimType
    original_excerpt: str
    normalized_statement: str
    scope: list[str] = []


class ResolutionCheck(_DatasetModel):
    """A recorded place search, to check automatic place resolution offline.

    `candidates` is the provider's answer for the claim's place name and the case
    destination, as recorded. `correct_candidate_ids` lists every candidate
    ("<provider>:<provider_id>") that is the right place; empty means none of them is.
    """

    candidates: list[PlaceCandidate]
    correct_candidate_ids: list[str]
    origin: str

    @model_validator(mode="after")
    def check_ids(self) -> Self:
        known = {f"{c.provider}:{c.provider_id}" for c in self.candidates}
        if unknown := [i for i in self.correct_candidate_ids if i not in known]:
            raise ValueError(f"correct_candidate_ids not among the candidates: {unknown}")
        return self


class CasePlace(_DatasetModel):
    """The place as a person confirmed it, and the official sources used for it.

    Human confirmation is part of Roamly's workflow. The evaluation never guesses a
    place: verification always uses these sources, which stand for the person's
    confirmation. `resolution`, when present, measures the automatic step separately.
    """

    confirmed_name: str
    source_ids: list[str] = Field(min_length=1)
    resolution: ResolutionCheck | None = None


class GroundTruthEvidence(_DatasetModel):
    source_id: str
    # An exact passage of the source snapshot (whitespace runs are equivalent).
    quote: str


class Expected(_DatasetModel):
    # None only in a draft (pending) case that has not been labelled yet.
    verdict: FactVerdict | None
    evidence: list[GroundTruthEvidence] = []
    rationale: str = ""


class Review(_DatasetModel):
    status: ReviewStatus
    reviewer: str | None = None
    reviewed_at: date | None = None
    notes: str = ""


class VerificationCase(_DatasetModel):
    id: str
    categories: list[Category] = Field(min_length=1)
    input: CaseInput
    claim: CaseClaim
    place: CasePlace
    expected: Expected
    review: Review

    @model_validator(mode="after")
    def check_case(self) -> Self:
        if not self.id.strip():
            raise ValueError("case id must not be empty")
        if len(set(self.categories)) != len(self.categories):
            raise ValueError(f"case {self.id}: duplicate categories")
        if find_excerpt(self.input.guide_text, self.claim.original_excerpt) is None:
            raise ValueError(f"case {self.id}: original_excerpt is not in the guide text")
        sources = set(self.place.source_ids)
        for item in self.expected.evidence:
            if item.source_id not in sources:
                raise ValueError(
                    f"case {self.id}: evidence source {item.source_id!r} is not one of "
                    "the case's place.source_ids"
                )
        if self.review.status == "reviewed" and (problems := completeness_problems(self)):
            raise ValueError(f"case {self.id} is reviewed but incomplete: {'; '.join(problems)}")
        if self.review.status == "rejected" and not self.review.notes.strip():
            raise ValueError(f"case {self.id}: a rejected case needs review notes")
        return self


def completeness_problems(case: VerificationCase) -> list[str]:
    """What a case still lacks before it can be reviewed ([] when complete)."""
    problems = []
    if case.expected.verdict is None:
        problems.append("no expected verdict")
    elif case.expected.verdict in ("supported", "contradicted") and not case.expected.evidence:
        problems.append(f"a {case.expected.verdict!r} verdict needs ground-truth evidence")
    if not case.expected.rationale.strip():
        problems.append("no rationale")
    if case.review.status == "reviewed":
        if not (case.review.reviewer or "").strip():
            problems.append("no reviewer")
        if case.review.reviewed_at is None:
            problems.append("no review date")
    return problems


class VerificationDataset(_DatasetModel):
    dataset: str
    version: str
    description: str
    ground_truth_policy: str
    sources: list[SourceSnapshot] = Field(min_length=1)
    cases: list[VerificationCase] = Field(min_length=1)

    @model_validator(mode="after")
    def check_references(self) -> Self:
        for kind, ids in (
            ("source", [s.id for s in self.sources]),
            ("case", [c.id for c in self.cases]),
        ):
            if duplicates := sorted({i for i in ids if ids.count(i) > 1}):
                raise ValueError(f"duplicate {kind} ids: {', '.join(duplicates)}")
        known = {s.id for s in self.sources}
        for case in self.cases:
            if missing := [i for i in case.place.source_ids if i not in known]:
                raise ValueError(f"case {case.id}: unknown source ids {missing}")
        return self


@dataclass(frozen=True)
class LoadedVerificationDataset:
    """A validated dataset, its snapshot texts, and its draft cases."""

    path: Path
    # Hash of the exact dataset file bytes; snapshot hashes are inside the file and
    # checked on load, so this one hash identifies the dataset version completely.
    sha256: str
    dataset: VerificationDataset
    snapshots: dict[str, str]
    # Pending cases that cannot be scored yet, with what they lack.
    incomplete: dict[str, list[str]] = field(default_factory=dict)

    def source(self, source_id: str) -> SourceSnapshot:
        return next(s for s in self.dataset.sources if s.id == source_id)

    def cases_with_status(self, status: ReviewStatus) -> list[VerificationCase]:
        return [c for c in self.dataset.cases if c.review.status == status]


def load_verification_dataset(path: Path) -> LoadedVerificationDataset:
    """Read and validate the dataset and its snapshots. Raises `DatasetError`."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise DatasetError(f"Dataset not found: {path}") from exc
    except OSError as exc:
        raise DatasetError(f"Cannot read dataset {path}: {exc.strerror}") from exc
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Dataset is not valid UTF-8 JSON: {path}: {exc}") from exc
    try:
        dataset = VerificationDataset.model_validate(data)
    except ValidationError as exc:
        raise DatasetError(f"Invalid dataset {path}:\n{format_validation_error(exc)}") from exc

    snapshots = {s.id: _read_snapshot(path.parent, s) for s in dataset.sources}
    problems = []
    for case in dataset.cases:
        for item in case.expected.evidence:
            if find_excerpt(snapshots[item.source_id], item.quote) is None:
                problems.append(
                    f"  case {case.id}: evidence quote {item.quote!r} is not in "
                    f"source {item.source_id}"
                )
    if problems:
        raise DatasetError(f"Invalid dataset {path}:\n" + "\n".join(problems))

    incomplete = {
        case.id: issues
        for case in dataset.cases
        if case.review.status == "pending_review" and (issues := completeness_problems(case))
    }
    return LoadedVerificationDataset(
        path=path,
        sha256=hashlib.sha256(raw).hexdigest(),
        dataset=dataset,
        snapshots=snapshots,
        incomplete=incomplete,
    )


def _read_snapshot(directory: Path, source: SourceSnapshot) -> str:
    path = directory / source.snapshot
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DatasetError(f"Source {source.id}: cannot read snapshot {path}") from exc
    if hashlib.sha256(raw).hexdigest() != source.sha256:
        raise DatasetError(f"Source {source.id}: snapshot {path} does not match its sha256")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DatasetError(f"Source {source.id}: snapshot {path} is not UTF-8") from exc
    if not text.strip():
        raise DatasetError(f"Source {source.id}: snapshot {path} is empty")
    return text
