"""R21 (#525, unit 21a): training-data governance, pure functions with no I/O.

Three gates stand between committed episodes and a TrainingBundle:

* **Adoption (consent).**  Only records the Human put on an explicit adoption list are used (opt-in; the
  default is exclusion).  The model, the Web and SUZKA itself never decide this (D9).  An adopted id that is not
  among the candidates is a refusal, never silently dropped.
* **Inspection.**  The private-key check of ``suzka.privacy`` plus a VALUE scan for credentials.  The scan is
  fail closed: a scanner error, a malformed record or a value it cannot read refuses the record, and the refusal
  carries a closed code and a class label, never the matched text.
* **Split.**  A deterministic train / validation split.  Records with the same content form one group and always
  land in the same split, so a duplicate can never leak across the split; the check is asserted, not assumed.

Nothing here reads or writes files, calls a model or touches any owner's state.  The bundle (immutable manifest,
checksums, writer, verifier) is ``suzka.learning.training_bundle``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import re
import unicodedata
from typing import Any, Final

from suzka.privacy import contains_private_fields

SCHEMA: Final = 1
SCANNER_VERSION: Final = "secrets-v1"
MAX_ADOPTIONS: Final = 5000
MAX_REASON_CHARS: Final = 200
MAX_ID_CHARS: Final = 200
MAX_TEXT_BYTES: Final = 16 * 1024
MIN_RECORDS: Final = 2  # at least one training group and one validation group
DEFAULT_VALIDATION_FRACTION: Final = 0.1
_ADOPTION_KEYS: Final = frozenset({"schema", "adopted"})
_ENTRY_KEYS: Final = frozenset({"episode_id", "reason"})
_IDENTIFIER: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,199}")  # ids end up in the manifest and the files: a closed form


class GovernanceRefusal(ValueError):
    """A closed refusal.  ``code`` is one of ``CODES``; ``detail`` never holds record text."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


CODES: Final = frozenset({
    "ADOPTION_LIST_INVALID",
    "ADOPTED_RECORD_MISSING",
    "RECORD_INVALID",
    "PRIVATE_FIELD",
    "SECRET_DETECTED",
    "SCAN_FAILED",
    "TOO_FEW_RECORDS",
    "SPLIT_OVERLAP",
})


@dataclass(frozen=True, slots=True)
class Adoption:
    """The Human's explicit decision to use one committed episode, with the reason."""

    episode_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    """A committed episode as the governance sees it (the visible input and output only)."""

    episode_id: str
    context_id: str | None
    user_input: str
    response: str
    metadata: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class SplitRecord:
    record: CandidateRecord
    reason: str
    split: str  # "train" | "validation"
    content_sha256: str


@dataclass(frozen=True, slots=True)
class SplitResult:
    records: tuple[SplitRecord, ...]
    duplicate_groups: int
    seed: int
    validation_fraction: float


# ------------------------------------------------------------------------------------------ adoption


def _bounded_text(value: object, limit: int, what: str) -> str:
    if type(value) is not str or not value.strip() or len(value) > limit or "\x00" in value:
        raise GovernanceRefusal("ADOPTION_LIST_INVALID", f"{what} must be a non-empty string of at most {limit} characters")
    return value


def validate_reason(value: object) -> str:
    """The Human's reason for adopting a record.  It is copied into the manifest, so it is text like any other:
    non-empty, bounded, encodable, no NUL and no credential."""

    reason = _bounded_text(value, MAX_REASON_CHARS, "reason")
    try:
        reason.encode("utf-8")
    except UnicodeEncodeError as error:  # a lone surrogate (e.g. from a JSON "\\ud800")
        raise GovernanceRefusal("ADOPTION_LIST_INVALID", "a reason is not valid text") from error
    if scan_secrets(reason):
        raise GovernanceRefusal("ADOPTION_LIST_INVALID", "a reason looks like a credential")
    return reason


def check_identifier(value: object, what: str, code: str) -> str:
    if type(value) is not str or not _IDENTIFIER.fullmatch(value):
        raise GovernanceRefusal(code, f"{what} must match [A-Za-z0-9][A-Za-z0-9._:-]* (at most {MAX_ID_CHARS} characters)")
    return value


def parse_adoption_list(raw: object) -> tuple[Adoption, ...]:
    """Validate the Human's adoption list: ``{"schema": 1, "adopted": [{"episode_id", "reason"}, ...]}``."""

    if type(raw) is not dict or set(raw) != _ADOPTION_KEYS or raw["schema"] != SCHEMA or type(raw["schema"]) is not int:
        raise GovernanceRefusal("ADOPTION_LIST_INVALID", "the list must be an object with exactly schema and adopted")
    entries = raw["adopted"]
    if type(entries) is not list or not 1 <= len(entries) <= MAX_ADOPTIONS:
        raise GovernanceRefusal("ADOPTION_LIST_INVALID", f"adopted must hold 1..{MAX_ADOPTIONS} entries")
    seen: set[str] = set()
    adoptions: list[Adoption] = []
    for entry in entries:
        if type(entry) is not dict or set(entry) != _ENTRY_KEYS:
            raise GovernanceRefusal("ADOPTION_LIST_INVALID", "an entry must be an object with exactly episode_id and reason")
        episode_id = check_identifier(entry["episode_id"], "episode_id", "ADOPTION_LIST_INVALID")
        reason = validate_reason(entry["reason"])
        if episode_id in seen:
            raise GovernanceRefusal("ADOPTION_LIST_INVALID", "an episode is adopted twice")
        seen.add(episode_id)
        adoptions.append(Adoption(episode_id, reason))
    return tuple(adoptions)


def select_adopted(
    candidates: Sequence[CandidateRecord], adoptions: Sequence[Adoption]
) -> tuple[tuple[tuple[CandidateRecord, str], ...], int]:
    """The adopted candidates with their reasons (list order), and the number of candidates that were not adopted.

    Everything not on the list is excluded.  An adopted id with no candidate refuses (the Human's decision is not
    silently dropped)."""

    by_id: dict[str, CandidateRecord] = {}
    for candidate in candidates:
        if candidate.episode_id in by_id:
            raise GovernanceRefusal("RECORD_INVALID", "two candidates share an episode id")
        by_id[candidate.episode_id] = candidate
    selected: list[tuple[CandidateRecord, str]] = []
    adopted_ids: set[str] = set()
    for adoption in adoptions:
        if adoption.episode_id in adopted_ids:
            raise GovernanceRefusal("ADOPTION_LIST_INVALID", "an episode is adopted twice")
        adopted_ids.add(adoption.episode_id)
        found = by_id.get(adoption.episode_id)
        if found is None:
            raise GovernanceRefusal("ADOPTED_RECORD_MISSING", "an adopted episode is not among the candidates")
        selected.append((found, adoption.reason))
    return tuple(selected), len(by_id) - len(selected)


# ---------------------------------------------------------------------------------------- inspection

_SECRET_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = tuple(
    (label, re.compile(pattern))
    for label, pattern in (
        ("PRIVATE_KEY_BLOCK", r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY"),
        ("AWS_ACCESS_KEY", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        ("GITHUB_TOKEN", r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,})"),
        ("SLACK_TOKEN", r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
        ("GOOGLE_API_KEY", r"\bAIza[0-9A-Za-z_\-]{30,}"),
        ("API_KEY_PREFIX", r"\bsk-[A-Za-z0-9_\-]{20,}"),
        ("JWT", r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
        ("BEARER_TOKEN", r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]{20,}"),
        ("URL_CREDENTIALS", r"\b[a-zA-Z][a-zA-Z0-9+.\-]*://[^/\s:@]+:[^/\s@]+@"),
        ("SECRET_ASSIGNMENT", r"(?i)\b(?:password|passwd|secret|api[_\-]?key|access[_\-]?token|auth[_\-]?token)\b\s*[:=]\s*\S{6,}"),
        ("SECRET_ASSIGNMENT_JA", r"(?:パスワード|暗証番号|秘密鍵|シークレット|APIキー)\s*(?:は|[:：=])\s*\S{4,}"),
        ("LONG_HEX", r"\b[A-Fa-f0-9]{40,}\b"),
    )
)


def _normalized(text: str) -> str:
    """NFKC and no format (Cf) characters (zero-width, soft hyphen, bidi controls, invisible operators), so a
    full-width or split spelling cannot slip past the scan."""

    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if unicodedata.category(ch) != "Cf")


def normalize_for_scan(text: str) -> str:
    """The form every scan reads: NFKC with the invisible format characters dropped (also for canary matching)."""

    return _normalized(text)


def scan_secrets(text: str) -> tuple[str, ...]:
    """The CLASS labels of the credential patterns found in ``text`` (never the matched text), sorted."""

    flat = _normalized(text)
    return tuple(sorted({label for label, pattern in _SECRET_PATTERNS if pattern.search(flat)}))


def _check_text(value: object, what: str) -> str:
    if type(value) is not str or not value.strip() or "\x00" in value:
        raise GovernanceRefusal("RECORD_INVALID", f"{what} must be a non-empty string")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError as error:  # a lone surrogate cannot be written to the files
        raise GovernanceRefusal("RECORD_INVALID", f"{what} is not valid text") from error
    if size > MAX_TEXT_BYTES:
        raise GovernanceRefusal("RECORD_INVALID", f"{what} exceeds {MAX_TEXT_BYTES} bytes")
    return value


def inspect_record(record: CandidateRecord) -> None:
    """Refuse the record unless it passes every gate.  Fail closed: any unexpected error refuses."""

    check_identifier(record.episode_id, "episode id", "RECORD_INVALID")
    if record.context_id is not None:
        check_identifier(record.context_id, "context id", "RECORD_INVALID")
    user_input = _check_text(record.user_input, "input")
    response = _check_text(record.response, "response")
    try:
        if contains_private_fields(dict(record.metadata)):
            raise GovernanceRefusal("PRIVATE_FIELD", "metadata carries a private model field")
        found = tuple(sorted({*scan_secrets(user_input), *scan_secrets(response)}))
    except GovernanceRefusal:
        raise
    except Exception as error:  # noqa: BLE001 - a scanner that cannot decide is a refusal
        raise GovernanceRefusal("SCAN_FAILED", type(error).__name__) from error
    if found:
        raise GovernanceRefusal("SECRET_DETECTED", "classes: " + ",".join(found))


# ------------------------------------------------------------------------------------------- split


def content_digest(record: CandidateRecord) -> str:
    """The digest of the record's content (normalised input and response), the key of a duplicate group."""

    material = _normalized(record.user_input).strip() + "\x00" + _normalized(record.response).strip()
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def assign_splits(
    selected: Sequence[tuple[CandidateRecord, str]],
    *,
    seed: int,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> SplitResult:
    """Deterministic train / validation split by content group.

    The groups are ordered by ``sha256(seed : digest)``; the first ``max(1, round(fraction * groups))`` groups
    (never all of them) are validation (``round`` is half-to-even: 25 groups at 0.1 give 2).  Equal content
    shares a group, so it shares a split."""

    if type(seed) is not int or isinstance(seed, bool) or not 0.0 < validation_fraction < 1.0:
        raise GovernanceRefusal("RECORD_INVALID", "seed must be an int and 0 < validation_fraction < 1")
    if len(selected) < MIN_RECORDS:
        raise GovernanceRefusal("TOO_FEW_RECORDS", f"at least {MIN_RECORDS} adopted records are needed")
    digests = [content_digest(record) for record, _reason in selected]
    groups = sorted(set(digests), key=lambda digest: hashlib.sha256(f"{seed}:{digest}".encode()).hexdigest())
    if len(groups) < MIN_RECORDS:
        raise GovernanceRefusal("TOO_FEW_RECORDS", "the adopted records are all the same content")
    validation_count = min(len(groups) - 1, max(1, round(validation_fraction * len(groups))))
    validation_groups = set(groups[:validation_count])
    records = tuple(
        SplitRecord(record, reason, "validation" if digest in validation_groups else "train", digest)
        for (record, reason), digest in zip(selected, digests, strict=True)
    )
    by_split: dict[str, set[str]] = {"train": set(), "validation": set()}
    for item in records:
        by_split[item.split].add(item.content_sha256)
    if by_split["train"] & by_split["validation"] or not by_split["train"] or not by_split["validation"]:
        raise GovernanceRefusal("SPLIT_OVERLAP", "a content group appears in both splits, or a split is empty")
    return SplitResult(records, len(digests) - len(set(digests)), seed, validation_fraction)


def govern(
    candidates: Sequence[CandidateRecord],
    adoptions: Sequence[Adoption],
    *,
    seed: int,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> tuple[SplitResult, int]:
    """Adoption, then inspection of every adopted record, then the split.  Returns the split and the number of
    candidates that were not adopted.  One refused record refuses the whole bundle (no partial bundle)."""

    selected, not_adopted = select_adopted(candidates, adoptions)
    for record, _reason in selected:
        inspect_record(record)
    return assign_splits(selected, seed=seed, validation_fraction=validation_fraction), not_adopted


__all__ = [
    "CODES", "MAX_REASON_CHARS", "SCANNER_VERSION", "SCHEMA", "Adoption", "CandidateRecord", "GovernanceRefusal",
    "SplitRecord", "SplitResult", "assign_splits", "check_identifier", "content_digest", "govern", "inspect_record",
    "parse_adoption_list", "scan_secrets", "select_adopted", "validate_reason",
]
