"""R21a (#525): adoption, inspection and the deterministic split.  Pure: no model, no GPU, no files."""

from __future__ import annotations

from typing import Any

import pytest

from suzka.learning import training_governance as gov
from suzka.learning.training_governance import (
    Adoption,
    CandidateRecord,
    GovernanceRefusal,
    assign_splits,
    govern,
    inspect_record,
    parse_adoption_list,
    scan_secrets,
    select_adopted,
)


def record(index: int, *, user_input: str | None = None, response: str | None = None, metadata: dict[str, Any] | None = None) -> CandidateRecord:
    return CandidateRecord(
        f"episode-{index:03d}", f"context-{index % 3}",
        user_input if user_input is not None else f"今日は{index}番目の話をしました。川沿いを散歩しています。",
        response if response is not None else f"{index}番目の話ですね。いい散歩ですね。",
        metadata or {},
    )


def adopted(*indexes: int) -> list[Adoption]:
    return [Adoption(f"episode-{index:03d}", "Human adopted") for index in indexes]


def code_of(function: Any, *args: Any, **kwargs: Any) -> str:
    with pytest.raises(GovernanceRefusal) as caught:
        function(*args, **kwargs)
    return caught.value.code


# ------------------------------------------------------------------------------------------ adoption


def test_the_adoption_list_is_parsed_strictly() -> None:
    parsed = parse_adoption_list({"schema": 1, "adopted": [{"episode_id": "a", "reason": "r"}, {"episode_id": "b", "reason": "s"}]})
    assert parsed == (Adoption("a", "r"), Adoption("b", "s"))
    bad: list[object] = [
        None, [], {"schema": 1}, {"schema": 2, "adopted": [{"episode_id": "a", "reason": "r"}]},
        {"schema": True, "adopted": [{"episode_id": "a", "reason": "r"}]},
        {"schema": 1, "adopted": []}, {"schema": 1, "adopted": "x"},
        {"schema": 1, "adopted": [{"episode_id": "a", "reason": "r"}], "extra": 1},
        {"schema": 1, "adopted": [{"episode_id": "a"}]},
        {"schema": 1, "adopted": [{"episode_id": "a", "reason": ""}]},
        {"schema": 1, "adopted": [{"episode_id": "a", "reason": "x" * 201}]},
        {"schema": 1, "adopted": [{"episode_id": "", "reason": "r"}]},
        {"schema": 1, "adopted": [{"episode_id": 7, "reason": "r"}]},
        {"schema": 1, "adopted": [{"episode_id": "a", "reason": "r", "x": 1}]},
        {"schema": 1, "adopted": [{"episode_id": "a", "reason": "r"}, {"episode_id": "a", "reason": "s"}]},
    ]
    for raw in bad:
        assert code_of(parse_adoption_list, raw) == "ADOPTION_LIST_INVALID", raw


def test_only_adopted_records_are_selected_and_the_rest_are_excluded() -> None:
    candidates = [record(i) for i in range(6)]
    selected, not_adopted = select_adopted(candidates, adopted(4, 1))
    assert [item.episode_id for item, _reason in selected] == ["episode-004", "episode-001"]  # the list's order
    assert not_adopted == 4
    assert select_adopted(candidates, []) == ((), 6)  # nothing adopted: everything is excluded (opt-in)


def test_an_adopted_record_that_is_missing_refuses_and_is_never_dropped() -> None:
    assert code_of(select_adopted, [record(0)], adopted(0, 9)) == "ADOPTED_RECORD_MISSING"
    assert code_of(select_adopted, [record(0), record(0)], adopted(0)) == "RECORD_INVALID"


# ---------------------------------------------------------------------------------------- inspection


def _samples() -> dict[str, str]:
    # built from fragments so this file does not itself look like a leaked credential to a scanner
    return {
        "PRIVATE_KEY_BLOCK": "-----BEGIN " + "RSA PRIVATE KEY-----",
        "AWS_ACCESS_KEY": "AK" + "IA" + "ABCDEFGHIJKLMNOP",
        "GITHUB_TOKEN": "gh" + "p_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8",
        "SLACK_TOKEN": "xo" + "xb-" + "1234567890-abcdefghij",
        "GOOGLE_API_KEY": "AI" + "za" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q",
        "API_KEY_PREFIX": "s" + "k-" + "proj1234567890abcdefghij",
        "JWT": "ey" + "J" + "hbGciOiJIUzI1NiJ9" + "." + "abcdefghijklmnop" + "." + "qrstuvwxyz012345",
        "BEARER_TOKEN": "Bear" + "er " + "abcdefghijklmnopqrstuvwx",
        "URL_CREDENTIALS": "https" + "://user:" + "hunter22@example.com/x",
        "SECRET_ASSIGNMENT": "pass" + "word = " + "correcthorse",
        "SECRET_ASSIGNMENT_JA": "パスワード" + "は" + "tanuki99",
        "LONG_HEX": "a1b2c3d4e5" * 4,
    }


def test_every_credential_class_is_detected_and_reported_by_label_only() -> None:
    for label, sample in _samples().items():
        found = scan_secrets(f"これはメモです。{sample} 以上です。")
        assert label in found, (label, found)


def test_ordinary_text_is_not_flagged() -> None:
    for text in (
        "最近、休日に近所の川沿いを散歩しながら写真を撮るのが楽しみになっています。",
        "I use a password manager, and tokens are explained in the docs.",
        "コミットは abc123 で、ページは 12 番です。",
        "https://example.com/path?x=1 を見てください。",
    ):
        assert scan_secrets(text) == (), text


def test_a_full_width_or_zero_width_spelling_does_not_bypass_the_scan() -> None:
    full_width = "".join(chr(ord(ch) + 0xFEE0) if "!" <= ch <= "~" else ch for ch in "AK" + "IA" + "ABCDEFGHIJKLMNOP")
    assert "AWS_ACCESS_KEY" in scan_secrets(full_width)
    split = "AK" + "\u200b" + "IA" + "ABCDEFGHIJKLMNOP"
    assert "AWS_ACCESS_KEY" in scan_secrets(split)


def test_inspection_refuses_private_fields_secrets_and_malformed_records() -> None:
    inspect_record(record(1))
    assert code_of(inspect_record, record(1, metadata={"nested": {"Hidden_Thought": "x"}})) == "PRIVATE_FIELD"
    secret = _samples()["GITHUB_TOKEN"]
    with pytest.raises(GovernanceRefusal) as caught:
        inspect_record(record(1, response=f"token は {secret} です"))
    assert caught.value.code == "SECRET_DETECTED" and secret not in str(caught.value) and "GITHUB_TOKEN" in caught.value.detail
    for bad in (record(1, user_input=""), record(1, response="   "), record(1, user_input="x" * (gov.MAX_TEXT_BYTES + 1)),
                record(1, response="a\x00b")):
        assert code_of(inspect_record, bad) == "RECORD_INVALID"
    assert code_of(inspect_record, CandidateRecord("", None, "a", "b", {})) == "RECORD_INVALID"


def test_a_scanner_that_cannot_decide_is_a_refusal() -> None:
    original = gov.scan_secrets

    def broken(_text: str) -> tuple[str, ...]:
        raise RuntimeError("scanner down")

    gov.scan_secrets = broken  # type: ignore[assignment]
    try:
        assert code_of(inspect_record, record(1)) == "SCAN_FAILED"
    finally:
        gov.scan_secrets = original  # type: ignore[assignment]


# ------------------------------------------------------------------------------------------- split


def test_the_split_is_deterministic_and_both_splits_are_non_empty() -> None:
    selected, _ = select_adopted([record(i) for i in range(20)], adopted(*range(20)))
    first = assign_splits(selected, seed=7)
    again = assign_splits(selected, seed=7)
    assert first == again
    splits = [item.split for item in first.records]
    assert splits.count("validation") == 2 and splits.count("train") == 18  # round(0.1 * 20)
    assert {item.split for item in assign_splits(selected, seed=8).records} == {"train", "validation"}
    small, _ = select_adopted([record(0), record(1)], adopted(0, 1))
    assert sorted(item.split for item in assign_splits(small, seed=1).records) == ["train", "validation"]


def test_equal_content_shares_a_split_and_duplicates_are_counted() -> None:
    same = dict(user_input="同じ入力です。", response="同じ応答です。")
    pool = [record(i, **same) if i < 3 else record(i) for i in range(12)]
    selected, _ = select_adopted(pool, adopted(*range(12)))
    for seed in range(25):
        result = assign_splits(selected, seed=seed)
        duplicate_splits = {item.split for item in result.records if item.record.episode_id in ("episode-000", "episode-001", "episode-002")}
        assert len(duplicate_splits) == 1  # never across the split
        assert result.duplicate_groups == 2
        by_split: dict[str, set[str]] = {"train": set(), "validation": set()}
        for item in result.records:
            by_split[item.split].add(item.content_sha256)
        assert not (by_split["train"] & by_split["validation"])


def test_too_few_or_all_identical_records_and_bad_parameters_refuse() -> None:
    one, _ = select_adopted([record(0)], adopted(0))
    assert code_of(assign_splits, one, seed=1) == "TOO_FEW_RECORDS"
    twin = [record(0, user_input="同じ。", response="同じ。"), record(1, user_input="同じ。", response="同じ。")]
    selected, _ = select_adopted(twin, adopted(0, 1))
    assert code_of(assign_splits, selected, seed=1) == "TOO_FEW_RECORDS"
    two, _ = select_adopted([record(0), record(1)], adopted(0, 1))
    for bad in (0.0, 1.0, -0.1, 1.5):
        assert code_of(assign_splits, two, seed=1, validation_fraction=bad) == "RECORD_INVALID"
    assert code_of(assign_splits, two, seed=True) == "RECORD_INVALID"  # type: ignore[arg-type]
    assert code_of(assign_splits, two, seed="1") == "RECORD_INVALID"  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------ govern


def test_govern_runs_adoption_then_inspection_then_the_split() -> None:
    candidates = [record(i) for i in range(10)]
    result, not_adopted = govern(candidates, adopted(*range(8)), seed=3)
    assert len(result.records) == 8 and not_adopted == 2
    assert all(item.reason == "Human adopted" for item in result.records)


def test_one_refused_record_refuses_the_whole_bundle() -> None:
    secret = _samples()["AWS_ACCESS_KEY"]
    candidates = [record(i) for i in range(6)]
    candidates[3] = record(3, user_input=f"鍵は {secret} です")
    assert code_of(govern, candidates, adopted(0, 1, 2, 3, 4, 5), seed=3) == "SECRET_DETECTED"
    # the same pool without the bad record's adoption is fine: exclusion is the default
    result, _ = govern(candidates, adopted(0, 1, 2, 4, 5), seed=3)
    assert len(result.records) == 5


# --------------------------------------------------------------------- review follow-up (PR #527)


def test_identifiers_and_reasons_are_closed_forms_and_scanned() -> None:
    credential = "AK" + "IA" + "ABCDEFGHIJKLMNOP"
    for bad_id in ("../etc/passwd", "has space", "日本語", "-leading", "x" * 201, " "):
        assert code_of(parse_adoption_list, {"schema": 1, "adopted": [{"episode_id": bad_id, "reason": "r"}]}) == "ADOPTION_LIST_INVALID", bad_id
    assert code_of(parse_adoption_list, {"schema": 1, "adopted": [{"episode_id": "a", "reason": "   "}]}) == "ADOPTION_LIST_INVALID"
    assert code_of(parse_adoption_list, {"schema": 1, "adopted": [{"episode_id": "a", "reason": "key " + credential}]}) == "ADOPTION_LIST_INVALID"
    assert code_of(parse_adoption_list, {"schema": 1.0, "adopted": [{"episode_id": "a", "reason": "r"}]}) == "ADOPTION_LIST_INVALID"
    assert code_of(inspect_record, CandidateRecord("ok-1", "bad context!", "入力です", "応答です", {})) == "RECORD_INVALID"
    assert code_of(inspect_record, CandidateRecord("a b", None, "入力です", "応答です", {})) == "RECORD_INVALID"
    inspect_record(CandidateRecord("experience-0f1e2d3c-aaaa-bbbb-cccc-1234567890ab", "conversation.default", "入力です", "応答です", {}))


def test_a_repeated_adoption_refuses_even_without_parsing_the_list() -> None:
    assert code_of(select_adopted, [record(0), record(1)], [Adoption("episode-000", "r"), Adoption("episode-000", "s")]) == "ADOPTION_LIST_INVALID"


def test_text_that_cannot_be_encoded_is_a_refusal_not_an_exception() -> None:
    assert code_of(inspect_record, record(1, user_input="lone surrogate \ud800 here")) == "RECORD_INVALID"


def test_every_invisible_format_character_is_removed_before_the_scan() -> None:
    key = "AK" + "IA" + "ABCDEFGHIJKLMNOP"
    for invisible in ("\u00ad", "\u200e", "\u202a", "\u2061", "\u200b", "\ufeff"):
        assert "AWS_ACCESS_KEY" in scan_secrets(key[:3] + invisible + key[3:]), repr(invisible)


def test_the_scan_labels_are_the_closed_set_and_the_scan_stays_fast_on_long_input() -> None:
    import time

    labels = {"PRIVATE_KEY_BLOCK", "AWS_ACCESS_KEY", "GITHUB_TOKEN", "SLACK_TOKEN", "GOOGLE_API_KEY", "API_KEY_PREFIX", "JWT",
              "BEARER_TOKEN", "URL_CREDENTIALS", "SECRET_ASSIGNMENT", "SECRET_ASSIGNMENT_JA", "LONG_HEX"}
    for sample in _samples().values():
        assert set(scan_secrets(sample)) <= labels
    started = time.monotonic()
    for text in ("a." * 8000, "https://" + "a" * 8000, "Bearer " + "a" * 8000, "password = " + "x" * 8000):
        scan_secrets(text)
    assert time.monotonic() - started < 5.0  # no catastrophic backtracking (measured well under a second)


def test_a_reason_with_a_lone_surrogate_or_nul_is_a_closed_refusal() -> None:
    for reason in ("note \ud800", "a\x00b", "   "):
        assert code_of(parse_adoption_list, {"schema": 1, "adopted": [{"episode_id": "a", "reason": reason}]}) == "ADOPTION_LIST_INVALID"
    assert gov.validate_reason("川沿いの散歩の記録") == "川沿いの散歩の記録"
