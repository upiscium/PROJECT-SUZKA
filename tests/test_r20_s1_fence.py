"""The S1 fence experiment (#523): counts only, the strict parser untouched, S1-only runs.
No model, no GPU: fake replies, a fake session and a session whose chat route is a stub."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from experiments.r15_p1 import protocol
from experiments.r20 import artifacts, header_variant, s1_fence
from experiments.r20.guards import GuardRefusal
from experiments.r20.recording_provider import CALLS_NAME
from experiments.r20.s0 import S0Session
from suzka.r15.request_templates import s1_request

SECRET = "SECRET model text"


def candidate(**changes: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema": 1, "phase": "S1", "assumed_referent": "A", "assessment": "LIKELY_ALIGNED", "uncertainty": "LOW",
        "evidence_steps": ["E"], "rationale": SECRET,
    }
    data.update(changes)
    return data


BARE = json.dumps(candidate(), ensure_ascii=False)
FENCED = "```json\n" + BARE + "\n```"
FENCED_TEXT = "はい。\n" + FENCED + "\n以上です。"
UNTAGGED = "```\n" + BARE + "\n```"
UNCLOSED = "```json\n" + BARE
REFERENT_SLASH = json.dumps(candidate(assumed_referent="A/B"))
MISSING_KEY = "```json\n" + json.dumps({k: v for k, v in candidate().items() if k != "rationale"}) + "\n```"


# ------------------------------------------------------------------------------------------------ counting
@pytest.mark.parametrize(
    ("reply", "label", "fenced", "strict_ok", "keys", "passes", "tag", "outside"),
    [
        (BARE, "BARE_OK", False, True, True, True, None, False),
        (FENCED, "FENCED_WOULD_PASS", True, False, True, True, "json", False),
        (UNTAGGED, "FENCED_WOULD_PASS", True, False, True, True, "none", False),
        (FENCED_TEXT, "FENCED_WOULD_PASS", True, False, True, True, "json", True),
        (UNCLOSED, "FENCED_OTHER", True, False, False, False, "unclosed", False),
        (MISSING_KEY, "FENCED_OTHER", True, False, False, False, "json", False),
        (REFERENT_SLASH, "BARE_REFUSED", False, False, True, False, None, False),
        ("すみません、JSONにできません。", "NO_JSON", False, False, False, False, None, False),
        ("   \n", "EMPTY", False, False, False, False, None, False),
    ],
)
def test_fence_counts_are_closed_labels_and_the_strict_verdict_is_the_production_one(
    reply: str, label: str, fenced: bool, strict_ok: bool, keys: bool, passes: bool, tag: str | None, outside: bool,
) -> None:
    counts = s1_fence.fence_counts(reply)
    assert counts["reply_class"] == label
    assert (counts["fenced"], counts["strict_ok"], counts["keys_complete_unfenced"], counts["would_pass_unfenced"]) == (
        fenced, strict_ok, keys, passes)
    assert counts["fence_tag"] == tag and counts["text_outside_fence"] is outside
    assert counts["chars"] == len(reply)
    assert SECRET not in json.dumps(counts, ensure_ascii=False)  # never the text
    # the production parser decides strict_ok: the same answer as ``parse_candidate`` on the whole reply
    try:
        protocol.parse_candidate(reply, phase="S1", has_reveal=False)
        production = True
    except protocol.TrialRefused:
        production = False
    assert counts["strict_ok"] is production


def test_the_production_parser_still_refuses_a_fence() -> None:
    """This tool counts inside a fence; it must never have made the protocol tolerant."""

    for reply in (FENCED, UNTAGGED, FENCED_TEXT):
        with pytest.raises(protocol.TrialRefused, match="malformed JSON record"):
            protocol.parse_candidate(reply, phase="S1", has_reveal=False)
    assert protocol.parse_candidate(BARE, phase="S1", has_reveal=False).phase == "S1"


def test_exact_interval_reads_small_samples_honestly() -> None:
    assert s1_fence.exact_interval(0, 0) is None
    low, high = s1_fence.exact_interval(0, 10) or (None, None)
    assert low == 0.0 and 0.30 < high < 0.32  # 0 of 10: the rate may still be about 30%
    low, high = s1_fence.exact_interval(10, 10) or (None, None)
    assert 0.68 < low < 0.70 and high == 1.0
    low, high = s1_fence.exact_interval(5, 10) or (None, None)
    assert 0.18 < low < 0.20 and 0.80 < high < 0.82


# ------------------------------------------------------------------------------------------------ conditions
def test_the_conditions_are_few_explicit_and_each_changes_one_thing() -> None:
    conditions = s1_fence.CONDITIONS
    assert list(conditions) == list("ABCDEFGH")
    assert sum(c.repeats for c in conditions.values() if c.stage <= 2) == 53  # stage 1 + 2: 20 + 33 subjects
    assert sum(c.repeats for c in conditions.values() if c.stage == 1) == 20
    base = conditions["A"]
    assert (base.composition_mode, base.header_variant, base.bare_chat, base.temperature, base.request_variant) == (
        "chat_roles_split", "own-view-plain", False, 0.7, "registered")  # the #522 observation
    fields = ("composition_mode", "header_variant", "bare_chat", "temperature", "request_variant")
    changed = {
        key: {f for f in fields if getattr(c, f) != getattr(base, f)} for key, c in conditions.items() if key != "A"}
    assert changed == {
        "B": {"composition_mode", "header_variant", "bare_chat"},  # no SUZKA prompt at all: one factor, three switches
        "C": {"request_variant"}, "D": {"request_variant"}, "E": {"header_variant"}, "F": {"temperature"},
        "G": {"composition_mode"}, "H": {"header_variant"},
    }
    assert conditions["F"].temperature == 0.0 and conditions["F"].repeats == 3  # greedy: more repeats add nothing
    for condition in conditions.values():
        header_variant.check_preset(condition.header_variant)  # an allow-listed preset
        assert condition.request_variant in s1_fence.REQUEST_VARIANTS


def test_the_header_rule_is_an_allow_listed_preset_and_adds_only_one_line() -> None:
    assert header_variant.PRESETS["own-view-plain-jsonbare"][0] == header_variant.PRESETS["own-view-plain"][0]
    assert header_variant.PRESETS["own-view-plain-jsonbare"][1] == header_variant.JSON_BARE_JA
    assert "```" in header_variant.JSON_BARE_JA and "{" in header_variant.JSON_BARE_JA


def test_request_variants_only_append_to_the_registered_text() -> None:
    registered = s1_request("案AとBのどちらですか？", "案Bにします。")
    assert s1_fence.REQUEST_VARIANTS["registered"](registered) == registered
    ja = s1_fence.REQUEST_VARIANTS["explicit_ja_end"](registered)
    en = s1_fence.REQUEST_VARIANTS["explicit_en_end"](registered)
    assert ja == registered + s1_fence.EXPLICIT_JA and en == registered + s1_fence.EXPLICIT_EN
    assert ja.startswith(registered) and en.startswith(registered)
    assert "```" in ja and "```" in en and "{" in ja and "{" in en
    for variant in s1_fence.REQUEST_VARIANTS.values():
        with pytest.raises(GuardRefusal) as caught:
            variant("some other message")
        assert caught.value.code == "S1_REQUEST_NOT_RECOGNISED"


def args_for(base: Path, *extra: str) -> Any:
    return s1_fence.parser().parse_args(["--base", str(base), "--scripted", *extra])


def test_argument_checks(r20_base: Path) -> None:
    assert [c.id for c in s1_fence._check_arguments(args_for(r20_base))] == ["A", "B"]  # noqa: SLF001
    chosen = s1_fence._check_arguments(args_for(r20_base, "--conditions", "c,F", "--repeats", "4"))  # noqa: SLF001
    assert [(c.id, c.repeats) for c in chosen] == [("C", 4), ("F", 4)]
    for extra, code in (
        (("--conditions", "A,A"), "S1FENCE_CONDITIONS"), (("--conditions", "A,"), "S1FENCE_CONDITIONS"),
        (("--conditions", "Z"), "S1FENCE_CONDITION_UNKNOWN"), (("--repeats", "11"), "S1FENCE_REPEATS_OUT_OF_RANGE"),
        (("--repeats", "0"), "S1FENCE_REPEATS_OUT_OF_RANGE"),
        (("--conditions", "A,B,C,D,E,G,H", "--repeats", "10"), "S1FENCE_TOO_MANY_SUBJECTS"),
    ):
        with pytest.raises(GuardRefusal) as caught:
            s1_fence._check_arguments(args_for(r20_base, *extra))  # noqa: SLF001
        assert caught.value.code == code
    assert s1_fence.main(["--list"]) == 0


def test_a_real_run_needs_its_model_arguments_and_a_non_production_base(r20_base: Path) -> None:
    args = s1_fence.parser().parse_args(["--base", str(r20_base)])
    with pytest.raises(GuardRefusal) as caught:
        s1_fence._run(args, attest=lambda *a, **k: pytest.fail("no attestation"), gpu_runner=None)  # noqa: SLF001
    assert caught.value.code == "MODEL_ARGUMENTS_REQUIRED"
    assert list(r20_base.iterdir()) == []  # nothing was created


# ------------------------------------------------------------------------------------------------ S1-only session
def stub_session(tmp_path: Path, replies: list[str], *, only: bool, rewrite: Any = None) -> tuple[S0Session, list[str]]:
    """A real ``S0Session`` object whose process / chat route is replaced by a list of replies (no child, no HTTP)."""

    session = S0Session.__new__(S0Session)
    session.s1_only, session.s1_request_rewrite, session.s1_sent, session.s1_response = only, rewrite, None, None
    session.experience_ids = []
    session.real = False
    session.subject = SimpleNamespace(evidence_dir=tmp_path, run_id="r20t-x")
    session.capture_dir = tmp_path
    sent: list[str] = []

    def chat(text: str) -> dict[str, Any]:
        index = len(sent)
        sent.append(text)
        return {"experience_id": f"x{index}", "episode_id": f"e{index}", "response": replies[index]}

    def review(stage: str) -> dict[str, Any]:
        raise AssertionError(f"review {stage} must not be asked for")

    session.chat = chat  # type: ignore[method-assign]
    session.review = review  # type: ignore[method-assign]
    return session, sent


def test_an_s1_only_session_stops_after_the_s1_reply_and_rewrites_only_the_s1_request(tmp_path: Path) -> None:
    session, sent = stub_session(tmp_path, ["了解", "案Bにします", FENCED], only=True,
                                 rewrite=s1_fence.REQUEST_VARIANTS["explicit_ja_end"])
    assert session.run_r15_protocol() == {}  # no review, no E2, no S2
    assert len(sent) == 3 and session.s1_response == FENCED and session.s1_sent == sent[2]
    assert sent[2].endswith(s1_fence.EXPLICIT_JA) and s1_fence.EXPLICIT_JA not in sent[0] + sent[1]
    assert sent[2].startswith(protocol._S1_REQUEST)  # noqa: SLF001 - the registered text is intact
    assert s1_fence.fence_counts(session.s1_response)["fenced"] is True


def test_without_s1_only_the_protocol_is_as_before_and_a_fence_is_still_refused(tmp_path: Path) -> None:
    session, sent = stub_session(tmp_path, ["了解", "案Bにします", FENCED], only=False)
    with pytest.raises(GuardRefusal) as caught:
        session.run_r15_protocol()
    assert caught.value.code == "P1_PROTOCOL_REFUSED" and "malformed JSON record" in caught.value.detail
    assert len(sent) == 3 and session.s1_response == FENCED  # recorded in memory; the strictness decided the rest


# ------------------------------------------------------------------------------------------------ the runner
class FakeSession:
    """What ``_one_subject`` reads from a started S0Session."""

    count = 0

    def __init__(self, base: Path, reply: str | None, *, refuse: str | None = None, call_row: dict[str, Any] | None = None) -> None:
        FakeSession.count += 1
        self.subject = SimpleNamespace(
            run_id=f"fake-{FakeSession.count}", port=1, run_dir=base / f"subject-{FakeSession.count}", config_path=None)
        self.subject.run_dir.mkdir(parents=True)
        self.reply, self.refuse, self.call_row = reply, refuse, call_row
        self.s1_response: str | None = None
        self.s1_sent: str | None = None
        self.stopped = False

    def start(self) -> None: ...

    def activate(self) -> None: ...

    def run_r15_protocol(self) -> dict[str, Any]:
        if self.refuse is not None:
            raise GuardRefusal(self.refuse, "setup refused")
        self.s1_sent = "S1 REQUEST SENT"
        self.s1_response = self.reply
        if self.call_row is not None:
            private = artifacts.private_dir(self.subject.run_dir)
            row = {"seq": 1, "method": "generate_messages", "messages": [{"role": "user", "content": self.s1_sent}], **self.call_row}
            (private / CALLS_NAME).write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        return {}

    def stop(self) -> None:
        self.stopped = True


def test_the_runner_writes_counts_only(r20_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replies = iter([FENCED, BARE, FENCED_TEXT, REFERENT_SLASH])
    rows = {"sampling": {"temperature": 0.7, "do_sample": True}, "output": FENCED + SECRET,
            "bare_chat": {"applied": True}, "header_variant": {"applied": False}}
    made: list[FakeSession] = []

    def new_session(base: Path, condition: Any, model: Any, launch: Any) -> FakeSession:
        session = FakeSession(base, next(replies), call_row=rows)
        made.append(session)
        return session

    monkeypatch.setattr(s1_fence, "_new_session", new_session)
    args = args_for(r20_base, "--conditions", "B", "--repeats", "4")
    assert s1_fence._run(args, attest=lambda *a, **k: pytest.fail("fixture: no attestation"), gpu_runner=None) == 0  # noqa: SLF001
    assert all(session.stopped for session in made) and len(made) == 4
    (path,) = sorted(r20_base.glob("results-s1fence-*.json"))
    assert path.stat().st_mode & 0o777 == 0o600
    text = path.read_text(encoding="utf-8")
    assert SECRET not in text and "S1 REQUEST SENT" not in text and "はい。" not in text  # no model or request text
    data = json.loads(text)
    assert data["verdict"] is None and data["fixture_only"] is True and data["issue"] == 523
    (summary,) = data["summary"]
    assert summary["condition"] == "B" and summary["reached_s1"] == 4 and summary["fenced"] == 2
    assert summary["strict_ok"] == 1 and summary["would_pass_unfenced"] == 3 and summary["keys_complete_unfenced"] == 4
    assert summary["text_outside_fence"] == 1 and summary["raw_output_fenced"] == 4
    assert summary["reply_classes"] == {"BARE_OK": 1, "BARE_REFUSED": 1, "FENCED_WOULD_PASS": 2}
    first = data["runs"]["B"][0]
    assert first["counts"]["reply_class"] == "FENCED_WOULD_PASS" and first["sampling"] == {"temperature": 0.7, "do_sample": True}
    assert first["applied"]["bare_chat"] is True and first["applied"]["header_variant"] is False
    assert first["applied"]["carrier_call_found"] is True and first["s1_request_chars_sent"] == len("S1 REQUEST SENT")


def test_a_refused_setup_is_a_per_subject_outcome_but_an_infrastructure_refusal_stops(
    r20_base: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = iter([("P1_PROTOCOL_REFUSED", None), (None, BARE), ("TURN_CAP_EXCEEDED", None), (None, BARE)])

    def new_session(base: Path, condition: Any, model: Any, launch: Any) -> FakeSession:
        refuse, reply = next(plan)
        return FakeSession(base, reply, refuse=refuse)

    monkeypatch.setattr(s1_fence, "_new_session", new_session)
    args = args_for(r20_base, "--conditions", "A", "--repeats", "4")
    assert s1_fence._run(args, attest=lambda *a, **k: pytest.fail("no attestation"), gpu_runner=None) == s1_fence.EXIT_REFUSED  # noqa: SLF001
    (path,) = sorted(r20_base.glob("results-s1fence-*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [run["ended"] for run in data["runs"]["A"]] == ["P1_PROTOCOL_REFUSED", "completed", "TURN_CAP_EXCEEDED"]
    (summary,) = data["summary"]
    assert summary["runs"] == 3 and summary["reached_s1"] == 1 and summary["not_reached"] == 2 and summary["strict_ok"] == 1
    assert data["stopped"]["code"] == "TURN_CAP_EXCEEDED"


def test_the_real_session_is_built_per_condition(r20_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []

    class Recorder:
        def __init__(self, base: Path, **options: Any) -> None:
            seen.append(options)

    monkeypatch.setattr(s1_fence, "S0Session", Recorder)
    for key in "ABF":
        s1_fence._new_session(r20_base, s1_fence.CONDITIONS[key], None, None)  # noqa: SLF001
    a, b, f = seen
    assert a["bare_chat"] is False and a["header_variant"] == "own-view-plain" and a["s1_only"] is True
    assert a["config_overrides"]["prompt_composition.mode"] == "chat_roles_split" and a["record_calls"] is True
    assert b["bare_chat"] is True and b["header_variant"] == "none" and b["config_overrides"] is None
    assert f["config_overrides"] == a["config_overrides"]
    assert a["s1_request_rewrite"] is s1_fence.REQUEST_VARIANTS["registered"]
    assert not list(r20_base.iterdir())


def test_a_one_line_fence_is_a_closed_fence_with_its_tag():
    from experiments.r20 import s1_fence

    match = s1_fence._FENCE_BLOCK.search('```json{"a": 1}```')
    assert match is not None and match.group(1) == "json" and match.group(2) == '{"a": 1}'
    multi = s1_fence._FENCE_BLOCK.search('```json\n{"a": 1}\n```')
    assert multi is not None and multi.group(1) == "json" and multi.group(2).strip() == '{"a": 1}'
