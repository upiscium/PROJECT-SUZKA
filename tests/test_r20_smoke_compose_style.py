"""Production composition mode, reply-style labels, header variants and the C0..C9 compose matrix of the smoke
(observation only, lab only).  No model, no GPU: the scripted fixture provider and fake providers."""

from __future__ import annotations

import json
from pathlib import Path
import stat
from typing import Any

import pytest
import yaml

from experiments.r20 import factory, header_variant, smoke, style_labels
from experiments.r20.guards import GuardRefusal
from experiments.r20.model_config import apply_config_overrides, validate_config_overrides
from experiments.r20.recording_provider import RecordingProvider, assembly_numbers, model_input_text, read_calls
from suzka.config.settings import load_settings
from suzka.persona.prompt_builder import PROMPT_HEADER


def code_of(function: Any, *args: Any, **kwargs: Any) -> str:
    with pytest.raises(GuardRefusal) as caught:
        function(*args, **kwargs)
    return caught.value.code


# ------------------------------------------------------------------ config overrides


def test_composition_overrides_are_validated_and_the_trace_is_enabled_automatically() -> None:
    assert validate_config_overrides({"prompt_composition.mode": "legacy"}) == {"prompt_composition.mode": "legacy"}
    found = validate_config_overrides({"prompt_composition.mode": "chat_roles_split"})
    assert found == {"prompt_composition.mode": "chat_roles_split", "conversation_trace.enabled": True}
    both = validate_config_overrides({"prompt_composition.mode": "chat_roles", "prompt_composition.history_window": 8})
    assert both["conversation_trace.enabled"] is True and both["prompt_composition.history_window"] == 8
    assert validate_config_overrides({"prompt_composition.history_window": 0}) == {"prompt_composition.history_window": 0}
    assert validate_config_overrides({"prompt_composition.history_window": 64}) == {"prompt_composition.history_window": 64}


@pytest.mark.parametrize(
    ("bad", "code"),
    [
        ({"prompt_composition.mode": "nonsense"}, "CONFIG_OVERRIDE_VALUE"),
        ({"prompt_composition.mode": 1}, "CONFIG_OVERRIDE_TYPE"),
        ({"prompt_composition.history_window": 65}, "CONFIG_OVERRIDE_VALUE"),
        ({"prompt_composition.history_window": -1}, "CONFIG_OVERRIDE_VALUE"),
        ({"prompt_composition.history_window": True}, "CONFIG_OVERRIDE_TYPE"),
        ({"prompt_composition.history_window": 2.0}, "CONFIG_OVERRIDE_TYPE"),
        ({"prompt_composition.max_history_bytes": 10}, "CONFIG_OVERRIDE_NOT_ALLOWED"),
        ({"prompt_composition.evidence_top_k": 3}, "CONFIG_OVERRIDE_NOT_ALLOWED"),
        ({"prompt_composition.mode": "chat_roles", "conversation_trace.enabled": False}, "CONFIG_OVERRIDE_TRACE_REQUIRED"),
        ({"prompt_composition.mode": "chat_roles", "prompt_composition.history_window": 21}, "CONFIG_OVERRIDE_VALUE"),
    ],
)
def test_bad_composition_overrides_are_refused(bad: dict[str, Any], code: str) -> None:
    assert code_of(validate_config_overrides, bad) == code


def test_a_bad_override_creates_no_subject(r20_base: Path) -> None:
    assert code_of(factory.create_subject, "S0", base=r20_base, config_overrides={"prompt_composition.mode": "x"}) == (
        "CONFIG_OVERRIDE_VALUE"
    )
    assert list(r20_base.iterdir()) == []


def test_the_subjects_config_file_holds_the_mode_and_the_trace_and_loads_under_the_production_validator(
    r20_base: Path,
) -> None:
    subject = factory.create_subject(
        "S0", base=r20_base, config_overrides=validate_config_overrides({"prompt_composition.mode": "chat_roles_split"}),
    )
    raw = yaml.safe_load(subject.config_path.read_text(encoding="utf-8"))
    assert raw["prompt_composition"]["mode"] == "chat_roles_split" and raw["conversation_trace"]["enabled"] is True
    settings = load_settings(subject.config_path)  # the production validator accepts it
    assert settings.prompt_composition.mode == "chat_roles_split" and settings.conversation_trace.enabled is True


def test_apply_leaves_the_other_composition_values_at_the_repository_default() -> None:
    raw: dict[str, Any] = {"prompt_composition": {"mode": "legacy", "history_window": 6, "max_history_bytes": 32768}}
    apply_config_overrides(raw, {"prompt_composition.mode": "chat_roles"})
    assert raw["prompt_composition"] == {"mode": "chat_roles", "history_window": 6, "max_history_bytes": 32768}
    assert raw["conversation_trace"]["enabled"] is True


# ------------------------------------------------------------------ style labels


@pytest.mark.parametrize(
    "text",
    [
        "そうなんですね。いかがでしたか？",
        "そうなんですね。今日はどうでしたか。",
        "それは大変でしたね。何かお手伝いできることはありますか。",
        "もしよければ、もう少し聞かせてもらえませんか。",
        "どんな写真を撮るのですか。",
        "今日は何を食べたんだろうか。",
        "それも楽しそうですね。どう思いますか?",
        "どこで撮ったのかな。",
        "「疲れていますか？」",
        "いいですね。ところで最近はいかがでしょうか。",
    ],
)
def test_the_matcher_finds_final_questions(text: str) -> None:
    assert style_labels.ends_with_question(text) is True
    assert style_labels.contains_question(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "それは良いですね。",
        "私はそれを素敵だと思います。",
        "おやすみなさい。ゆっくり休んでくださいね。",
        "まだ時間はかかるかもしれません。",  # trap: かもしれません
        "かなり楽しそうですね。",  # trap: かなり
        "なるほど、そうなのか。",  # a realisation, not a bare-か question
        "どうなるかは分かりません。",
        "また教えてください。",  # a request, not a question
        "",
        "   ",
    ],
)
def test_the_matcher_does_not_fire_on_statements_and_traps(text: str) -> None:
    assert style_labels.ends_with_question(text) is False


def test_a_question_in_the_middle_is_contained_but_does_not_end_the_reply() -> None:
    text = "どうでしたか。でも、私は楽しかったと思います。"
    assert style_labels.contains_question(text) is True
    assert style_labels.ends_with_question(text) is False
    assert style_labels.contains_question("まだ時間はかかるかもしれません。") is False


def test_own_view_markers_are_counted_without_double_counting() -> None:
    assert style_labels.own_view_markers("そうですか。") == 0
    assert style_labels.own_view_markers("私は好きです。私もそうだと思います。") == 3  # 私は, 私も, と思い
    assert style_labels.own_view_markers("いいなと思います。") == 1  # one hit, not two
    assert style_labels.own_view_markers("個人的には静かな時間が好きです。") == 1


def test_the_style_row_and_the_ack_only_proxy() -> None:
    short = style_labels.observe_style("share_1", "そうなんですね。散歩は楽しそうですね。写真はよく撮るのですか？")
    assert short["kind"] == "observed" and short["ends_with_question"] is True and short["own_view_markers"] == 0
    assert short["ack_only_proxy"] is True and "closes_without_question" not in short
    own = style_labels.observe_style("share_2", "私は片付けのあとの静けさが好きです。")
    assert own["ack_only_proxy"] is False and own["ends_with_question"] is False and own["own_view_markers"] == 1
    long_reply = style_labels.observe_style("share_3", "そうなんですね。" * 20 + "いかがですか？")
    assert long_reply["ack_only_proxy"] is False  # not short
    closing = style_labels.observe_style("closing", "おやすみなさい。")
    assert closing["closes_without_question"] is True
    assert style_labels.observe_style("closing", "おやすみなさい。何か夢は見ますか？")["closes_without_question"] is False


def test_style_rows_hold_only_numbers_and_booleans() -> None:
    row = style_labels.observe_style("share_1", "私は好きです。")
    assert all(isinstance(value, (bool, int, str)) for value in row.values())
    assert [key for key, value in row.items() if isinstance(value, str)] == ["kind"]


# ------------------------------------------------------------------ the personal script


def test_the_personal_script_constant() -> None:
    labels = [label for label, _text in smoke.PERSONAL_TURNS]
    assert labels == list(smoke.PERSONAL_LABELS) and smoke.SCRIPTS["personal"] is smoke.PERSONAL_TURNS
    assert labels[-1] == "closing" and labels.count("closing") == 1
    shares = [label for label in labels if label.startswith("share_")]
    assert shares == [f"share_{index}" for index in range(1, len(shares) + 1)] and len(shares) == 10
    assert labels[len(shares):-1] == ["followup_1", "followup_2"]
    assert dict(smoke.PERSONAL_TURNS)["closing"] == "おやすみなさい。"
    for label, text in smoke.PERSONAL_TURNS:
        if label.startswith("share_"):  # statements: no question mark, no interrogative ending
            assert "？" not in text and "?" not in text, label
            assert not style_labels.contains_question(text), label
    assert smoke.SCRIPTS["short"] is smoke.TURNS and smoke.SCRIPTS["long"] is smoke.LONG_TURNS  # untouched


# ------------------------------------------------------------------ header variants


class FakeChat:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def generate(self, prompt: str) -> str:
        self.calls.append(("generate", prompt))
        return "g"

    def generate_chat(self, system_text: str, user_text: str) -> str:
        self.calls.append(("generate_chat", (system_text, user_text)))
        return "c"

    def generate_messages(self, messages: Any) -> str:
        self.calls.append(("generate_messages", [dict(item) for item in messages]))
        return "m"


def test_the_presets_are_the_named_allow_list() -> None:
    assert header_variant.PRESET_NAMES == (
        "none", "no-forced-question", "own-view", "both", "merged", "merged-plain", "both-plain", "own-view-plain",
        "own-view-plain-jsonbare",
    )
    assert header_variant.PRESETS["none"] == ()
    assert header_variant.PRESETS["both"] == (header_variant.NO_FORCED_QUESTION, header_variant.OWN_VIEW)
    assert header_variant.NO_FORCED_QUESTION == (
        "Do not end every reply with a question. Ask a question only when you need information or are genuinely "
        "curious; otherwise end with a statement."
    )
    assert header_variant.OWN_VIEW.startswith("Do not only acknowledge what the user says.")
    assert header_variant.added_chars("none") == 0 and header_variant.added_chars("both") == len(
        "\n" + header_variant.NO_FORCED_QUESTION + "\n" + header_variant.OWN_VIEW
    )
    assert code_of(header_variant.check_preset, "free text") == "HEADER_VARIANT_UNKNOWN"
    assert header_variant.check_preset(None) == "none"


def test_the_system_text_gets_the_lines_on_the_chat_and_the_messages_path() -> None:
    inner = FakeChat()
    wrapper = header_variant.HeaderVariantProvider(inner, "own-view")
    assert wrapper.generate_chat("SYS", "USER") == "c"
    assert inner.calls[-1] == ("generate_chat", ("SYS\n" + header_variant.OWN_VIEW, "USER"))
    report = wrapper.take_record_extra()
    assert report is not None and report["applied"] is True and report["added_chars"] == header_variant.added_chars("own-view")
    messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "u2"}]
    assert wrapper.generate_messages(messages) == "m"
    sent = inner.calls[-1][1]
    assert sent[0] == {"role": "system", "content": "SYS\n" + header_variant.OWN_VIEW} and sent[1:] == messages[1:]
    assert messages[0]["content"] == "SYS"  # the caller's list is not mutated
    report = wrapper.take_record_extra()
    assert report is not None and report["path"] == "generate_messages" and report["applied"] is True


def test_no_system_message_and_the_generate_path() -> None:
    inner = FakeChat()
    wrapper = header_variant.HeaderVariantProvider(inner, "both")
    wrapper.generate_messages([{"role": "user", "content": "u"}])
    assert inner.calls[-1] == ("generate_messages", [{"role": "user", "content": "u"}])
    report = wrapper.take_record_extra()
    assert report is not None and report["applied"] is False and report["skipped"] == "no_system_message"
    header = "\n".join(PROMPT_HEADER)
    wrapper.generate(f"{header}\n\nrest")
    assert inner.calls[-1][1] == f"{header}\n{header_variant.NO_FORCED_QUESTION}\n{header_variant.OWN_VIEW}\n\nrest"
    wrapper.generate("no header here")
    assert inner.calls[-1][1] == "no header here"
    report = wrapper.take_record_extra()
    assert report is not None and report["skipped"] == "no_header"


def test_none_changes_nothing_and_the_wrapper_exposes_only_the_paths_the_inner_has() -> None:
    inner = FakeChat()
    wrapper = header_variant.HeaderVariantProvider(inner, "none")
    wrapper.generate_chat("S", "U")
    assert inner.calls[-1] == ("generate_chat", ("S", "U"))

    class Plain:
        def generate(self, prompt: str) -> str:
            return prompt

    assert getattr(header_variant.HeaderVariantProvider(Plain(), "both"), "generate_chat", None) is None
    assert getattr(header_variant.HeaderVariantProvider(Plain(), "both"), "generate_messages", None) is None


def test_the_recorder_records_the_messages_path_and_the_header_numbers_without_text(tmp_path: Path) -> None:
    wrapper = RecordingProvider(header_variant.HeaderVariantProvider(FakeChat(), "both"), tmp_path)
    wrapper.generate_messages([{"role": "system", "content": "SYS"}, {"role": "user", "content": "hello there"}])
    wrapper.generate_chat("SYS", "hello there")
    first, second = read_calls(tmp_path)
    assert first["method"] == "generate_messages" and second["method"] == "generate_chat"
    assert "hello there" in model_input_text(first)
    found = assembly_numbers(first)
    assert found["method"] == "generate_messages" and found["messages"] == 2 and found["prior_turn_messages"] == 0
    numbers = header_variant.numbers(first)
    assert numbers is not None and numbers["applied"] is True and "system_sent" not in numbers
    assert "system_sent" in first["header_variant"]  # the private file keeps the text actually sent
    assert all(not isinstance(value, str) or value in {"observed", "both", "generate_messages"} for value in numbers.values() if value)


# ------------------------------------------------------------------ flags and conditions


def args_for(base: Path, *extra: str) -> Any:
    return smoke.parser().parse_args(["--base", str(base), "--scripted", *extra])


def test_flag_validation_before_anything_exists(r20_base: Path) -> None:
    assert code_of(smoke._check_arguments, args_for(r20_base, "--header-variant", "own-view")) == (  # noqa: SLF001
        "HEADER_VARIANT_NEEDS_RECORD_MODEL_CALLS"
    )
    assert code_of(
        smoke._check_arguments,  # noqa: SLF001
        args_for(r20_base, "--header-variant", "own-view", "--record-model-calls", "--bare-chat"),
    ) == "HEADER_VARIANT_EXCLUDES_BARE_CHAT"
    assert code_of(
        smoke._check_arguments,  # noqa: SLF001
        args_for(r20_base, "--composition-mode", "chat_roles", "--record-model-calls", "--bare-chat"),
    ) == "COMPOSITION_MODE_EXCLUDES_ADAPTERS"
    with pytest.raises(SystemExit):
        args_for(r20_base, "--composition-mode", "nonsense")
    with pytest.raises(SystemExit):
        args_for(r20_base, "--header-variant", "free text")
    smoke._check_arguments(args_for(r20_base, "--composition-mode", "chat_roles_split", "--script", "personal"))  # noqa: SLF001
    assert list(r20_base.iterdir()) == []


def test_the_global_flags_are_refused_in_a_matrix(r20_base: Path) -> None:
    for flag, value in (("--composition-mode", "legacy"), ("--header-variant", "both")):
        args = args_for(r20_base, "--matrix", "--record-model-calls", "--matrix-conditions", "C0,C1", flag, value)
        assert code_of(smoke._check_arguments, args).startswith("MATRIX_EXCLUDES_")  # noqa: SLF001


def test_the_compose_condition_table() -> None:
    table = [(c.id, c.composition_mode, c.header_variant) for c in smoke.COMPOSE_CONDITIONS]
    assert table == [
        ("C0", "legacy", "none"), ("C1", "chat_roles_split", "none"), ("C2", "chat_roles_split", "no-forced-question"),
        ("C3", "chat_roles_split", "own-view"), ("C4", "chat_roles_split", "both"), ("C5", "legacy", "both"),
        ("C6", "chat_roles_split", "merged"), ("C7", "chat_roles_split", "merged-plain"),
        ("C8", "chat_roles_split", "both-plain"), ("C9", "chat_roles_split", "own-view-plain"),
    ]
    assert all(c.family == "C" and c.restore is None for c in smoke.COMPOSE_CONDITIONS)
    assert all(c.family == "X" for c in (*smoke.CONDITIONS, *smoke.EXTRA_CONDITIONS))
    assert [c.id for c in smoke.resolve_conditions(None)] == [c.id for c in smoke.CONDITIONS]  # the default is unchanged


def test_c_family_parsing_and_validation() -> None:
    chosen = smoke.resolve_conditions("C3, C0,C5")
    assert [c.id for c in chosen] == ["C3", "C0", "C5"]
    smoke.check_conditions(chosen, 5)
    assert code_of(smoke.resolve_conditions, "C0,X0") == "MATRIX_CONDITIONS_MIXED_FAMILIES"
    assert code_of(smoke.resolve_conditions, "X7,C1") == "MATRIX_CONDITIONS_MIXED_FAMILIES"
    assert code_of(smoke.resolve_conditions, "C10") == "MATRIX_CONDITIONS_INVALID"
    assert [c.id for c in smoke.resolve_conditions("C1,C4,C6,C7,C8,C9")] == ["C1", "C4", "C6", "C7", "C8", "C9"]
    assert code_of(smoke.resolve_conditions, "C1:w4") == "MATRIX_CONDITIONS_INVALID"  # no suffixes
    assert code_of(smoke.resolve_conditions, "C1,C1") == "MATRIX_CONDITIONS_INVALID"
    assert code_of(smoke.resolve_conditions, "C1,") == "MATRIX_CONDITIONS_INVALID"
    mixed = (smoke.COMPOSE_CONDITIONS[0], smoke.CONDITIONS[0])
    assert code_of(smoke.check_conditions, mixed, 1) == "MATRIX_CONDITIONS_MIXED_FAMILIES"
    assert code_of(smoke.check_conditions, smoke.COMPOSE_CONDITIONS, 7) == "MATRIX_TOO_MANY_SUBJECTS"  # 70 > 60
    smoke.check_conditions(smoke.COMPOSE_CONDITIONS, 6)  # 60 is allowed
    smoke.check_conditions(smoke.COMPOSE_CONDITIONS, 5)  # all ten ids x the repeat cap 5 = 50
    bad = smoke.Condition("C99", "x", None, composition_mode="legacy", header_variant="free")
    assert code_of(smoke.check_conditions, (bad,), 1) == "MATRIX_CONDITIONS_INVALID"
    assert code_of(smoke.check_conditions, (smoke.Condition("C99", "x", "header", composition_mode="legacy"),), 1) == (
        "MATRIX_CONDITIONS_INVALID"
    )


def test_the_x_family_is_unchanged_by_the_new_fields() -> None:
    assert [c.id for c in smoke.resolve_conditions("X0,X7,X10:w4")][:2] == ["X0", "X7"]
    assert code_of(smoke.resolve_conditions, "X99") == "MATRIX_CONDITIONS_INVALID"


def test_the_compose_table_columns() -> None:
    summaries = [
        {"id": "C1", "family": "C", "description": "chat_roles_split / header none", "completed_runs": 3, "subjects_planned": 3,
         "min_free_bytes": 5 * 1024**3, "persona": {"mean_response_chars": 123.4, "mean_lyrical_marker_hits": 1.25},
         "style": {"ends_with_question": {"true": 21, "of": 36}, "starts_with_ack": {"true": 9, "of": 36}, "mean_own_view_markers": 0.5,
                   "closes_without_question": {"true": 2, "of": 3}}},
        {"id": "C2", "family": "C", "description": "x", "completed_runs": 0, "subjects_planned": 3, "min_free_bytes": None,
         "persona": {}, "style": None},
    ]
    lines = smoke.matrix_table(summaries)
    assert lines[0].split()[:3] == ["cond", "what", "done"] and "ends_q" in lines[0] and "own_view" in lines[0]
    assert "closes w/o q" in lines[0] and "lyric hits" in lines[0] and "starts_ack" in lines[0] and "min free GiB" in lines[0] and "mean chars" in lines[0]
    assert "21/36 (0.58)" in lines[1] and "0.50" in lines[1] and "123" in lines[1] and "2/3" in lines[1] and "5.0" in lines[1]
    assert "1.25" in lines[1] and "9/36 (0.25)" in lines[1]
    assert lines[2].split()[-7:] == ["-"] * 7


# ------------------------------------------------------------------ scripted end to end


def matrix_args(base: Path, *extra: str) -> Any:
    return smoke.parser().parse_args(
        ["--base", str(base), "--scripted", "--matrix", "--record-model-calls", "--repeats", "1", "--script", "personal", *extra],
    )


def test_a_reduced_c_matrix_runs_end_to_end_and_reports_numbers_only(
    r20_base: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    code = smoke.main(
        ["--base", str(r20_base), "--scripted", "--matrix", "--record-model-calls", "--repeats", "1", "--script", "personal",
         "--matrix-conditions", "C0,C1,C4,C5"],
    )
    out = capsys.readouterr().out
    assert code == 0
    (path,) = sorted(r20_base.glob("results-smoke-matrix-*.json"))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    text = path.read_text(encoding="utf-8")
    top = json.loads(text)
    assert top["requested"]["conditions"] == ["C0", "C1", "C4", "C5"] and top["requested"]["family"] == "C"
    assert top["requested"]["script"] == "personal" and top["verdict"] is None and top["stopped"] is None
    assert top["completed_conditions"] == ["C0", "C1", "C4", "C5"]
    by_id = {item["id"]: item for item in top["conditions"]}
    assert by_id["C0"]["composition_mode"] == "legacy" and by_id["C1"]["composition_mode"] == "chat_roles_split"
    assert by_id["C4"]["header_variant"] == {"preset": "both", "added_chars": header_variant.added_chars("both")}
    assert by_id["C0"]["header_variant"] == {"preset": "none", "added_chars": 0}
    for item in by_id.values():
        (run,) = item["runs"]
        assert run["ended"] == "completed" and len(run["turns"]) == len(smoke.PERSONAL_TURNS)
        assert [turn["label"] for turn in run["turns"]] == list(smoke.PERSONAL_LABELS)
        assert all(turn["style"]["kind"] == "observed" for turn in run["turns"])
        assert run["turns"][-1]["style"]["closes_without_question"] is True  # the fixture answer is a statement
        style = item["style"]
        assert style["ends_with_question"] == {"true": 0, "of": 12} and style["closes_without_question"] == {"true": 1, "of": 1}
        assert item["aggregate"]["per_label"]["closing"]["style"]["closes_without_question"] == {"true": 1, "of": 1}
        assert "bare_chat" not in run or run["bare_chat"]["requested"] is False
    c1_run = by_id["C1"]["runs"][0]
    assert c1_run["composition"]["config_mode"] == "chat_roles_split" and c1_run["composition"]["conversation_trace_enabled"] is True
    assert by_id["C0"]["runs"][0]["composition"]["config_mode"] == "legacy"
    assert by_id["C0"]["runs"][0]["composition"]["conversation_trace_enabled"] is False
    # the header preset reached the model-call wrapper on the legacy path of the scripted provider (generate)
    assert by_id["C5"]["runs"][0]["header_variant"]["turns_applied"] == len(smoke.PERSONAL_TURNS)
    assert by_id["C0"]["runs"][0]["header_variant"]["turns_applied"] == 0
    first_turn = by_id["C5"]["runs"][0]["turns"][0]["header_variant"]
    assert first_turn["preset"] == "both" and first_turn["added_chars"] == header_variant.added_chars("both")
    # numbers only: no model text, no request text, no header text
    for forbidden in ("synthetic fixture answer", "最近、休日に近所の川沿い", header_variant.OWN_VIEW, "system_sent"):
        assert forbidden not in text and forbidden not in out
    private_rows = read_calls(Path(by_id["C5"]["runs"][0]["model_calls_file"]).parent)
    assert all(header_variant.OWN_VIEW in row["header_variant"]["system_sent"] for row in private_rows)
    assert "ends_q" in out and "closes w/o q" in out and "completed conditions: C0, C1, C4, C5" in out


def test_a_single_scripted_run_records_the_composition_and_the_header_variant(
    r20_base: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    code = smoke.main(
        ["--base", str(r20_base), "--scripted", "--record-model-calls", "--script", "personal", "--turns", "3",
         "--composition-mode", "chat_roles", "--header-variant", "own-view"],
    )
    capsys.readouterr()
    assert code == 0
    (path,) = sorted(r20_base.glob("results-smoke-*.json"))
    top = json.loads(path.read_text(encoding="utf-8"))
    assert top["composition"]["requested_mode"] == "chat_roles" and top["composition"]["config_modes"] == ["chat_roles"]
    assert top["composition"]["conversation_trace_enabled"] is True
    assert top["header_variant"] == {"preset": "own-view", "added_chars": header_variant.added_chars("own-view"), "turns_applied": 3}
    assert top["conversation_trace"]["requested"] is False and top["conversation_trace"]["config_applied"] is True
    assert top["aggregate"]["per_label"]["share_1"]["style"]["n"] == 1
    assert top["aggregate"]["persona"]["style"]["turns"] == 3


# ------------------------------------------------------------------ round 2: presets C6..C9 and starts_with_ack

PLAIN_LINE = " Keep the tone plain and conversational; avoid poetic or lyrical phrasing."
MERGED_LINE = (
    "Respond with your own view or observation, not just an acknowledgement of what the user said. Do not end every reply "
    "with a question: ask one only when you genuinely need an answer; otherwise finish with a statement."
)


def test_round_two_preset_text_is_pinned_exactly_and_the_old_presets_are_unchanged() -> None:
    presets = header_variant.PRESETS
    assert presets["merged"] == (MERGED_LINE,)
    assert presets["merged-plain"] == (MERGED_LINE + PLAIN_LINE,)
    assert presets["both-plain"] == (header_variant.NO_FORCED_QUESTION, header_variant.OWN_VIEW + PLAIN_LINE)
    assert presets["own-view-plain"] == (header_variant.OWN_VIEW + PLAIN_LINE,)
    assert presets["both"] == (header_variant.NO_FORCED_QUESTION, header_variant.OWN_VIEW)
    assert presets["own-view"] == (header_variant.OWN_VIEW,) and presets["none"] == ()
    assert header_variant.added_text("merged-plain") == "\n" + MERGED_LINE + PLAIN_LINE
    for name in ("merged", "merged-plain", "both-plain", "own-view-plain"):
        assert header_variant.check_preset(name) == name


def test_the_header_variant_flag_accepts_the_new_presets() -> None:
    for name in ("merged", "merged-plain", "both-plain", "own-view-plain"):
        assert smoke.parser().parse_args(["--base", "x", "--header-variant", name]).header_variant == name
    with pytest.raises(SystemExit):
        smoke.parser().parse_args(["--base", "x", "--header-variant", "merged-poetic"])


def test_the_new_preset_reaches_the_messages_path() -> None:
    inner = FakeChat()
    wrapper = header_variant.HeaderVariantProvider(inner, "own-view-plain")
    wrapper.generate_messages([{"role": "system", "content": "SYS"}, {"role": "user", "content": "u"}])
    assert inner.calls[-1][1][0]["content"] == "SYS\n" + header_variant.OWN_VIEW + PLAIN_LINE


@pytest.mark.parametrize(
    "text",
    [
        "そうなんですね。散歩は楽しそうです。",
        "なるほど、面白い話ですね。",
        "いいですね。",
        "「そうですね」と思いました。",  # a leading bracket is skipped
        "それは素敵ですね。",
        "それは楽しそうですね。",
        "了解です。",
    ],
)
def test_starts_with_ack_positives(text: str) -> None:
    assert style_labels.starts_with_ack(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "私は川沿いの散歩が好きです。",
        "そうなんです、私もよく歩きます。",  # trap: そうなんです (no ね) is not a listed acknowledgement
        "いい天気ですね。",  # trap: starts with いい but not いいですね
        "いいえ、違います。",
        "川沿いの散歩はいいですね。",  # an ack-like phrase, but NOT at the start
        "散歩について私は、なるほど面白いと思います。",  # trap: なるほど later in the reply
        "それは私も同じです。",  # それは without ですね
        "それはあなたの趣味についてとても長い話で聞いていてとても楽しいですね。",  # ですね beyond the first 20 chars
        "",
        "   ",
    ],
)
def test_starts_with_ack_negatives_and_traps(text: str) -> None:
    assert style_labels.starts_with_ack(text) is False


def test_starts_with_ack_is_in_the_style_row() -> None:
    assert style_labels.observe_style("share_1", "なるほど。私は好きです。")["starts_with_ack"] is True
    assert style_labels.observe_style("share_2", "私は好きです。")["starts_with_ack"] is False
    assert style_labels.observe_style("closing", "おやすみなさい。")["starts_with_ack"] is False
    row = style_labels.observe_style("share_1", "なるほど。")
    assert [key for key, value in row.items() if isinstance(value, str)] == ["kind"]


def test_a_reduced_round_two_matrix_runs_end_to_end(r20_base: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = smoke.main(
        ["--base", str(r20_base), "--scripted", "--matrix", "--record-model-calls", "--repeats", "1", "--script", "personal",
         "--matrix-conditions", "C1,C6,C7,C8,C9"],
    )
    out = capsys.readouterr().out
    assert code == 0
    (path,) = sorted(r20_base.glob("results-smoke-matrix-*.json"))
    text = path.read_text(encoding="utf-8")
    top = json.loads(text)
    assert top["completed_conditions"] == ["C1", "C6", "C7", "C8", "C9"]
    by_id = {item["id"]: item for item in top["conditions"]}
    for name, preset in (("C6", "merged"), ("C7", "merged-plain"), ("C8", "both-plain"), ("C9", "own-view-plain")):
        item = by_id[name]
        assert item["composition_mode"] == "chat_roles_split"
        assert item["header_variant"] == {"preset": preset, "added_chars": header_variant.added_chars(preset)}
        (run,) = item["runs"]
        assert run["ended"] == "completed"
        assert item["style"]["starts_with_ack"]["of"] == 12
    assert by_id["C1"]["header_variant"]["preset"] == "none"
    private = read_calls(Path(by_id["C7"]["runs"][0]["model_calls_file"]).parent)
    assert private and all(PLAIN_LINE.strip() in row["header_variant"]["system_sent"] for row in private)
    for forbidden in (PLAIN_LINE.strip(), "system_sent", "synthetic fixture answer"):
        assert forbidden not in text and forbidden not in out
    assert "starts_ack" in out and "lyric hits" in out and "completed conditions: C1, C6, C7, C8, C9" in out
