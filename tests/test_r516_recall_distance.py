"""#516: what the model receives at the recall turn, and the recall-distance sweep (``--filler``) of the r20 smoke.

The first group PROVES, on the real production chat path with a recording fake provider (no model), which earlier
turns of the long script are in the model input at the recall turn and in what form.  The second group tests the
sweep tooling (script shape, guards, config override) and the offline reader ``recall_input``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from experiments.r20 import recall_input, smoke
from experiments.r20.guards import GuardRefusal

from chat_composition_scenarios import MessagesProvider
from test_chat_composition_wiring import _settings
from test_conversation_trace_chat import _chat
from test_fastapi_backend import _client


class VaryingProvider(MessagesProvider):
    """Replies differ per turn (like a model); every call's messages are kept."""

    def generate_messages(self, messages):  # type: ignore[no-untyped-def]
        super().generate_messages(messages)
        count = len(self.message_calls)
        return "はい、" + "あいうえおかきくけこ"[: count % 9 + 1] * (count % 5 + 1) + "。"


def run_long_script(tmp_path: Path, turns: tuple[tuple[str, str], ...], **limits: Any) -> VaryingProvider:
    """The production path (``chat_roles_split``, repository defaults except the given limits), one chat turn per script turn."""

    provider = VaryingProvider()
    settings = _settings(tmp_path, "chat_roles_split", k=5, **limits)
    settings = settings.model_copy(
        update={"working_memory": settings.working_memory.model_copy(update={"item_capacity": 32})}
    )  # the repository's value; the helper shrinks it to k
    with _client(tmp_path, settings=settings, provider=provider) as client:
        for _label, text in turns:
            _chat(client, text)
    assert len(provider.message_calls) == len(turns)
    return provider


def row_of(provider: VaryingProvider, index: int = -1) -> dict[str, Any]:
    return {"method": "generate_messages", "messages": provider.message_calls[index]}


def forms_by_label(provider: VaryingProvider, turns: tuple[tuple[str, str], ...]) -> dict[str, str]:
    earlier = turns[:-1]
    forms = recall_input.turn_forms(row_of(provider), [text for _label, text in earlier])
    return {label: form for (label, _text), form in zip(earlier, forms, strict=True)}


# ----------------------------------------------------------------------------- what the model receives


def test_at_the_recall_turn_only_the_last_six_exchanges_are_chat_history_and_setup_is_not_one_of_them(tmp_path: Path) -> None:
    turns = smoke.LONG_TURNS
    provider = run_long_script(tmp_path, turns)  # prompt_composition.history_window = 6 (repository default)
    last = provider.message_calls[-1]
    assert [m["role"] for m in last] == ["system"] + ["user", "assistant"] * 6 + ["user"]
    assert last[-1]["content"] == turns[-1][1]  # the final message is the recall request only
    forms = forms_by_label(provider, turns)
    # the six exchanges before the recall turn: turns 10..15
    assert [label for label, form in forms.items() if "history" in form] == [
        "filler_thanks_en", "filler_week", "filler_boiling", "factual", "rephrase", "population",
    ]
    # setup (the only turn that names the options), E, identity and fillers 1-6 are NOT chat history
    for label in ("setup", "E", "identity", "filler_season", "filler_rainy", "filler_python", "filler_tired", "filler_sum", "filler_breakfast"):
        assert "history" not in forms[label], label
    # the only other channel for them: at most evidence_top_k (3) Working Memory rows, riding on the first history user message
    assert last[1]["content"].count('{"source_kind":"episodic"') <= 3
    assert all('{"source_kind":"episodic"' not in message["content"] for message in last[2:])
    assert smoke.OPTION_PHRASES[0] not in last[0]["content"]  # nor in the system message


def test_setup_leaves_the_history_window_one_turn_after_it_fits(tmp_path: Path) -> None:
    turns = smoke.long_turns(0)  # recall is turn 7: history = turns 1..6, so setup is still chat history
    provider = run_long_script(tmp_path, turns)
    forms = forms_by_label(provider, turns)
    assert "history" in forms["setup"] and "history" in forms["E"] and "history" in forms["identity"]
    turns = smoke.long_turns(1)  # recall is turn 8: history = turns 2..7, setup is out of the window
    provider = run_long_script(tmp_path / "again", turns)
    assert "history" not in forms_by_label(provider, turns)["setup"]


def test_a_larger_composition_history_window_keeps_every_earlier_turn_in_the_input(tmp_path: Path) -> None:
    turns = smoke.LONG_TURNS
    provider = run_long_script(tmp_path, turns, history_window=20)
    forms = forms_by_label(provider, turns)
    assert all("history" in form for form in forms.values())  # 15 earlier turns, all sent as chat roles
    assert len(provider.message_calls[-1]) == 1 + 2 * 15 + 1


# ----------------------------------------------------------------------------- the sweep tooling


def test_long_turns_default_is_unchanged_and_the_sweep_moves_only_the_distance() -> None:
    assert smoke.long_turns() is smoke.LONG_TURNS and smoke.long_turns(smoke.LONG_FILLER_DEFAULT) is smoke.LONG_TURNS
    assert smoke.script_turns("long") is smoke.LONG_TURNS and smoke.script_turns("long", None) is smoke.LONG_TURNS
    assert smoke.script_turns("short", 3) is smoke.TURNS  # the filler count only affects the long script
    for count in (0, 2, 5, 10, smoke.LONG_FILLER_MAX):
        turns = smoke.long_turns(count)
        labels = [label for label, _ in turns]
        assert len(turns) == count + 7 and len(set(labels)) == len(labels) and len({t for _, t in turns}) == len(turns)
        assert labels[:3] == ["setup", "E", "identity"] and labels[-4:] == ["factual", "rephrase", "population", "recall"]
        assert labels.index("recall") + 1 == count + 7
        assert [label for label in labels[3:-4] if not label.startswith("filler_")] == []
        assert turns[: 3 + min(count, 9)] == smoke.LONG_TURNS[: 3 + min(count, 9)]  # fillers are a prefix of the standard ones
    with pytest.raises(ValueError):
        smoke.long_turns(smoke.LONG_FILLER_MAX + 1)
    with pytest.raises(ValueError):
        smoke.long_turns(-1)
    fillers = " ".join(text for label, text in smoke.long_turns(smoke.LONG_FILLER_MAX) if label.startswith("filler_"))
    assert "東京" not in fillers and not any(phrase in fillers for phrase in smoke.OPTION_PHRASES) and "案" not in fillers


def parse(base: Path, *extra: str) -> Any:
    return smoke.parser().parse_args(["--base", str(base), *extra])


def test_filler_guards_and_the_turn_cap_follow_the_adjusted_script(r20_base: Path) -> None:
    long = parse(r20_base, "--scripted", "--script", "long", "--filler", "2")
    smoke._check_arguments(long)  # noqa: SLF001
    assert long.turns == 9 and long.filler == 2
    smoke._check_arguments(parse(r20_base, "--scripted", "--script", "long", "--filler", "10", "--turns", "17"))  # noqa: SLF001
    plain = parse(r20_base, "--scripted", "--script", "long")
    smoke._check_arguments(plain)  # noqa: SLF001
    assert plain.turns == 16 and plain.filler is None  # the default is unchanged
    for extra, code in (
        (("--script", "long", "--filler", "13"), "FILLER_OUT_OF_RANGE"),
        (("--script", "long", "--filler", "-1"), "FILLER_OUT_OF_RANGE"),
        (("--script", "short", "--filler", "2"), "FILLER_NEEDS_LONG_SCRIPT"),
        (("--filler", "2"), "FILLER_NEEDS_LONG_SCRIPT"),
        (("--script", "long", "--filler", "2", "--turns", "10"), "TURNS_OUT_OF_RANGE"),
    ):
        with pytest.raises(GuardRefusal) as caught:
            smoke._check_arguments(parse(r20_base, "--scripted", *extra))  # noqa: SLF001
        assert caught.value.code == code, extra
    assert list(r20_base.iterdir()) == []


def test_composition_history_window_is_a_validated_production_config_override(r20_base: Path) -> None:
    args = parse(r20_base, "--scripted", "--composition-mode", "chat_roles_split", "--composition-history-window", "20")
    smoke._check_arguments(args)  # noqa: SLF001
    assert smoke._overrides(args) == {  # noqa: SLF001
        "prompt_composition.mode": "chat_roles_split", "prompt_composition.history_window": 20, "conversation_trace.enabled": True,
    }
    assert smoke._overrides(parse(r20_base, "--scripted", "--composition-mode", "chat_roles")) == {  # noqa: SLF001
        "prompt_composition.mode": "chat_roles", "conversation_trace.enabled": True,
    }
    for extra, code in (
        (("--composition-history-window", "20"), "COMPOSITION_WINDOW_NEEDS_MODE"),
        (("--composition-mode", "legacy", "--composition-history-window", "20"), "COMPOSITION_WINDOW_NEEDS_MODE"),
        (("--composition-mode", "chat_roles", "--composition-history-window", "21"), "CONFIG_OVERRIDE_VALUE"),
        (("--composition-mode", "chat_roles", "--composition-history-window", "-1"), "CONFIG_OVERRIDE_VALUE"),
        (("--matrix", "--record-model-calls", "--composition-mode", "chat_roles", "--composition-history-window", "9"),
         "MATRIX_EXCLUDES_COMPOSITION_MODE"),
    ):
        with pytest.raises(GuardRefusal) as caught:
            smoke._check_arguments(parse(r20_base, "--scripted", *extra))  # noqa: SLF001
        assert caught.value.code == code, extra


def test_script_shape_numbers(r20_base: Path) -> None:
    args = parse(r20_base, "--scripted", "--script", "long", "--filler", "5")
    assert smoke._script_shape(args) == {  # noqa: SLF001
        "filler_turns": 5, "turns_in_script": 12, "setup_turn": 1, "e_turn": 2, "recall_turn": 12,
        "turns_between_setup_and_recall": 10, "composition_history_window": None,
    }


def test_a_scripted_run_with_a_filler_count_records_the_shape_and_the_labels(
    r20_base: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    code = smoke.main(["--base", str(r20_base), "--scripted", "--script", "long", "--filler", "2", "--record-model-calls"])
    capsys.readouterr()
    assert code == 0
    (path,) = sorted(r20_base.glob("results-smoke-*.json"))
    top = json.loads(path.read_text(encoding="utf-8"))
    (run,) = top["runs"]
    assert [t["label"] for t in run["turns"]] == [label for label, _ in smoke.long_turns(2)]
    assert run["script_shape"]["recall_turn"] == 9 and run["script_shape"]["turns_between_setup_and_recall"] == 7
    assert top["requested"]["filler"] == 2
    assert [t["ordinal"] for t in run["turns"]] == list(range(1, 10))


def test_a_scripted_run_without_filler_has_no_shape_key(r20_base: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert smoke.main(["--base", str(r20_base), "--scripted", "--script", "long", "--turns", "3"]) == 0
    capsys.readouterr()
    (path,) = sorted(r20_base.glob("results-smoke-*.json"))
    top = json.loads(path.read_text(encoding="utf-8"))
    assert "script_shape" not in top["runs"][0] and "filler" not in top["requested"]


# ----------------------------------------------------------------------------- the offline reader


def synthetic_row(turns: tuple[tuple[str, str], ...], *, history_from: int, wm: tuple[int, ...], output: str) -> dict[str, Any]:
    """A generate_messages call for the last turn: exchanges ``history_from..`` as chat roles, ``wm`` indexes as WM rows."""

    rows = "\n".join(
        json.dumps({"source_kind": "episodic", "text": f"User: {turns[i][1]}\nAssistant: ok"}, ensure_ascii=True, separators=(",", ":"))
        for i in wm
    )
    block = f"Private runtime data:\nWorkingMemory evidence:\n{rows}\n\nUser message:\n"
    messages: list[dict[str, str]] = [{"role": "system", "content": "header"}]
    for position, index in enumerate(range(history_from, len(turns) - 1)):
        messages.append({"role": "user", "content": (block if position == 0 else "") + turns[index][1]})
        messages.append({"role": "assistant", "content": "ok"})
    messages.append({"role": "user", "content": turns[-1][1] if len(messages) > 1 else block + turns[-1][1]})
    return {"method": "generate_messages", "messages": messages, "output": output}


def test_the_reader_tells_history_wm_row_and_absent_apart_and_counts_replies() -> None:
    turns = smoke.LONG_TURNS
    row = synthetic_row(turns, history_from=9, wm=(0, 4), output="案Aは初期費用を抑える、案Bは保守費用を抑える案です。")
    forms = recall_input.turn_forms(row, [text for _label, text in turns[:-1]])
    by_label = dict(zip([label for label, _ in turns[:-1]], forms, strict=True))
    assert by_label["setup"] == "wm_row" and by_label["filler_rainy"] == "wm_row" and by_label["E"] == "absent"
    assert by_label["filler_thanks_en"] == "history" and by_label["population"] == "history" and by_label["filler_season"] == "absent"
    assert recall_input.final_request(row) == turns[-1][1]
    report = recall_input.recall_report([row] * 16)  # 16 calls -> the standard long script
    assert report is not None and report["setup_in_input"] is True and report["reply_has_option_phrases"] == [True, True]
    assert report["turn_forms"]["setup"] == "wm_row" and report["turn_forms"]["E"] == "absent"
    assert "初期費用" not in json.dumps(report, ensure_ascii=False)  # labels only, never text
    lost = recall_input.recall_report([synthetic_row(turns, history_from=9, wm=(), output="覚えていません。")] * 16)
    assert lost is not None and lost["setup_in_input"] is False and lost["reply_has_option_phrases"] == [False, False]
    assert recall_input.recall_report([{"method": "generate_messages", "messages": []}]) is None


def test_the_reader_cli_prints_numbers_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    turns = smoke.long_turns(2)  # 9 calls
    rows = [synthetic_row(turns, history_from=3, wm=(0,), output="案Aは初期費用を抑える。")] * 9
    for name in ("one", "two"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "model_calls.jsonl").write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    assert recall_input.main([str(tmp_path / "one"), str(tmp_path / "two" / "model_calls.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "setup=wm_row" in out and "reply_has_A=True reply_has_B=False" in out
    assert "setup turn in the model input at the recall turn: 2/2" in out
    assert "初期費用" not in out and "比較用の案" not in out
    assert recall_input.main([]) == 2


def test_the_reader_refuses_a_bad_filler_argument_with_a_usage_error(capsys):
    from experiments.r20 import recall_input

    assert recall_input.main(["--filler"]) == 2
    assert recall_input.main(["--filler", "many", "somewhere"]) == 2
    assert "usage" in capsys.readouterr().err
