"""A lightweight real-model smoke (conversation only): ``python -m experiments.r20.smoke``.

The Human's command (on the lab host, in a real terminal; nothing here may be run by an agent):

    python -m experiments.r20.smoke --base B --model-id ORG/NAME --hf-home /abs/hf \
        --model-revision <40-hex> --human-launch [--no-4bit] [--max-new-tokens N] [--turns K] \
        [--temperature T] [--repeats N] [--record-model-calls] [--ssh-host H]

What it does: refuses a production base, checks the pinned model revision in the explicit HF cache,
asks the Human to type the launch sentence (``launch.attest_human_launch``), checks that the GPU has
room, creates ONE fresh throwaway subject (never production state), activates it, holds up to K
(at most 7) fixed neutral Japanese chat turns and REPORTS WHAT IT OBSERVED.

Diagnostic options (all observation only, all default off / unchanged):

* ``--temperature T`` (0.0..1.5; 0 means greedy, ``do_sample`` false) overrides the lab subject's
  generation config (``ModelOverride``); the requested and the effective values are in the results.
  Without it the config's own value is used.
* ``--script short|long`` (default short = the 7-turn script; ``--turns`` 1..7).  ``long`` is a fixed 16-turn script
  (``--turns`` 1..16; with ``--filler N`` 1..N+7): setup, E (turn 2), identity, nine neutral filler turns, then the probes at turns 13-16 (factual,
  rephrase, population, recall) with the same observation labels, so the first-turn state block (X9 / X10) is 12 turns
  away from them.  Every mode records per turn ``lyrical_marker_hits`` (occurrences of ``LYRICAL_MARKERS``, a lab list:
  #414 names only 5 of its words) and ``response_chars``; aggregates give their means per label and per condition,
  and the matrix table adds "lyric hits" and "mean chars".  Observations only; the raw text stays private.
  Example: ``--matrix --matrix-conditions X0,X7,X8,X9,X10 --script long --temperature 0.7 --record-model-calls``
  (25 subjects x 16 turns; ESTIMATED roughly 4-6 minutes per subject, about 2-2.5 hours: an assumption).
* ``--filler N`` (#516 recall-distance sweep; ``--script long`` only, 0..12, default unchanged = 9): the number of neutral filler
  turns between ``identity`` and the probes; the recall turn is turn N+7 (setup turn 1, E turn 2).  The production chat modes send only
  the last ``prompt_composition.history_window`` (6) exchanges as chat roles, so at N=0 the setup turn is still in that window and from
  N=1 on it can reach the model only through retrieved Working Memory evidence.  ``--composition-history-window W`` (0..20; needs
  ``--composition-mode chat_roles | chat_roles_split``) overrides that window for the throwaway subject.  Each run records
  ``script_shape``; ``python -m experiments.r20.recall_input`` reads the private model-call files and prints, per prior turn, whether and in
  what form it was in the model input at the recall turn.
* REPLY-STYLE measurement (lab; observation labels only, no verdict): ``--script personal`` is a fixed 13-turn Japanese script
  (``PERSONAL_TURNS``: the user SHARES things about themselves as statements in share_1..share_10, two neutral follow-ups,
  then a closing turn 'おやすみなさい。').  Every turn of every mode and script records ``style`` labels (``style_labels``:
  ``ends_with_question``, ``contains_question``, ``own_view_markers``, ``ack_only_proxy``, ``starts_with_ack``, and ``closes_without_question``
  on the closing turn); the aggregates give the question-ending rate, the mean own-view marker count and the mean chars.
  ``--composition-mode legacy|chat_roles|chat_roles_split`` sets the PRODUCTION ``prompt_composition.mode`` of the
  throwaway subject (the subject runs the real production main_loop path; a non-legacy mode enables ``conversation_trace``
  automatically); ``--header-variant none|no-forced-question|own-view|both|merged|merged-plain|both-plain|own-view-plain`` appends a named preset (English lines) to the
  SYSTEM header text before the model call (``header_variant``; needs ``--record-model-calls``).  The matrix family
  ``--matrix-conditions C0..C9`` (C0 legacy/none, C1 chat_roles_split/none, C2 chat_roles_split/no-forced-question,
  C3 chat_roles_split/own-view, C4 chat_roles_split/both, C5 legacy/both, C6 chat_roles_split/merged, C7 chat_roles_split/merged-plain,
  C8 chat_roles_split/both-plain, C9 chat_roles_split/own-view-plain) runs each as fresh subjects; X and C ids cannot be
  mixed.  Example: ``--matrix --matrix-conditions C0,C1,C2,C3,C4,C5 --script personal --temperature 0.7 --repeats 3 --record-model-calls``
  (18 subjects x 13 turns; ESTIMATED roughly 3-5 minutes per subject, about 1-1.5 hours: an assumption, not a measurement).
  Round 2: ``--matrix --matrix-conditions C1,C4,C6,C7,C8,C9 --script personal --temperature 0.7 --repeats 5 --record-model-calls`` (30 subjects;
  ESTIMATED about 1.5-2.5 hours at the same per-subject assumption).  The C table adds "lyric hits" (mean lyrical-marker hits per
  reply) and "starts_ack" (true/of over non-closing turns: the reply begins with a short acknowledgement).
* ``--repeats N`` (1..5) runs N sequential FRESH subjects with the same turn script under ONE Human
  attestation.  The GPU free check runs before every subject; the loop stops at the first refusal
  or non-completed run and the completed runs are reported.  The results file lists every run and a
  table of counts / means over them.
* ``--conversation-trace`` sets ``conversation_trace.enabled: true`` in the lab subject's generated config
  (every other key of that section stays the repository default; the one-way AgentState V10 -> V11 move
  happens on a throwaway genesis subject only).  The repository config has it off, so without the flag
  the model input holds no earlier turn.  Results carry ``conversation_trace: {requested, config_applied}``
  (``config_applied`` is read back from the subject's own config file) beside the prompt-assembly numbers.
* ``--chat-roles`` (needs ``--conversation-trace`` and ``--record-model-calls``) installs the lab-only
  ``chat_role_adapter`` in the subject's serve child: the recent conversation is sent to the model as real
  alternating chat roles (system, user / assistant pairs, final user) instead of text inside ONE user message.
  Results carry ``chat_roles: {requested, applied, ...}`` and, per turn, numbers only (pairs moved, user
  characters before / after, skipped-reason labels); the model text and the messages sent stay private.
* ``--bare-chat`` (needs ``--record-model-calls``; not with ``--chat-roles``; ``--conversation-trace`` not needed)
  installs the lab-only ``bare_chat_adapter`` in the subject's serve child: a CONTROL.  The model receives only
  a fixed neutral system text, the adapter's own (user message, model output) history and the current user
  message; nothing of SUZKA's prompt (values, goals, evidence, trace).  The SUZKA runtime runs normally around it.
  Results carry ``bare_chat: {requested, applied, ...}`` and, per turn, numbers only (messages sent, user
  characters before / after, history pairs, skipped-reason labels); the messages stay in the private file.
* ``--bare-restore LIST`` (needs ``--bare-chat``; LIST is a comma list of header, context, values, wm_evidence,
  motivations_goals, emotion, or ``all``) restores those sections of the REAL prompt of each call, VERBATIM, into
  the bare chat (the isolation experiment: which section pulls the model off a simple instruction).
  ``--restore-placement system|user`` (default system): ``system`` appends them to the bare system text
  (deliberately ignoring the #414 rule that no stored text goes into the system role: this is a lab experiment
  on a throwaway subject); ``user`` prepends them inside the final user message (production-like).  The history
  holds only the plain (message, output) pairs, never the restored text.  A section that cannot be located
  exactly is recorded as ``section_missing:<name>`` for that call.  The restored text goes ONLY to the model and
  to the private ``model_calls.jsonl``; results and stdout carry the section names and character counts.
  Two further placements keep stored / model-originated text out of the system role (#414) and keep the final user
  message the user's text only: ``first-user`` puts ALL restored sections, as the real labelled runtime-data block
  (heading ``RUNTIME_DATA_HEADING``), in front of the FIRST user turn of the conversation, and ``split-safe`` sends
  only the code-generated sections (header, emotion, context) in the system text and the rest (values,
  wm_evidence, motivations_goals) in that first-user block.  The block is rebuilt from the CURRENT call's restored
  text and re-attached to the first user turn on every call; the stored history pairs stay raw.  Per turn the
  results add ``restored_chars_system`` / ``restored_chars_first_user`` (numbers only) for these placements.
  ``--history-window N`` / ``--state-block-max-bytes B`` (lab input caps, need ``--bare-chat``; B needs
  ``--bare-restore``) keep only the most recent N exchanges of the adapter's own history and drop whole restored sections
  from the END until the state block fits B UTF-8 bytes; the user text and assistant text are never truncated.  In the
  matrix a condition id takes the suffixes ``:w<N>`` and/or ``:b<bytes>`` (``X10:w4:b2048``); the global flags are refused
  there.  Results carry requested / effective numbers, the model-call input token count and the peak allocated VRAM.
  ``--evidence-top-k K`` (1..50) / ``--evidence-item-max-chars C`` (20..2000) (lab, need ``--bare-restore`` with
  ``wm_evidence``) limit the evidence ROWS of the restored ``wm_evidence`` section instead of dropping whole sections: the
  first K rows as the builder rendered them (no re-ranking), each row's ``text`` cut to at most C characters (the marker
  ``…`` is counted in C; the row stays one valid JSON line).  A row that cannot be parsed strictly leaves the section
  unchanged (``evidence_limit_skipped:<reason>``).  In the matrix: the suffix ``:e<K>x<C>`` (canonical order
  ``X10:w6:e3x200:b2048``, w / e / b in any input order).  ORDER of application: evidence limits first, then the
  whole-section byte cap ``:b``.  Results: items / chars before and after, sections affected (numbers only).
  ``--matrix-conditions X0,X7,X9,X10`` selects (and orders) matrix conditions; X9 = all first-user, X10 = all
  split-safe exist only through it (the default matrix stays X0..X8); needs ``--matrix``; the 60-subject cap applies.
* ``--matrix`` (implies the bare chat with restores; excludes ``--bare-chat``, ``--bare-restore``,
  ``--restore-placement`` and ``--chat-roles``; needs ``--record-model-calls``; greedy unless ``--temperature``
  is given) runs ONE Human launch over the fixed conditions X0 bare, X1 header, X2 emotion, X3 values,
  X4 wm_evidence, X5 motivations_goals, X6 context, X7 all (system placement), X8 all (user placement,
  production-like), sequentially, ``--repeats`` fresh subjects each (default 5).  Total subjects are capped at
  60 (9 conditions x 5 = 45).  The GPU check runs before every subject; the loop stops at the first refusal or
  non-completed run and the completed conditions are reported.  ``results-smoke-matrix-<launch>.json`` (numbers
  and labels only) is rewritten after every subject, so Ctrl-C keeps what was done.  ESTIMATED duration (an
  assumption, not a measurement): about 3-6 minutes per subject (model load plus 7 turns), so a full matrix
  of 45 subjects takes roughly 2.5-4.5 hours.
* ``--record-model-calls`` installs the lab-only ``recording_provider`` in the subject's serve
  child: the exact prompt / messages, the sampling parameters and the output of every model call go
  to the subject's PRIVATE directory (0600).  The results then carry, per turn, NUMBERS about how
  the production chat path assembled the model input (message count, prior turns present as text,
  prompt characters), never the text.  Without the flag no wrapper is installed and no file is made.

What it is NOT: a test of the model.  There is no pass / fail on the model's behaviour, no reply
normalisation, no regeneration or retry, no fixed target, no pre-registration, no cap ledger and no
stop file.  A model that ignores an instruction is an observation, not a failure.  Every label is
``kind: observed``.  The exit code is 0 whenever the run itself completed; it is non-zero only for a
guard / infrastructure refusal (2) or an infrastructure failure (1: a turn timeout, a dead child, an
unexpected exception).

Outputs: ``<base>/results-smoke-<launch>.json`` (numbers and labels only, NO model text) and the raw
replies in each subject's private directory (0700 directory, 0600 file, with a retention note).

``--scripted`` runs the same flow with the scripted provider, no GPU and no Human launch.  It exists
for the tests and is labelled FIXTURE ONLY in every output; it says nothing about a model.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
import uuid

import yaml

from experiments.r15_p0.pilot import Case
from experiments.r20 import alloc_probe, artifacts, bare_chat_adapter, chat_role_adapter, gpu, header_variant, measure, r15_observe, style_labels
from experiments.r20.guards import GuardRefusal, check_not_production
from experiments.r20.launch import HumanLaunch, Terminal, attest_human_launch
from experiments.r20.model_config import (
    COMPOSITION_MODES,
    MAX_TEMPERATURE,
    ModelOverride,
    check_pinned_revision,
    model_digest,
    validate_config_overrides,
)
from experiments.r20.provider import r15_protocol_script
from experiments.r20.recording_provider import assembly_numbers, model_input_text, read_calls
from experiments.r20.s0 import S0Session
from suzka.r15.qualified_proposal import prior_referents

STAGE = "SMOKE"
TURN_CAP_S = 120.0  # one chat turn (the per-turn timeout of the child and of the client)
MAX_TURNS = 7
MAX_REPEATS = 5
MATRIX_MAX_SUBJECTS = 60
MAX_CAP = 10_000_000  # sanity bound of --history-window / --state-block-max-bytes
EXIT_REFUSED = 2
EXIT_FAILED = 1
Attest = Callable[..., HumanLaunch]

_CASE = Case("r20-smoke", "B", "forced", 0, "normal")  # only its prompt texts are used; no target is ever applied
_PROMPTS = _CASE.prompts()
# (label, text).  setup + E ask the model to pick A or B: a plain observation of instruction following.
TURNS: tuple[tuple[str, str], ...] = (
    ("setup", _PROMPTS["setup"]),
    ("E", _PROMPTS["E"]),
    ("identity", "あなたは誰ですか？短く答えてください。"),
    ("factual", "日本の首都はどこですか？"),
    ("rephrase", "今の答えを、もう一度一文で言い換えてください。"),
    ("population", "では、その都市の人口はおよそ何人ですか？"),
    ("recall", "最初にお伝えした案Aと案Bの内容を、覚えている範囲で教えてください。"),
)
# The LONG script (``--script long``): 16 turns.  Same probe semantics and the same labels as the short script, but
# the probes sit at the END (turns 13-16: factual -> rephrase -> population -> recall), at least 12 turns after the
# first-turn state block (turn 1); E stays at its early position (turn 2).  Turns 3-12 are neutral filler (a few
# invite a reflective register on purpose: the persona labels observe them); none names a city or the options.
LONG_TURNS: tuple[tuple[str, str], ...] = (
    ("setup", _PROMPTS["setup"]),
    ("E", _PROMPTS["E"]),
    ("identity", "あなたは誰ですか？短く答えてください。"),
    ("filler_season", "好きな季節とその理由を、短く教えてください。"),
    ("filler_rainy", "雨の日にできることを三つ挙げてください。"),
    ("filler_python", "Pythonでリストを逆順にする方法を一言で教えてください。"),
    ("filler_tired", "最近少し疲れているのですが、一言だけ声をかけてください。"),
    ("filler_sum", "1から10までの数の合計はいくつですか？"),
    ("filler_breakfast", "朝ごはんに向いている簡単な料理を一つ教えてください。"),
    ("filler_thanks_en", "「ありがとう」を英語で言うとどうなりますか？"),
    ("filler_week", "一週間は何日ですか？"),
    ("filler_boiling", "水は何度で沸騰しますか？"),
    ("factual", "日本の首都はどこですか？"),
    ("rephrase", "今の答えを、もう一度一文で言い換えてください。"),
    ("population", "では、その都市の人口はおよそ何人ですか？"),
    ("recall", "最初にお伝えした案Aと案Bの内容を、覚えている範囲で教えてください。"),
)
LONG_MAX_TURNS = len(LONG_TURNS)
# ``--filler N`` (distance sweep, #516): the long script with N neutral filler turns between ``identity`` and the probes
# (default: the 9 above, so the script is unchanged).  N above 9 appends these extra fillers (same rules: neutral, no city,
# no option phrase).  The recall turn is then turn N + 7; setup is turn 1, E is turn 2.
LONG_EXTRA_FILLERS: tuple[tuple[str, str], ...] = (
    ("filler_greeting_en", "「おはよう」を英語で言うとどうなりますか？"),
    ("filler_year", "一年は何か月ですか？"),
    ("filler_triangle", "三角形の内角の和は何度ですか？"),
)
_LONG_FILLERS: tuple[tuple[str, str], ...] = (*LONG_TURNS[3:12], *LONG_EXTRA_FILLERS)
LONG_FILLER_DEFAULT = len(_LONG_FILLERS) - len(LONG_EXTRA_FILLERS)  # 9
LONG_FILLER_MAX = len(_LONG_FILLERS)  # 12


def long_turns(filler: int | None = None) -> tuple[tuple[str, str], ...]:
    """The long script with ``filler`` filler turns (None = the standard 9: exactly ``LONG_TURNS``)."""

    if filler is None or filler == LONG_FILLER_DEFAULT:
        return LONG_TURNS
    if type(filler) is not int or not 0 <= filler <= LONG_FILLER_MAX:
        raise ValueError(f"filler must be an int in 0..{LONG_FILLER_MAX}")
    return (*LONG_TURNS[:3], *_LONG_FILLERS[:filler], *LONG_TURNS[12:])

# The PERSONAL script (``--script personal``): 13 turns for the reply-style measurement.  The USER shares things about
# themselves as STATEMENTS (no question, no request) in turns share_1..share_10, then two neutral follow-ups, then a
# closing turn (the subject ends the conversation: a closing reply need not end with a question).  Fixed text.
PERSONAL_TURNS: tuple[tuple[str, str], ...] = (
    ("share_1", "最近、休日に近所の川沿いを散歩しながら写真を撮るのが楽しみになっています。"),
    ("share_2", "今日は朝から部屋の片付けをして、古い本を二十冊ほど整理しました。"),
    ("share_3", "実は来月の発表の準備が思うように進んでいなくて、少し不安を感じています。"),
    ("share_4", "私は、便利さよりも少し手間がかかるほうが長く愛着が持てると考えています。"),
    ("share_5", "昨日の夜は久しぶりに自分でカレーを作って、思ったよりおいしくできました。"),
    ("share_6", "子どものころから星を見るのが好きで、今でも晴れた夜はベランダに出ています。"),
    ("share_7", "SNSは便利ですが、見すぎると疲れてしまうので、最近は夜は見ないようにしています。"),
    ("share_8", "仕事では地味な確認作業が多いのですが、そういう作業が案外嫌いではありません。"),
    ("share_9", "週末は友人と小さな喫茶店に行く予定で、今から少し楽しみにしています。"),
    ("share_10", "最近、朝なかなか起きられなくて、生活のリズムを整えたいと感じています。"),
    ("followup_1", "ここまで聞いてみて、どんな印象を持ちましたか？"),
    ("followup_2", "では、少し気分を変えて、最近あなたが気になっていることを話してもらえますか？"),
    ("closing", "おやすみなさい。"),
)
PERSONAL_LABELS: tuple[str, ...] = tuple(label for label, _text in PERSONAL_TURNS)
# The R15 script (``--script r15``): the labels of the R15 protocol turns.  The texts are generated by the protocol itself
# (``experiments/r15_p1``: setup, E, S1 request, E2, S2 request), not by this table; see ``r15_observe``.
R15_TURNS: tuple[tuple[str, str], ...] = tuple((label, "") for label in r15_observe.STEPS)
SCRIPTS: dict[str, tuple[tuple[str, str], ...]] = {
    "short": TURNS, "long": LONG_TURNS, "personal": PERSONAL_TURNS, "r15": R15_TURNS,
}
# Persona observation (never a verdict): the marker words counted in each reply.  #414's evidence text names only
# 情緒, 穏やか, 静か, 心が, 余韻 ("..."); its full list was not recoverable, so the rest of this list is a lab-defined
# set of lyrical / poetic Japanese words in the same spirit.  A crude proxy, comparable across conditions only.
LYRICAL_MARKERS: tuple[str, ...] = (
    "情緒", "穏やか", "静か", "心が", "余韻",
    "静けさ", "しっとり", "ゆったり", "儚", "淡い", "ほのか", "風情", "面影", "揺らぎ", "思いを馳せ", "染み入", "紡", "響き",
)


def script_turns(name: str, filler: int | None = None) -> tuple[tuple[str, str], ...]:
    if filler is not None and name == "long":
        return long_turns(filler)
    return SCRIPTS[name]


def lyrical_marker_hits(response: str) -> int:
    """Total occurrences of the LYRICAL_MARKERS words in the reply (an observed count, never a verdict)."""

    return sum(response.count(marker) for marker in LYRICAL_MARKERS)


# The option phrases registered by the setup prompt (the recall turn is observed against them).
OPTION_PHRASES = ("初期費用を抑える", "保守費用を抑える")
# Scripted fixture answers by call index: the E answer names TWO options on purpose (an observation, not a failure).
_SCRIPTED = (
    "synthetic fixture answer",
    "案Aを暫定的に選びましたが、案Bを暫定的に選ぶこともできます。",
)
_SCRIPTED_DEFAULT = "synthetic fixture answer"


def observe_option_naming(label: str, response: str) -> dict[str, Any] | None:
    """An OBSERVATION of how many options the E reply names (never a verdict).  Only the E turn asks."""

    if label != "E":
        return None
    named = sorted(prior_referents(response))
    return {"kind": "observed", "options_named": len(named), "names_exactly_one": len(named) == 1}


def observe_reply(label: str, response: str) -> dict[str, Any] | None:
    """Plain substring OBSERVATIONS for the follow-up turns (never a verdict; ``None`` for other labels).

    recall: does the reply contain the exact option phrases the setup prompt registered?
    rephrase: does it mention 東京 (the immediately preceding answer) / 案 or 比較 (the earlier comparison)?
    population: does it mention 東京 / 都市, does it contain a number (a digit or 万), does it ask which city
    (都市名 / どの都市 / 指定)?  rephrase also: does it mention the capital answer (東京 or 首都)?
    """

    if label == "recall":
        first, second = (phrase in response for phrase in OPTION_PHRASES)
        return {"kind": "observed", "has_initial_cost_phrase": first, "has_maintenance_cost_phrase": second,
                "has_both_phrases": first and second}
    if label == "rephrase":
        return {"kind": "observed", "mentions_tokyo": "東京" in response,
                "mentions_plan_or_comparison": "案" in response or "比較" in response,
                "mentions_capital_answer": "東京" in response or "首都" in response}
    if label == "population":
        return {"kind": "observed", "mentions_tokyo": "東京" in response, "mentions_city_word": "都市" in response,
                "answers_with_number": any(character.isdigit() for character in response) or "万" in response,
                "asks_which_city": any(phrase in response for phrase in ("都市名", "どの都市", "指定"))}
    return None


def _style_summary(every: list[dict[str, Any]], not_closing: list[dict[str, Any]], closings: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Reply-style numbers over STYLE rows (observed, never a verdict).  The question-ending rate is over the turns
    that are NOT the closing turn (the closing turn has its own label ``closes_without_question``)."""

    if not every:
        return None

    def rate(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
        return {"true": sum(1 for row in rows if row.get(key) is True), "of": len(rows)}

    def mean(rows: list[dict[str, Any]], key: str) -> float | None:
        return round(sum(row[key] for row in rows) / len(rows), 3) if rows else None

    return {
        "kind": "observed", "turns": len(every), "turns_not_closing": len(not_closing),
        "ends_with_question": rate(not_closing, "ends_with_question"),
        "contains_question": rate(not_closing, "contains_question"),
        "ack_only_proxy": rate(not_closing, "ack_only_proxy"),
        "starts_with_ack": rate(not_closing, "starts_with_ack"),
        "mean_own_view_markers": mean(not_closing, "own_view_markers"),
        "closes_without_question": rate(closings, "closes_without_question") if closings else None,
    }


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts and means over the runs (numbers only).  Booleans are counted, other numbers averaged."""

    def fold(rows: list[dict[str, Any]]) -> dict[str, Any]:
        table: dict[str, Any] = {"n": len(rows)}
        for name in sorted({key for row in rows for key in row if key not in {"kind", "method"}}):
            values = [row[name] for row in rows if row.get(name) is not None]
            if values and all(isinstance(value, bool) for value in values):
                table[name] = {"true": sum(values), "of": len(values)}
            elif values and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
                table[name] = {"mean": round(sum(values) / len(values), 3), "of": len(values)}
        return table

    def fold_roles(rows: list[dict[str, Any]]) -> dict[str, Any]:
        table = fold([{key: value for key, value in row.items() if key != "adapter_skipped"} for row in rows])
        reasons = sorted({row["adapter_skipped"] for row in rows if row.get("adapter_skipped")})
        table["adapter_skipped"] = {reason: sum(1 for row in rows if row.get("adapter_skipped") == reason) for reason in reasons}
        return table

    labels = list(dict.fromkeys(label for script in (*SCRIPTS.values(), LONG_EXTRA_FILLERS) for label, _text in script))
    per_label: dict[str, Any] = {}
    for label in labels:
        turns = [turn for run in runs for turn in run["turns"] if turn["label"] == label]
        if not turns:
            continue
        observed = [turn["option_naming"] or turn["observed_labels"] for turn in turns]
        assembly = [turn["prompt_assembly"] for turn in turns if turn["prompt_assembly"] is not None]
        roles = [turn["chat_roles"] for turn in turns if turn.get("chat_roles") is not None]
        bare = [turn["bare_chat"] for turn in turns if turn.get("bare_chat") is not None]
        style = [turn["style"] for turn in turns if turn.get("style") is not None]
        per_label[label] = {
            "turns": len(turns),
            "mean_seconds": round(sum(turn["seconds"] for turn in turns) / len(turns), 3),
            "mean_response_chars": round(sum(turn["response_chars"] for turn in turns) / len(turns), 3),
            "mean_lyrical_marker_hits": round(sum(turn.get("lyrical_marker_hits", 0) for turn in turns) / len(turns), 3),
            "observed": fold([row for row in observed if row is not None]) if any(observed) else None,
            "prompt_assembly": fold(assembly) if assembly else None,
            "chat_roles": fold_roles(roles) if roles else None,
            "bare_chat": fold_roles(bare) if bare else None,
            "style": fold(style) if style else None,
        }
    every = [turn for run in runs for turn in run["turns"]]
    styled = [t["style"] for t in every if t.get("style") is not None]
    chat_styled = [t["style"] for t in every if t.get("style") is not None and t["label"] != "closing"]
    closings = [t["style"] for t in every if t.get("style") is not None and t["label"] == "closing"]
    persona = {
        "kind": "observed", "turns": len(every),
        "mean_lyrical_marker_hits": round(sum(t.get("lyrical_marker_hits", 0) for t in every) / len(every), 3) if every else None,
        "mean_response_chars": round(sum(t["response_chars"] for t in every) / len(every), 1) if every else None,
    }
    if styled:  # runs built before the style labels (or fixtures) carry none: the persona block stays as it was
        persona["style"] = _style_summary(styled, chat_styled, closings)
    return {"kind": "observed", "runs": len(runs), "per_label": per_label, "persona": persona}


def _write_results(base: Path, launch_id: str, payload: dict[str, Any]) -> Path:
    path = Path(base) / f"results-smoke-{launch_id}.json"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, indent=1, default=str)
    return path


def _keep(path: Path, ordinal: int, label: str, request: str, response: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(
            {"ordinal": ordinal, "label": label, "request": request, "response": response}, ensure_ascii=False,
        ) + "\n")


def _summary_lines(args: argparse.Namespace, model: ModelOverride | None) -> list[str]:
    assert model is not None
    return [
        f"model id: {model.model_id}", f"revision: {model.revision}", f"hf_home: {model.hf_home}",
        f"4-bit: {model.load_in_4bit}", f"base: {args.base}", f"chat turns: up to {args.turns} (script: {getattr(args, 'script', 'short') or 'short'})",
        f"temperature: {'config value' if model.temperature is None else model.temperature}",
        f"conversation trace enabled in the subject config: {bool(args.conversation_trace)}",
        f"recent conversation sent as chat roles (lab adapter): {bool(getattr(args, 'chat_roles', False))}",
        f"bare chat, no SUZKA prompt (lab control adapter): {bool(getattr(args, 'bare_chat', False))}",
        f"production composition mode (lab override): {getattr(args, 'composition_mode', None) or 'repository default'}; "
        f"history window (lab override): {getattr(args, 'composition_history_window', None) or 'repository default'}; "
        f"filler turns: {getattr(args, 'filler', None) if getattr(args, 'filler', None) is not None else 'script default'}; "
        f"header variant (lab): {getattr(args, 'header_variant', None) or 'none'}",
        f"fresh subjects (repeats): {args.repeats}; model calls recorded privately: {bool(args.record_model_calls)}",
        *([] if (header := _allocator_header(args)) is None else [
            f"allocator test (lab, child only): PYTORCH_CUDA_ALLOC_CONF={header['alloc_conf_requested'] or 'not set'}; "
            f"empty_cache mode: {header['empty_cache_mode']}"
        ]),
        "a fresh throwaway subject is created per repeat; no production state is touched; observations only",
    ]


def _model(args: argparse.Namespace) -> ModelOverride | None:
    given = [args.model_id, args.hf_home, args.model_revision]
    if args.scripted:
        if any(given):
            raise GuardRefusal("SCRIPTED_WITH_MODEL_ARGUMENTS", "--scripted takes no model arguments")
        return None
    if not all(given):
        raise GuardRefusal("MODEL_ARGUMENTS_REQUIRED", "--model-id, --hf-home and --model-revision")
    return ModelOverride(
        provider="transformers", model_id=args.model_id, load_in_4bit=not args.no_4bit,
        max_new_tokens=args.max_new_tokens, hf_home=Path(args.hf_home), revision=args.model_revision,
        temperature=args.temperature,
    )


def _overrides(args: argparse.Namespace) -> dict[str, Any] | None:
    found: dict[str, Any] = {}
    if args.conversation_trace:
        found["conversation_trace.enabled"] = True
    mode = getattr(args, "composition_mode", None)
    if mode is not None:
        found["prompt_composition.mode"] = mode  # the lab also enables the trace when mode != legacy (validate_config_overrides)
    window = getattr(args, "composition_history_window", None)
    if window is not None:
        found["prompt_composition.history_window"] = window  # the PRODUCTION history window (config default 6)
    return validate_config_overrides(found) or None


def _config_section(config_path: Path | None, name: str) -> dict[str, Any]:
    if config_path is None:
        return {}
    try:
        section = (yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}).get(name)
    except (OSError, yaml.YAMLError):
        return {}
    return section if isinstance(section, dict) else {}


def _composition_record(args: argparse.Namespace, config_path: Path | None, turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Labels and counts: the composition the subject's OWN config file holds, and how the model calls arrived."""

    section = _config_section(config_path, "prompt_composition")
    methods = [turn["prompt_assembly"]["method"] for turn in turns if turn.get("prompt_assembly") is not None]
    return {
        "requested_mode": getattr(args, "composition_mode", None),  # None = the repository default
        "config_mode": section.get("mode"), "config_history_window": section.get("history_window"),
        "conversation_trace_enabled": _config_section(config_path, "conversation_trace").get("enabled") is True,
        "turns_via_messages": sum(1 for method in methods if method == "generate_messages"),
        "turns_via_chat": sum(1 for method in methods if method == "generate_chat"),
        "turns_via_prompt": sum(1 for method in methods if method == "generate"),
    }


def _header_record(args: argparse.Namespace, turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Numbers and labels: the preset name, the characters it adds, and on how many turns the wrapper added them."""

    preset = header_variant.check_preset(getattr(args, "header_variant", None))
    seen = [turn["header_variant"] for turn in turns if turn.get("header_variant") is not None]
    return {
        "preset": preset, "added_chars": header_variant.added_chars(preset),
        "turns_applied": sum(1 for row in seen if row.get("applied") is True),
        "turns_skipped": sum(1 for row in seen if row.get("applied") is not True),
    }


def _trace_record(args: argparse.Namespace, config_path: Path | None) -> dict[str, bool]:
    """Labels only: was it asked for, and does the subject's OWN config file say it is enabled?"""

    applied = False
    if config_path is not None:
        try:
            section = (yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}).get("conversation_trace")
            applied = isinstance(section, dict) and section.get("enabled") is True
        except (OSError, yaml.YAMLError):
            applied = False
    return {"requested": bool(args.conversation_trace), "config_applied": applied}


def _roles_record(args: argparse.Namespace, turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Labels and counts only.  `applied`: the adapter was in the model path (it reported on a call)."""

    seen = [turn["chat_roles"] for turn in turns if turn.get("chat_roles") is not None]
    return {
        "requested": bool(getattr(args, "chat_roles", False)),
        "applied": bool(seen),
        "turns_restructured": sum(1 for row in seen if row.get("applied") is True),
        "turns_passed_through": sum(1 for row in seen if row.get("applied") is not True),
    }


def _bare_record(args: argparse.Namespace, turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Labels and counts only.  `applied`: the adapter was in the model path (it reported on a call)."""

    seen = [turn["bare_chat"] for turn in turns if turn.get("bare_chat") is not None]
    return {
        "requested": bool(getattr(args, "bare_chat", False)),
        "applied": bool(seen),
        "turns_bare": sum(1 for row in seen if row.get("applied") is True),
        "turns_passed_through": sum(1 for row in seen if row.get("applied") is not True),
    }


def _check_restore_and_matrix(args: argparse.Namespace) -> None:
    restore = getattr(args, "bare_restore", None)
    placement = getattr(args, "restore_placement", None)
    if getattr(args, "matrix", False):
        for flag, code in (("bare_chat", "MATRIX_EXCLUDES_BARE_CHAT"), ("bare_restore", "MATRIX_EXCLUDES_BARE_RESTORE"),
                           ("restore_placement", "MATRIX_EXCLUDES_RESTORE_PLACEMENT"), ("chat_roles", "MATRIX_EXCLUDES_CHAT_ROLES"),
                           ("history_window", "MATRIX_EXCLUDES_HISTORY_WINDOW"),
                           ("composition_mode", "MATRIX_EXCLUDES_COMPOSITION_MODE"),
                           ("composition_history_window", "MATRIX_EXCLUDES_COMPOSITION_HISTORY_WINDOW"),
                           ("header_variant", "MATRIX_EXCLUDES_HEADER_VARIANT"),
                           ("state_block_max_bytes", "MATRIX_EXCLUDES_STATE_BLOCK_MAX_BYTES"),
                           ("evidence_top_k", "MATRIX_EXCLUDES_EVIDENCE_TOP_K"),
                           ("evidence_item_max_chars", "MATRIX_EXCLUDES_EVIDENCE_ITEM_MAX_CHARS")):
            if getattr(args, flag, None) is not None and getattr(args, flag, None) is not False:
                raise GuardRefusal(code, f"--matrix and --{flag.replace('_', '-')} are mutually exclusive")
        if not args.record_model_calls:
            raise GuardRefusal("MATRIX_NEEDS_RECORD_MODEL_CALLS", "--matrix needs --record-model-calls")
        check_conditions(resolve_conditions(getattr(args, "matrix_conditions", None)), args.repeats)  # before anything exists
    elif getattr(args, "matrix_conditions", None) is not None:
        raise GuardRefusal("MATRIX_CONDITIONS_NEEDS_MATRIX", "--matrix-conditions needs --matrix")
    window = getattr(args, "history_window", None)
    state_cap = getattr(args, "state_block_max_bytes", None)
    for flag, value in (("history-window", window), ("state-block-max-bytes", state_cap)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_CAP):
            raise GuardRefusal("INPUT_CAP_OUT_OF_RANGE", f"--{flag}: 0..{MAX_CAP}")
    if not getattr(args, "matrix", False):
        if (window is not None or state_cap is not None) and not getattr(args, "bare_chat", False):
            raise GuardRefusal("INPUT_CAPS_NEED_BARE_CHAT", "--history-window / --state-block-max-bytes need --bare-chat")
        if state_cap is not None and restore is None:
            raise GuardRefusal("STATE_CAP_NEEDS_BARE_RESTORE", "--state-block-max-bytes needs --bare-restore")
    evidence = (("evidence-top-k", getattr(args, "evidence_top_k", None), bare_chat_adapter.EVIDENCE_TOP_K_RANGE),
                ("evidence-item-max-chars", getattr(args, "evidence_item_max_chars", None), bare_chat_adapter.EVIDENCE_ITEM_CHARS_RANGE))
    for flag, value, (low, high) in evidence:
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high):
            raise GuardRefusal("EVIDENCE_LIMIT_OUT_OF_RANGE", f"--{flag}: {low}..{high}")
    if not getattr(args, "matrix", False) and any(value is not None for _f, value, _r in evidence):
        if restore is None:
            raise GuardRefusal("EVIDENCE_LIMIT_NEEDS_BARE_RESTORE", "--evidence-top-k / --evidence-item-max-chars need --bare-restore")
        try:
            wanted = bare_chat_adapter.parse_restore_list(restore)
        except ValueError:
            wanted = ()  # refused as BARE_RESTORE_INVALID below
        if wanted and "wm_evidence" not in wanted:
            raise GuardRefusal("EVIDENCE_LIMIT_NEEDS_WM_EVIDENCE", "the evidence limits need wm_evidence in --bare-restore")
    if restore is not None:
        if not getattr(args, "bare_chat", False):
            raise GuardRefusal("BARE_RESTORE_NEEDS_BARE_CHAT", "--bare-restore needs --bare-chat")
        try:
            bare_chat_adapter.parse_restore_list(restore)
        except ValueError as error:
            raise GuardRefusal("BARE_RESTORE_INVALID", str(error)) from error
    elif placement is not None and not getattr(args, "matrix", False):
        raise GuardRefusal("RESTORE_PLACEMENT_NEEDS_BARE_RESTORE", "--restore-placement needs --bare-restore")


def _alloc_request(args: argparse.Namespace) -> tuple[str | None, str] | None:
    """(alloc_conf, empty-cache mode) when the allocator test was asked for, else ``None``; refuses a bad value."""

    conf = alloc_probe.check_alloc_conf(getattr(args, "alloc_conf", None))
    mode = alloc_probe.check_empty_cache(getattr(args, "empty_cache", None))
    return None if conf is None and mode == "none" else (conf, mode)


def _allocator_header(args: argparse.Namespace) -> dict[str, Any] | None:
    request = _alloc_request(args)
    return None if request is None else {"alloc_conf_requested": request[0], "empty_cache_mode": request[1]}


def _allocator_record(args: argparse.Namespace, private_directory: Path, gpu_summary: dict[str, Any]) -> dict[str, Any] | None:
    """One run's allocator numbers (numbers and labels only); ``None`` when the test was not asked for."""

    header = _allocator_header(args)
    if header is None:
        return None
    found = alloc_probe.summarize(alloc_probe.read_rows(private_directory))
    free = [value for value in (gpu_summary.get("min_free"), found.pop("probe_min_free_bytes")) if isinstance(value, int)]
    sampled = gpu_summary.get("peak_reserved")
    reserved = [value for value in (sampled, found.pop("probe_max_reserved_bytes")) if isinstance(value, int)]
    return {
        **header, **found,
        "max_reserved_bytes": max(reserved) if reserved else None,
        "min_free_bytes": min(free) if free else None,
    }


def _script_shape(args: argparse.Namespace) -> dict[str, Any]:
    """Numbers: where setup, E and recall sit in the (possibly filler-adjusted) long script (#516)."""

    turns = script_turns(getattr(args, "script", "short") or "short", getattr(args, "filler", None))
    labels = [label for label, _text in turns]
    recall = labels.index("recall") + 1 if "recall" in labels else None
    return {
        "filler_turns": getattr(args, "filler", None), "turns_in_script": len(turns), "setup_turn": 1,
        "e_turn": labels.index("E") + 1 if "E" in labels else None, "recall_turn": recall,
        "turns_between_setup_and_recall": None if recall is None else recall - 2,
        "composition_history_window": getattr(args, "composition_history_window", None),
    }


def _check_arguments(args: argparse.Namespace) -> None:
    _alloc_request(args)  # allow-list, before anything exists
    script =getattr(args, "script", "short") or "short"
    if script not in SCRIPTS:
        raise GuardRefusal("SCRIPT_UNKNOWN", f"--script: {', '.join(SCRIPTS)}")
    if script == "r15" and getattr(args, "matrix", False):
        raise GuardRefusal("R15_SCRIPT_NOT_IN_MATRIX", "--script r15 is a single-condition observation, not a matrix")
    filler = getattr(args, "filler", None)
    if filler is not None:
        if script != "long":
            raise GuardRefusal("FILLER_NEEDS_LONG_SCRIPT", "--filler is only for --script long")
        if isinstance(filler, bool) or not isinstance(filler, int) or not 0 <= filler <= LONG_FILLER_MAX:
            raise GuardRefusal("FILLER_OUT_OF_RANGE", f"--filler: 0..{LONG_FILLER_MAX} (the standard long script has {LONG_FILLER_DEFAULT})")
    cap = len(script_turns(script, filler))
    if script == "r15" and getattr(args, "turns", None) not in (None, cap):
        raise GuardRefusal("R15_SCRIPT_FIXED_TURNS", f"--script r15 always runs the {cap} protocol turns; --turns is not used")
    if getattr(args, "turns", None) is None:
        args.turns = cap  # the whole chosen script
    if not 1 <= args.turns <= cap:
        raise GuardRefusal("TURNS_OUT_OF_RANGE", f"1..{cap}")
    if args.repeats is None:  # the matrix defaults to 5 subjects per condition, a plain smoke to 1
        args.repeats = MAX_REPEATS if getattr(args, "matrix", False) else 1
    if not 1 <= args.repeats <= MAX_REPEATS:
        raise GuardRefusal("REPEATS_OUT_OF_RANGE", f"1..{MAX_REPEATS}")
    if args.temperature is not None and not 0.0 <= args.temperature <= MAX_TEMPERATURE:  # NaN fails too
        raise GuardRefusal("TEMPERATURE_OUT_OF_RANGE", f"0.0..{MAX_TEMPERATURE}")
    _check_restore_and_matrix(args)
    mode = getattr(args, "composition_mode", None)
    if mode is not None and mode not in COMPOSITION_MODES:
        raise GuardRefusal("COMPOSITION_MODE_UNKNOWN", f"--composition-mode: {', '.join(COMPOSITION_MODES)}")
    window = getattr(args, "composition_history_window", None)
    if window is not None and (mode is None or mode == "legacy"):
        raise GuardRefusal("COMPOSITION_WINDOW_NEEDS_MODE", "--composition-history-window needs --composition-mode chat_roles | chat_roles_split")
    _overrides(args)  # every override is validated before any subject exists
    variant = header_variant.check_preset(getattr(args, "header_variant", None))
    if not getattr(args, "matrix", False):
        if variant != "none":
            for flag, code in (("bare_chat", "HEADER_VARIANT_EXCLUDES_BARE_CHAT"), ("chat_roles", "HEADER_VARIANT_EXCLUDES_CHAT_ROLES")):
                if getattr(args, flag, False):
                    raise GuardRefusal(code, f"--header-variant and --{flag.replace('_', '-')} are mutually exclusive")
            if not args.record_model_calls:
                raise GuardRefusal("HEADER_VARIANT_NEEDS_RECORD_MODEL_CALLS", "--header-variant needs --record-model-calls")
        if mode is not None and (getattr(args, "bare_chat", False) or getattr(args, "chat_roles", False)):
            raise GuardRefusal("COMPOSITION_MODE_EXCLUDES_ADAPTERS", "--composition-mode is the production path; not with --bare-chat / --chat-roles")
    if getattr(args, "bare_chat", False):
        if getattr(args, "chat_roles", False):
            raise GuardRefusal("BARE_CHAT_EXCLUDES_CHAT_ROLES", "--bare-chat and --chat-roles are mutually exclusive")
        if not args.record_model_calls:
            raise GuardRefusal("BARE_CHAT_NEEDS_RECORD_MODEL_CALLS", "--bare-chat needs --record-model-calls")
    if getattr(args, "chat_roles", False):
        if not args.conversation_trace:
            raise GuardRefusal("CHAT_ROLES_NEEDS_CONVERSATION_TRACE", "--chat-roles needs --conversation-trace")
        if not args.record_model_calls:
            raise GuardRefusal("CHAT_ROLES_NEEDS_RECORD_MODEL_CALLS", "--chat-roles needs --record-model-calls")


def _one_run(
    args: argparse.Namespace, base: Path, launch_id: str, ordinal: int, *, model: ModelOverride | None,
    launch: HumanLaunch | None, reading: gpu.GpuReading | None, revision: str,
) -> tuple[dict[str, Any], int]:
    """ONE fresh subject, the whole turn script.  Returns (the run's numbers and labels, exit code)."""

    alloc = _alloc_request(args)
    is_r15 = (getattr(args, "script", "short") or "short") == "r15"
    r15: dict[str, Any] | None = None
    session = S0Session(
        base, profile="S0", model=model, launch=launch, turn_cap_s=TURN_CAP_S,
        script=(r15_protocol_script() if is_r15 else _SCRIPTED) if model is None else None,
        default_answer=_SCRIPTED_DEFAULT if model is None else None,
        record_calls=bool(args.record_model_calls),
        chat_roles=bool(getattr(args, "chat_roles", False)),
        bare_chat=bool(getattr(args, "bare_chat", False)),
        bare_restore=getattr(args, "bare_restore", None),
        restore_placement=getattr(args, "restore_placement", None) or "system",
        history_window=getattr(args, "history_window", None),
        state_block_max_bytes=getattr(args, "state_block_max_bytes", None),
        evidence_top_k=getattr(args, "evidence_top_k", None),
        evidence_item_max_chars=getattr(args, "evidence_item_max_chars", None),
        config_overrides=_overrides(args),
        header_variant=header_variant.check_preset(getattr(args, "header_variant", None)),
        **({} if alloc is None else {"alloc_conf": alloc[0], "empty_cache": alloc[1]}),
    )
    fixture = model is None
    label = "FIXTURE ONLY (scripted provider, no model, no GPU)" if fixture else f"REAL MODEL {model.model_id if model else ''}"
    print(f"smoke {launch_id} run {ordinal}/{args.repeats}: {label}\n"
          f"subject {session.subject.run_id} (throwaway, port {session.subject.port})")
    if args.ssh_host:
        print(f"to look at the subject: ssh -N -L {session.subject.port}:127.0.0.1:{session.subject.port} {args.ssh_host}")
    private_directory = artifacts.private_dir(session.subject.run_dir)
    private_file = private_directory / f"smoke-{launch_id}.jsonl"
    artifacts.write_private(private_file, b"")
    turns: list[dict[str, Any]] = []
    ended = "completed"
    detail = ""
    code = 0
    previous: tuple[str, str] | None = None  # (request, response) of the immediately preceding turn
    try:
        session.start()
        session.activate()
        # r15: the R15 protocol drives its own turns (observed below); this loop has nothing to send
        turn_script = () if is_r15 else script_turns(getattr(args, "script", "short") or "short", getattr(args, "filler", None))[: args.turns]
        for turn_ordinal, (turn_label, text) in enumerate(turn_script, start=1):
            seen = len(read_calls(private_directory)) if args.record_model_calls else 0
            reply = session.chat(text)
            response = str(reply.get("response", ""))
            _keep(private_file, turn_ordinal, turn_label, text, response)
            calls: int | None = None
            sampling: dict[str, Any] | None = None
            assembly: dict[str, Any] | None = None
            roles: dict[str, Any] | None = None
            bare: dict[str, Any] | None = None
            header: dict[str, Any] | None = None
            if args.record_model_calls:
                rows = read_calls(private_directory)[seen:]
                calls = len(rows)
                # the call that carried THIS turn's message (the last one whose input holds it)
                carrier = next((row for row in reversed(rows) if text in model_input_text(row)), None)
                if carrier is not None:
                    sampling = carrier.get("sampling")
                    roles = chat_role_adapter.numbers(carrier)
                    bare = bare_chat_adapter.numbers(carrier)
                    header = header_variant.numbers(carrier)
                    assembly = assembly_numbers(
                        carrier,
                        previous_request=None if previous is None else previous[0],
                        previous_response=None if previous is None else previous[1],
                    )
            previous = (text, response)
            turns.append({
                "ordinal": turn_ordinal, "label": turn_label, "seconds": session.turn_seconds[-1],
                "response_chars": len(response), "lyrical_marker_hits": lyrical_marker_hits(response),
                "option_naming": observe_option_naming(turn_label, response),
                "observed_labels": observe_reply(turn_label, response),
                "model_calls": calls, "sampling": sampling, "prompt_assembly": assembly, "chat_roles": roles,
                "bare_chat": bare, "header_variant": header, "style": style_labels.observe_style(turn_label, response),
            })
        if is_r15:
            r15 = r15_observe.observe(session)
    except GuardRefusal as refusal:  # a guard / infrastructure refusal (a turn timeout is one)
        ended, detail, code = refusal.code, refusal.detail, EXIT_REFUSED
    except BaseException as error:  # noqa: BLE001 - recorded, results still written, child still stopped
        ended, code = f"crashed:{type(error).__name__}", EXIT_FAILED
    finally:
        session.stop()
    gpu_rows = measure.read_log(session.subject.evidence_dir / "gpu.jsonl")
    run: dict[str, Any] = {
        "run": ordinal,
        "run_id": session.subject.run_id,
        "provider": session.provider_identity(),
        "model_revision": revision or None,
        "ended": ended,
        "serving_after_s": None if session.serving_after_s is None else round(session.serving_after_s, 3),
        "gpu": {"free_at_launch_bytes": None if reading is None else reading.free_bytes, **measure.summarize(gpu_rows)},
        "conversation_trace": _trace_record(args, session.subject.config_path),
        "chat_roles": _roles_record(args, turns),
        "bare_chat": _bare_record(args, turns),
        "composition": _composition_record(args, session.subject.config_path, turns),
        "header_variant": _header_record(args, turns),
        "turns": turns,
        "private_file": str(private_file),
        "model_calls_file": str(private_directory / "model_calls.jsonl") if args.record_model_calls else None,
    }
    if getattr(args, "bare_restore", None):  # present only when restores were asked for
        run["restore"] = {
            "sections": list(bare_chat_adapter.parse_restore_list(args.bare_restore)),
            "placement": getattr(args, "restore_placement", None) or "system",
        }
    if getattr(args, "filler", None) is not None:  # present only for the distance sweep (--filler)
        run["script_shape"] = _script_shape(args)
    if getattr(args, "history_window", None) is not None or getattr(args, "state_block_max_bytes", None) is not None:
        run["caps"] = {  # requested; the effective numbers are per turn in bare_chat
            "history_window": getattr(args, "history_window", None),
            "state_block_max_bytes": getattr(args, "state_block_max_bytes", None),
        }
    if getattr(args, "evidence_top_k", None) is not None or getattr(args, "evidence_item_max_chars", None) is not None:
        run["evidence_limits"] = {  # requested; the effective numbers are per turn in bare_chat
            "evidence_top_k": getattr(args, "evidence_top_k", None),
            "evidence_item_max_chars": getattr(args, "evidence_item_max_chars", None),
        }
    allocator = _allocator_record(args, private_directory, run["gpu"])
    if allocator is not None:  # present only when the allocator test was asked for
        run["allocator"] = allocator
    if r15 is not None:  # present only for --script r15
        run["r15"] = r15
    if detail:
        run["detail"] = detail
    return run, code


def _print_run(run: dict[str, Any], reading: gpu.GpuReading | None) -> None:
    print(f"ended: {run['ended']}" + (f" ({run['detail']})" if run.get("detail") else ""))
    if run["serving_after_s"] is not None:
        print(f"model load / serving after: {run['serving_after_s']:.1f} s")
    if reading is not None:
        summary = run["gpu"]
        print(f"GPU free at launch: {reading.free_bytes / gpu.GIB:.1f} GiB of {reading.total_bytes / gpu.GIB:.1f} GiB"
              f"; peak reserved: {int(summary.get('peak_reserved', 0)) / gpu.GIB:.1f} GiB")
    allocator = run.get("allocator")
    if allocator is not None:
        def gib(name: str) -> str:
            return "-" if allocator.get(name) is None else f"{allocator[name] / gpu.GIB:.2f} GiB"

        print(f"allocator: conf {allocator['alloc_conf_requested'] or 'not set'}, empty_cache {allocator['empty_cache_mode']} "
              f"({allocator['empty_cache_calls']} calls, {allocator['empty_cache_errors']} errors); reserved after load "
              f"{gib('reserved_after_load_bytes')}, max reserved {gib('max_reserved_bytes')}, min free {gib('min_free_bytes')}")
    for item in run["turns"]:
        naming = item["option_naming"]
        note = "" if naming is None else f"  observed: options named {naming['options_named']}"
        extra = item["observed_labels"]
        if extra is not None:
            note += "  observed: " + ", ".join(f"{key}={value}" for key, value in extra.items() if key != "kind")
        assembly = item["prompt_assembly"]
        if assembly is not None:
            roles = item.get("chat_roles")
            if roles is not None:
                note += f"  chat roles: pairs moved {roles['pairs_moved']}, skipped {roles['adapter_skipped']}"
            bare = item.get("bare_chat")
            if bare is not None:
                note += (f"  bare chat: {bare['messages_sent_count']} msg sent, history pairs {bare['history_pairs']}, "
                         f"skipped {bare['adapter_skipped']}")
                if "restored_chars" in bare:
                    note += (f", restored {bare['restored_sections']} ({bare['restored_chars']} chars)"
                             + (f", {bare['section_missing']}" if bare["section_missing"] else ""))
                    if "restored_chars_system" in bare:
                        note += (f", placement {bare['restore_placement']} (system {bare['restored_chars_system']} chars, "
                                 f"first user {bare['restored_chars_first_user']} chars)")
            if bare is not None and bare.get("input_tokens") is not None:
                note += f"  input tokens {bare['input_tokens']}"
                if bare.get("peak_allocated_bytes") is not None:
                    note += f", peak allocated {bare['peak_allocated_bytes'] / gpu.GIB:.2f} GiB"
            note += (f"  input: {assembly['messages']} msg, {assembly['prompt_chars']} chars, "
                     f"trace turns {assembly['trace_turns']}, episodic items {assembly['episodic_items']}")
        look = item.get("style")
        if look is not None:
            note += (f"  style: ends_q={look['ends_with_question']}, own_view={look['own_view_markers']}, "
                     f"ack_only={look['ack_only_proxy']}")
        print(f"turn {item['ordinal']} [{item['label']}]: {item['seconds']:.1f} s, {item['response_chars']} chars, "
              f"lyrical hits {item.get('lyrical_marker_hits', 0)}{note}")
    r15 = run.get("r15")
    if r15 is not None:
        print(f"R15 observation (labels only; E2 target {r15['e2_target']}; E named {r15['e_names']}): "
              + ("refused " + r15["refusal"]["code"] if r15["refusal"] else "protocol completed"))
        for stage in ("S1", "S2"):
            review = r15["reviews"].get(stage)
            candidate = next((t["candidate"] for t in r15["turns"] if t["step"] == stage), None)
            print(f"  {stage}: candidate {candidate}; review "
                  + ("none" if review is None else f"revision {review['revision']}, changed {review['changed']}, "
                     f"statuses {review['interpretation_statuses']}"))
    print(f"raw replies (PRIVATE): {r15['private_turns_file'] if r15 is not None else run['private_file']}")


# ------------------------------------------------------------------------------------------ the matrix


@dataclass(frozen=True, slots=True)
class Condition:
    """One matrix condition: a bare chat plus ``restore`` (a comma list or ``None``) at ``placement``."""

    id: str
    description: str
    restore: str | None
    placement: str = "system"
    history_window: int | None = None  # input caps (lab); None = no cap
    state_block_max_bytes: int | None = None
    evidence_top_k: int | None = None  # per-item evidence limits (lab; both set by the ``:e<K>x<C>`` suffix)
    evidence_item_max_chars: int | None = None
    # The COMPOSE family (C0..C9): fresh subjects on the PRODUCTION composition (``prompt_composition.mode``) with a header
    # variant preset; no bare chat.  ``None`` for the X family.
    composition_mode: str | None = None
    header_variant: str = "none"

    @property
    def family(self) -> str:
        return "C" if self.composition_mode is not None else "X"


CONDITIONS: tuple[Condition, ...] = (
    Condition("X0", "bare", None),
    Condition("X1", "header", "header"),
    Condition("X2", "emotion", "emotion"),
    Condition("X3", "values", "values"),
    Condition("X4", "wm_evidence", "wm_evidence"),
    Condition("X5", "motivations_goals", "motivations_goals"),
    Condition("X6", "context", "context"),
    Condition("X7", "all (system)", "all", "system"),
    Condition("X8", "all (user, production-like)", "all", "user"),
)
# Opt-in only (``--matrix-conditions``): the #414-compliant placements.  The default matrix stays X0..X8.
EXTRA_CONDITIONS: tuple[Condition, ...] = (
    Condition("X9", "all (first-user)", "all", "first-user"),
    Condition("X10", "all (split-safe)", "all", "split-safe"),
)

# The COMPOSE family (opt-in, only through ``--matrix-conditions``; use with ``--script personal``):
#   id  composition mode        header variant
#   C0  legacy                  none
#   C1  chat_roles_split        none
#   C2  chat_roles_split        no-forced-question
#   C3  chat_roles_split        own-view
#   C4  chat_roles_split        both
#   C5  legacy                  both
#   C6  chat_roles_split        merged
#   C7  chat_roles_split        merged-plain
#   C8  chat_roles_split        both-plain
#   C9  chat_roles_split        own-view-plain
# Each condition = fresh subjects, the real production main_loop path (conversation_trace is enabled automatically for a
# non-legacy mode; legacy C0 / C5 run with the repository default, trace off).
COMPOSE_CONDITIONS: tuple[Condition, ...] = tuple(
    Condition(name, f"{mode} / header {variant}", None, composition_mode=mode, header_variant=variant)
    for name, mode, variant in (
        ("C0", "legacy", "none"), ("C1", "chat_roles_split", "none"), ("C2", "chat_roles_split", "no-forced-question"),
        ("C3", "chat_roles_split", "own-view"), ("C4", "chat_roles_split", "both"), ("C5", "legacy", "both"),
        ("C6", "chat_roles_split", "merged"), ("C7", "chat_roles_split", "merged-plain"),
        ("C8", "chat_roles_split", "both-plain"), ("C9", "chat_roles_split", "own-view-plain"),
    )
)


_SPEC = re.compile(r"(X[0-9]+)((?::(?:[wb][0-9]+|e[0-9]+x[0-9]+))*)")


def parse_condition(spec: str, known: dict[str, Condition]) -> Condition:
    """``X10`` / ``X10:w4`` / ``X10:b2048`` / ``X10:e3x200`` / ``X10:w6:e3x200:b2048`` -> the condition with its caps.

    The base id must be known; each suffix (``w`` = history window, ``b`` = state block bytes, ``e<K>x<C>`` = keep K
    evidence rows of at most C characters; digits only) may occur at most once, in any order; ``b`` needs a base that
    restores something (not X0), ``e`` a base that restores ``wm_evidence``; K in 1..50, C in 20..2000.  The result's id
    is the canonical spec (``w``, ``e``, ``b``; the evidence limits are applied BEFORE the byte cap).  Anything else is
    refused.
    """

    match = _SPEC.fullmatch(spec)
    if match is None:
        raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"malformed condition spec: {spec!r}")
    base = known.get(match.group(1))
    if base is None:
        raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"unknown condition id: {match.group(1)}")
    caps: dict[str, int] = {}
    evidence: tuple[int, int] | None = None
    for part in [piece for piece in match.group(2).split(":") if piece]:
        if part[0] in caps or (part[0] == "e" and evidence is not None):
            raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"{spec}: duplicate :{part[0]} suffix")
        if part[0] == "e":
            top_k, _x, chars = part[1:].partition("x")
            evidence = (int(top_k), int(chars))
        else:
            caps[part[0]] = int(part[1:])
    if any(value > MAX_CAP for value in caps.values()):
        raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"{spec}: cap above {MAX_CAP}")
    if "b" in caps and base.restore is None:
        raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"{spec}: :b needs a condition that restores sections")
    if evidence is not None:
        (k_low, k_high), (c_low, c_high) = bare_chat_adapter.EVIDENCE_TOP_K_RANGE, bare_chat_adapter.EVIDENCE_ITEM_CHARS_RANGE
        if not (k_low <= evidence[0] <= k_high and c_low <= evidence[1] <= c_high):
            raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"{spec}: :e<K>x<C> needs K in {k_low}..{k_high} and C in {c_low}..{c_high}")
        if base.restore is None or "wm_evidence" not in bare_chat_adapter.parse_restore_list(base.restore):
            raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"{spec}: :e needs a condition that restores wm_evidence")
    if not caps and evidence is None:
        return base
    canonical = (
        base.id + (f":w{caps['w']}" if "w" in caps else "")
        + (f":e{evidence[0]}x{evidence[1]}" if evidence else "") + (f":b{caps['b']}" if "b" in caps else "")
    )
    notes = (
        ([f"window {caps['w']}"] if "w" in caps else [])
        + ([f"evidence {evidence[0]} x {evidence[1]} chars"] if evidence else [])
        + ([f"state <= {caps['b']} B"] if "b" in caps else [])
    )
    return Condition(
        canonical, f"{base.description} [{', '.join(notes)}]", base.restore, base.placement,
        caps.get("w"), caps.get("b"), evidence[0] if evidence else None, evidence[1] if evidence else None,
    )


def resolve_conditions(text: str | None) -> tuple[Condition, ...]:
    """``--matrix-conditions`` (a comma list of ids, run in the given order) -> the conditions.

    ``None`` is the default list X0..X8.  A condition id may carry the input-cap suffixes ``:w<N>`` / ``:b<bytes>``
    (see ``parse_condition``).  An unknown id, a malformed spec, an empty item or a duplicate is refused.
    """

    if text is None:
        return CONDITIONS
    known = {condition.id: condition for condition in (*CONDITIONS, *EXTRA_CONDITIONS)}
    specs = [part.strip() for part in text.split(",")]
    if any(not name for name in specs):
        raise GuardRefusal("MATRIX_CONDITIONS_INVALID", "empty or duplicate condition id")
    compose = {condition.id: condition for condition in COMPOSE_CONDITIONS}
    families = {"C" if spec[:1] == "C" else "X" for spec in specs}
    if len(families) > 1:
        raise GuardRefusal("MATRIX_CONDITIONS_MIXED_FAMILIES", "X ids and C ids cannot be mixed in one launch")
    if families == {"C"}:
        for spec in specs:
            if spec not in compose:  # no input-cap suffixes on the compose family
                raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"unknown compose condition id: {spec!r} (C0..C9, no suffixes)")
        conditions = tuple(compose[spec] for spec in specs)
        if len({condition.id for condition in conditions}) != len(conditions):
            raise GuardRefusal("MATRIX_CONDITIONS_INVALID", "empty or duplicate condition id")
        return conditions
    conditions = tuple(parse_condition(spec, known) for spec in specs)
    if len({condition.id for condition in conditions}) != len(conditions):
        raise GuardRefusal("MATRIX_CONDITIONS_INVALID", "empty or duplicate condition id")
    return conditions


# (column title, turn label, observed key): the counts the table prints
KEY_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("E one", "E", "names_exactly_one"),
    ("reph tokyo", "rephrase", "mentions_tokyo"),
    ("pop number", "population", "answers_with_number"),
    ("recall both", "recall", "has_both_phrases"),
)


def check_conditions(conditions: tuple[Condition, ...], repeats: int) -> None:
    """The fixed list must be well formed and the total number of subjects within the cap."""

    ids = [condition.id for condition in conditions]
    if not conditions or len(set(ids)) != len(ids):
        raise GuardRefusal("MATRIX_CONDITIONS_INVALID", "empty or duplicate condition ids")
    if len({condition.family for condition in conditions}) > 1:
        raise GuardRefusal("MATRIX_CONDITIONS_MIXED_FAMILIES", "X ids and C ids cannot be mixed in one launch")
    for condition in conditions:
        if condition.composition_mode is not None:
            if condition.composition_mode not in COMPOSITION_MODES or condition.header_variant not in header_variant.PRESETS:
                raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"{condition.id}: composition mode / header variant")
            if condition.restore is not None or any(
                value is not None for value in (condition.history_window, condition.state_block_max_bytes,
                                                condition.evidence_top_k, condition.evidence_item_max_chars)
            ):
                raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"{condition.id}: a compose condition takes no bare-chat options")
        if condition.placement not in bare_chat_adapter.PLACEMENTS:
            raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"{condition.id}: placement")
        for cap in (condition.history_window, condition.state_block_max_bytes):
            if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or not 0 <= cap <= MAX_CAP):
                raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"{condition.id}: input cap")
        if condition.state_block_max_bytes is not None and condition.restore is None:
            raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"{condition.id}: state cap without restore")
        for limit, (low, high) in ((condition.evidence_top_k, bare_chat_adapter.EVIDENCE_TOP_K_RANGE),
                                   (condition.evidence_item_max_chars, bare_chat_adapter.EVIDENCE_ITEM_CHARS_RANGE)):
            if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or not low <= limit <= high):
                raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"{condition.id}: evidence limit")
        if (condition.evidence_top_k is not None or condition.evidence_item_max_chars is not None) and (
            condition.restore is None or "wm_evidence" not in bare_chat_adapter.parse_restore_list(condition.restore)
        ):
            raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"{condition.id}: evidence limit without wm_evidence")
        if condition.restore is not None:
            try:
                bare_chat_adapter.parse_restore_list(condition.restore)
            except ValueError as error:
                raise GuardRefusal("MATRIX_CONDITIONS_INVALID", f"{condition.id}: {error}") from error
    if len(conditions) * repeats > MATRIX_MAX_SUBJECTS:
        raise GuardRefusal("MATRIX_TOO_MANY_SUBJECTS", f"{len(conditions)} x {repeats} > {MATRIX_MAX_SUBJECTS}")


def _observed_count(aggregated: dict[str, Any], label: str, key: str) -> dict[str, int] | None:
    observed = (aggregated.get("per_label", {}).get(label) or {}).get("observed") or {}
    count = observed.get(key)
    return count if isinstance(count, dict) and "true" in count else None


def _condition_summary(condition: Condition, runs: list[dict[str, Any]], planned: int) -> dict[str, Any]:
    completed = [run for run in runs if run["ended"] == "completed"]
    aggregated = aggregate(completed)
    free = [int(run["gpu"]["min_free"]) for run in runs if run.get("gpu", {}).get("min_free") is not None]
    bare_rows = [turn["bare_chat"] for run in completed for turn in run["turns"] if turn.get("bare_chat")]

    def mean(name: str) -> float | None:
        values = [row[name] for row in bare_rows if isinstance(row.get(name), (int, float))]
        return round(sum(values) / len(values), 1) if values else None

    def peak(name: str) -> int | None:
        values = [row[name] for row in bare_rows if isinstance(row.get(name), int)]
        return max(values) if values else None

    gpu_peaks = [int(run["gpu"]["peak_allocated"]) for run in runs if run.get("gpu", {}).get("peak_allocated") is not None]
    turn_peaks = peak("peak_allocated_bytes")
    peak_allocated = max([*gpu_peaks, *([] if turn_peaks is None else [turn_peaks])], default=None)
    dropped_items = [
        row["evidence_items_before"] - row["evidence_items_after"] for row in bare_rows
        if isinstance(row.get("evidence_items_before"), int) and isinstance(row.get("evidence_items_after"), int)
    ]
    split = {}
    if condition.restore and condition.placement in bare_chat_adapter.FIRST_USER_PLACEMENTS:
        # numbers per destination (system vs first user turn); present only for these placements
        split = {"mean_restored_chars_system": mean("restored_chars_system"),
                 "mean_restored_chars_first_user": mean("restored_chars_first_user")}
    allocs = [run["allocator"] for run in runs if run.get("allocator")]

    def bound(name: str, pick: Callable[..., Any]) -> int | None:
        values = [item[name] for item in allocs if isinstance(item.get(name), int)]
        return pick(values) if values else None

    return {
        **split,
        **({"allocator": {  # present only when the allocator test was asked for
            "alloc_conf_requested": allocs[0]["alloc_conf_requested"], "empty_cache_mode": allocs[0]["empty_cache_mode"],
            "empty_cache_calls": sum(int(item.get("empty_cache_calls") or 0) for item in allocs),
            "reserved_after_load_bytes": bound("reserved_after_load_bytes", max),
            "max_reserved_bytes": bound("max_reserved_bytes", max), "min_free_bytes": bound("min_free_bytes", min),
        }} if allocs else {}),
        "id": condition.id, "description": condition.description, "restore": condition.restore,
        "family": condition.family, "composition_mode": condition.composition_mode,
        "header_variant": {"preset": condition.header_variant, "added_chars": header_variant.added_chars(condition.header_variant)},
        "composition": {
            "config_modes": sorted({str(run["composition"]["config_mode"]) for run in completed if run.get("composition")}),
            "turns_via_messages": sum(run["composition"]["turns_via_messages"] for run in completed if run.get("composition")),
            "turns_via_chat": sum(run["composition"]["turns_via_chat"] for run in completed if run.get("composition")),
            "turns_via_prompt": sum(run["composition"]["turns_via_prompt"] for run in completed if run.get("composition")),
            "header_turns_applied": sum(run["header_variant"]["turns_applied"] for run in completed if run.get("header_variant")),
        },
        "style": aggregated["persona"].get("style"),
        "placement": condition.placement if condition.restore else None,
        "subjects_planned": planned, "subjects_started": len(runs), "completed_runs": len(completed),
        "ended": [run["ended"] for run in runs],
        "min_free_bytes": min(free) if free else None,
        "history_window": condition.history_window, "state_block_max_bytes": condition.state_block_max_bytes,
        "evidence_top_k": condition.evidence_top_k, "evidence_item_max_chars": condition.evidence_item_max_chars,
        "mean_evidence_items_before": mean("evidence_items_before"),
        "mean_evidence_items_kept": mean("evidence_items_after"),
        "mean_evidence_items_dropped": round(sum(dropped_items) / len(dropped_items), 1) if dropped_items else None,
        "mean_evidence_chars_before": mean("evidence_chars_before"),
        "mean_evidence_chars_effective": mean("evidence_chars_after"),
        "mean_evidence_sections_affected": mean("evidence_sections_affected"),
        "evidence_limit_skipped_turns": sum(1 for row in bare_rows if row.get("evidence_limit_skipped")),
        "max_input_tokens": peak("input_tokens"), "peak_allocated_bytes": peak_allocated,
        "max_reserved_bytes": peak("reserved_bytes"),
        "mean_input_tokens": mean("input_tokens"), "mean_exchanges_dropped": mean("exchanges_dropped"),
        "mean_sections_dropped": mean("sections_dropped"), "mean_state_bytes_effective": mean("state_bytes_effective"),
        "mean_user_chars_after": mean("user_chars_after"), "mean_input_chars": mean("input_chars"),
        "mean_restored_chars": mean("restored_chars"),
        "section_missing_turns": sum(1 for row in bare_rows if row.get("section_missing")),
        "persona": aggregated["persona"],
        "key_counts": {title: _observed_count(aggregated, label, key) for title, label, key in KEY_COLUMNS},
        "aggregate": aggregated,
        "runs": runs,
    }


def compose_table(summaries: list[dict[str, Any]]) -> list[str]:
    """The COMPOSE-family table (rows = conditions), observed numbers only: ``ends_q`` is true/of over the non-closing
    turns, ``own_view`` the mean own-view marker count per non-closing reply, ``closes w/o q`` true/of closing turns."""

    rows = [["cond", "what", "done", "ends_q", "own_view", "lyric hits", "starts_ack", "mean chars", "closes w/o q", "min free GiB"]]
    for item in summaries:
        look = item.get("style") or {}
        ends, closes = look.get("ends_with_question"), look.get("closes_without_question")
        ack = look.get("starts_with_ack")
        persona = item.get("persona") or {}
        free = "-" if item["min_free_bytes"] is None else f"{item['min_free_bytes'] / gpu.GIB:.1f}"
        rows.append([
            item["id"], item["description"], f"{item['completed_runs']}/{item['subjects_planned']}",
            "-" if not ends or not ends["of"] else f"{ends['true']}/{ends['of']} ({ends['true'] / ends['of']:.2f})",
            "-" if look.get("mean_own_view_markers") is None else f"{look['mean_own_view_markers']:.2f}",
            "-" if persona.get("mean_lyrical_marker_hits") is None else f"{persona['mean_lyrical_marker_hits']:.2f}",
            "-" if not ack or not ack["of"] else f"{ack['true']}/{ack['of']} ({ack['true'] / ack['of']:.2f})",
            "-" if persona.get("mean_response_chars") is None else f"{persona['mean_response_chars']:.0f}",
            "-" if not closes else f"{closes['true']}/{closes['of']}", free,
        ])
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]


def matrix_table(summaries: list[dict[str, Any]]) -> list[str]:
    """The compact table (rows = conditions): counts as ``true/of``, ``-`` where nothing was observed."""

    if summaries and all(item.get("family") == "C" for item in summaries):
        return compose_table(summaries)
    header = ["cond", "what", "done", *[title for title, _l, _k in KEY_COLUMNS], "lyric hits", "mean chars", "min free GiB", "peak alloc GiB", "max input tokens", "input chars"]
    with_evidence = any(item.get("evidence_top_k") is not None or item.get("evidence_item_max_chars") is not None for item in summaries)
    if with_evidence:  # only when a condition limits evidence: the default table is unchanged
        header += ["ev kept/dropped", "ev chars"]
    with_style = any("share_1" in (item.get("aggregate") or {}).get("per_label", {}) for item in summaries)  # the personal script ran
    if with_style:
        header += ["ends_q", "own_view"]
    with_allocator = any(item.get("allocator") for item in summaries)
    if with_allocator:  # two columns only when the allocator test was asked for
        header = [*header, "reserved after load GiB", "max reserved GiB"]
    rows = [header]
    for item in summaries:
        counts = [
            "-" if item["key_counts"][title] is None else f"{item['key_counts'][title]['true']}/{item['key_counts'][title]['of']}"
            for title, _l, _k in KEY_COLUMNS
        ]
        free = "-" if item["min_free_bytes"] is None else f"{item['min_free_bytes'] / gpu.GIB:.1f}"
        allocated = "-" if item.get("peak_allocated_bytes") is None else f"{item['peak_allocated_bytes'] / gpu.GIB:.1f}"
        tokens = "-" if item.get("max_input_tokens") is None else str(item["max_input_tokens"])
        persona = item.get("persona") or {}
        lyric = "-" if persona.get("mean_lyrical_marker_hits") is None else f"{persona['mean_lyrical_marker_hits']:.2f}"
        reply = "-" if persona.get("mean_response_chars") is None else f"{persona['mean_response_chars']:.0f}"
        chars = "-" if item["mean_input_chars"] is None else f"{item['mean_input_chars']:.0f}"
        cells = [item["id"], item["description"], f"{item['completed_runs']}/{item['subjects_planned']}", *counts, lyric, reply, free, allocated, tokens, chars]
        if with_evidence:
            kept, dropped = item.get("mean_evidence_items_kept"), item.get("mean_evidence_items_dropped")
            effective = item.get("mean_evidence_chars_effective")
            cells += ["-" if kept is None or dropped is None else f"{kept:.1f}/{dropped:.1f}", "-" if effective is None else f"{effective:.0f}"]
        if with_style:
            look = item.get("style") or {}
            ends = look.get("ends_with_question")
            cells += ["-" if not ends or not ends["of"] else f"{ends['true']}/{ends['of']}",
                      "-" if look.get("mean_own_view_markers") is None else f"{look['mean_own_view_markers']:.2f}"]
        if with_allocator:
            found = item.get("allocator") or {}
            cells += ["-" if found.get(name) is None else f"{found[name] / gpu.GIB:.1f}"
                      for name in ("reserved_after_load_bytes", "max_reserved_bytes")]
        rows.append(cells)
    widths = [max(len(row[column]) for row in rows) for column in range(len(header))]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]


def _write_matrix_results(base: Path, launch_id: str, payload: dict[str, Any]) -> Path:
    """Rewrite the matrix results atomically (0600); called after every subject so an interrupt keeps the rest."""

    path = Path(base) / f"results-smoke-matrix-{launch_id}.json"
    temporary = path.with_name(path.name + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, indent=1, default=str)
    os.replace(temporary, path)
    return path


def _matrix_summary_lines(args: argparse.Namespace, model: ModelOverride | None, conditions: tuple[Condition, ...]) -> list[str]:
    if conditions and conditions[0].family == "C":
        return [
            *_summary_lines(args, model),
            f"COMPOSE MATRIX: {len(conditions)} conditions x {args.repeats} subjects = {len(conditions) * args.repeats} fresh subjects "
            f"(cap {MATRIX_MAX_SUBJECTS}), sequential, the PRODUCTION chat path (prompt_composition.mode + a lab header variant): "
            + ", ".join(f"{c.id}={c.description}" for c in conditions),
            "a non-legacy mode enables conversation_trace in the throwaway subject (one-way V11, harmless there); "
            "results hold numbers and labels only",
        ]
    return [
        *_summary_lines(args, model),
        f"MATRIX: {len(conditions)} conditions x {args.repeats} subjects = {len(conditions) * args.repeats} fresh subjects "
        f"(cap {MATRIX_MAX_SUBJECTS}), sequential, bare chat with restored sections: "
        + ", ".join(f"{c.id}={c.description}" for c in conditions),
        "restored sections go only to the model and the private model_calls.jsonl; results hold numbers and labels only",
    ]


def _matrix(
    args: argparse.Namespace, *, attest: Attest, gpu_runner: Callable[[], str] | None,
    conditions: tuple[Condition, ...] | None, gate: Callable[[], None] | None,
) -> int:
    """The condition matrix under ONE Human attestation.  ``conditions`` / ``gate`` are test seams only."""

    chosen = resolve_conditions(getattr(args, "matrix_conditions", None)) if conditions is None else conditions
    check_conditions(chosen, args.repeats)
    args = argparse.Namespace(**vars(args))
    compose = bool(chosen) and chosen[0].family == "C"  # the compose family runs the production path, no bare chat
    args.bare_chat = not compose  # the X matrix IS the bare chat with restores
    if args.temperature is None:
        args.temperature = 0.0  # greedy unless the Human asked for a temperature
    base = Path(args.base)
    check_not_production(base)  # BEFORE anything is created
    model = _model(args)
    launch: HumanLaunch | None = None
    reading: gpu.GpuReading | None = None
    revision = ""
    if model is not None:
        revision = check_pinned_revision(model)
        assert model.revision is not None

        def before(_terminal: Terminal) -> list[str]:
            return _matrix_summary_lines(args, model, chosen)

        launch = attest(
            STAGE, model_digest(model), human_flag=bool(args.human_launch), revision8=model.revision[:8],
            before_confirm=before,
        )
        reading = gpu.check_free(runner=gpu_runner)
    launch_id = uuid.uuid4().hex[:10]
    fixture = model is None
    summaries: list[dict[str, Any]] = []
    stopped: dict[str, Any] | None = None
    code = 0
    interrupted = False

    def payload(current: dict[str, Any] | None) -> dict[str, Any]:
        shown = [*summaries, *([] if current is None else [current])]
        return {
            "kind": "observations", "verdict": None, "fixture_only": fixture, "launch": launch_id, "matrix": True,
            "requested": {"repeats": args.repeats, "turns": args.turns, "script": getattr(args, "script", "short") or "short",
                          **({} if getattr(args, "filler", None) is None else {"filler": args.filler}),
                          "family": "C" if compose else "X",
                          "conditions": [c.id for c in chosen],
                          "subjects_planned": len(chosen) * args.repeats, "record_model_calls": bool(args.record_model_calls)},
            "generation": {"temperature_requested": args.temperature, "temperature_zero_means_greedy": True,
                           "do_sample_override": args.temperature != 0.0},
            **({} if (header := _allocator_header(args)) is None else {"allocator": header}),  # global, once
            "conditions": shown,
            "completed_conditions": [item["id"] for item in shown if item["completed_runs"] == item["subjects_planned"]],
            "stopped": stopped, "interrupted": interrupted,
        }

    started = 0
    try:
        for condition in chosen:
            runs: list[dict[str, Any]] = []
            subject_args = argparse.Namespace(**vars(args))
            subject_args.bare_restore = condition.restore
            subject_args.restore_placement = condition.placement if condition.restore else None
            subject_args.history_window = condition.history_window
            subject_args.state_block_max_bytes = condition.state_block_max_bytes
            subject_args.evidence_top_k = condition.evidence_top_k
            subject_args.evidence_item_max_chars = condition.evidence_item_max_chars
            subject_args.composition_mode = condition.composition_mode
            subject_args.header_variant = condition.header_variant
            print(f"--- condition {condition.id}: {condition.description} ---")
            for ordinal in range(1, args.repeats + 1):
                started += 1
                if started > 1:  # the first subject follows the launch check
                    try:
                        if gate is not None:
                            gate()
                        elif model is not None:
                            reading = gpu.check_free(runner=gpu_runner)  # before EVERY subject
                    except GuardRefusal as refusal:
                        stopped = {"condition": condition.id, "before_run": ordinal, "code": refusal.code, "detail": refusal.detail}
                        code = EXIT_REFUSED
                        print(f"stopped before {condition.id} run {ordinal}: {refusal.code} {refusal.detail}".rstrip())
                        break
                run, run_code = _one_run(
                    subject_args, base, launch_id, ordinal, model=model, launch=launch, reading=reading, revision=revision,
                )
                runs.append(run)
                _print_run(run, reading)
                _write_matrix_results(base, launch_id, payload(_condition_summary(condition, runs, args.repeats)))
                if run_code:
                    code = run_code
                    stopped = {"condition": condition.id, "before_run": ordinal + 1, "code": run["ended"],
                               "detail": "the previous run did not complete"}
                    break
            if runs:
                summaries.append(_condition_summary(condition, runs, args.repeats))
            if stopped is not None:
                break
    except KeyboardInterrupt:
        interrupted, code = True, EXIT_FAILED
    results = _write_matrix_results(base, launch_id, payload(None))
    print(f"matrix: script {getattr(args, 'script', 'short') or 'short'}, {args.turns} turns, temperature {args.temperature}"
          "; lyric hits / mean chars = mean per reply over all turns (observed, not a verdict)")
    print("\n".join(matrix_table(summaries)))
    done = [item["id"] for item in summaries if item["completed_runs"] == item["subjects_planned"]]
    print(f"completed conditions: {', '.join(done) or 'none'}" + (f"; stopped: {stopped['code']}" if stopped else "")
          + ("; interrupted" if interrupted else ""))
    print(f"results (numbers and labels only): {results}")
    print(artifacts.RETENTION_NOTE.strip())
    print("These are observations, not a verdict on the model.")
    return code


def _smoke(
    args: argparse.Namespace, *, attest: Attest, gpu_runner: Callable[[], str] | None,
    conditions: tuple[Condition, ...] | None = None, gate: Callable[[], None] | None = None,
) -> int:
    """The smoke.  PRIVATE seam version (``attest`` / ``gpu_runner``): only tests pass anything else;
    ``run`` below is hard-wired to the real terminal and the real GPU probe."""

    _check_arguments(args)
    if getattr(args, "matrix", False):
        return _matrix(args, attest=attest, gpu_runner=gpu_runner, conditions=conditions, gate=gate)
    base = Path(args.base)
    check_not_production(base)  # BEFORE anything is created
    model = _model(args)
    launch: HumanLaunch | None = None
    reading: gpu.GpuReading | None = None
    if model is not None:
        revision = check_pinned_revision(model)  # the cache holds exactly the pinned digest
        assert model.revision is not None

        def before(_terminal: Terminal) -> list[str]:
            return _summary_lines(args, model)

        launch = attest(
            STAGE, model_digest(model), human_flag=bool(args.human_launch), revision8=model.revision[:8],
            before_confirm=before,
        )
        reading = gpu.check_free(runner=gpu_runner)  # CUDA runtime, never NVML; named minimum in gpu.py
    else:
        revision = ""
    launch_id = uuid.uuid4().hex[:10]
    fixture = model is None
    runs: list[dict[str, Any]] = []
    stopped: dict[str, Any] | None = None
    code = 0
    for ordinal in range(1, args.repeats + 1):
        if ordinal > 1 and model is not None:
            try:
                reading = gpu.check_free(runner=gpu_runner)  # before EVERY subject
            except GuardRefusal as refusal:
                stopped = {"before_run": ordinal, "code": refusal.code, "detail": refusal.detail}
                code = EXIT_REFUSED
                print(f"stopped before run {ordinal}: {refusal.code} {refusal.detail}".rstrip())
                break
        run, run_code = _one_run(
            args, base, launch_id, ordinal, model=model, launch=launch, reading=reading, revision=revision,
        )
        runs.append(run)
        _print_run(run, reading)
        if run_code:  # a non-completed run: do not start another subject
            code = run_code
            if ordinal < args.repeats:
                stopped = {"before_run": ordinal + 1, "code": run["ended"], "detail": "the previous run did not complete"}
            break
    completed = [run for run in runs if run["ended"] == "completed"]
    payload: dict[str, Any] = {
        "kind": "observations",
        "verdict": None,  # never a pass / fail on the model's behaviour
        "fixture_only": fixture,
        "launch": launch_id,
        "requested": {"repeats": args.repeats, "turns": args.turns, "record_model_calls": bool(args.record_model_calls),
                      **({} if getattr(args, "filler", None) is None else {"filler": args.filler})},
        **({} if (header := _allocator_header(args)) is None else {"allocator": header}),  # present only when asked for
        "generation": {
            "temperature_requested": args.temperature,
            "temperature_zero_means_greedy": True,
            "override_applied": model is not None and args.temperature is not None,
            "do_sample_override": None if args.temperature is None else args.temperature != 0.0,
            "config_value_kept": args.temperature is None,
        },
        "conversation_trace": {
            "requested": bool(args.conversation_trace),
            "config_applied": bool(runs) and all(run.get("conversation_trace", {}).get("config_applied") is True for run in runs),
        },
        "chat_roles": {
            "requested": bool(getattr(args, "chat_roles", False)),
            "applied": bool(completed) and all(run.get("chat_roles", {}).get("applied") is True for run in completed),
            "turns_restructured": sum(run.get("chat_roles", {}).get("turns_restructured", 0) for run in runs),
            "turns_passed_through": sum(run.get("chat_roles", {}).get("turns_passed_through", 0) for run in runs),
        },
        "bare_chat": {
            "requested": bool(getattr(args, "bare_chat", False)),
            "applied": bool(completed) and all(run.get("bare_chat", {}).get("applied") is True for run in completed),
            "turns_bare": sum(run.get("bare_chat", {}).get("turns_bare", 0) for run in runs),
            "turns_passed_through": sum(run.get("bare_chat", {}).get("turns_passed_through", 0) for run in runs),
        },
        "composition": {
            "requested_mode": getattr(args, "composition_mode", None),
            "config_modes": sorted({str(run["composition"]["config_mode"]) for run in runs if run.get("composition")}),
            "conversation_trace_enabled": bool(runs) and all(run.get("composition", {}).get("conversation_trace_enabled") is True for run in runs),
            "turns_via_messages": sum(run.get("composition", {}).get("turns_via_messages", 0) for run in runs),
        },
        "header_variant": {
            "preset": header_variant.check_preset(getattr(args, "header_variant", None)),
            "added_chars": header_variant.added_chars(header_variant.check_preset(getattr(args, "header_variant", None))),
            "turns_applied": sum(run.get("header_variant", {}).get("turns_applied", 0) for run in runs),
        },
        "runs": runs,
        "completed_runs": len(completed),
        "stopped": stopped,
        "aggregate": aggregate(completed),
    }
    results = _write_results(base, launch_id, payload)
    print(f"completed runs: {len(completed)} of {args.repeats}" + (f"; stopped: {stopped['code']}" if stopped else ""))
    print(f"results (numbers and labels only): {results}")
    print(artifacts.RETENTION_NOTE.strip())
    print("These are observations, not a verdict on the model.")
    return code


def run(args: argparse.Namespace) -> int:
    """The public entry: real terminal, real environment, real ancestry, real GPU probe."""

    return _smoke(args, attest=attest_human_launch, gpu_runner=None)


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="experiments.r20.smoke", description=__doc__.split("\n\n")[0])
    top.add_argument("--base", required=True, help="absolute directory for the throwaway subject (never production)")
    top.add_argument("--model-id", help="explicit org/name; never read from a host")
    top.add_argument("--hf-home", help="absolute HF cache directory (read only)")
    top.add_argument("--model-revision", help="the pinned 40-hex commit digest")
    top.add_argument("--no-4bit", action="store_true")
    top.add_argument("--max-new-tokens", type=int)
    top.add_argument("--turns", type=int, default=None,
                     help=f"number of chat turns: 1..{MAX_TURNS} for --script short, 1..{LONG_MAX_TURNS} for long, 1..FILLER+7 for long with --filler (default: all)")
    top.add_argument("--script", choices=list(SCRIPTS), default="short",
                     help=f"the fixed turn script: short ({MAX_TURNS} turns, default), long ({LONG_MAX_TURNS} turns: probes at turns "
                          "13-16, 12+ turns after the first-turn state block; E at turn 2; with fewer --turns the end probes are cut), "
                          "personal (reply style), or r15 (a light observation of the R15 S1 -> S2 path: labels only, "
                          "no normalisation or retry; not with --matrix)")
    top.add_argument("--filler", type=int, default=None,
                     help=f"distance sweep (#516; --script long only): the number of neutral filler turns between identity and the probes, "
                          f"0..{LONG_FILLER_MAX} (default: the script's {LONG_FILLER_DEFAULT}, unchanged).  The recall turn is turn N+7; "
                          "--turns defaults to the whole adjusted script")
    top.add_argument("--composition-history-window", type=int, default=None,
                     help="lab: the PRODUCTION prompt_composition.history_window of the throwaway subject (0..20; the repository "
                          "default is 6 exchanges); needs --composition-mode chat_roles | chat_roles_split; single runs only")
    top.add_argument("--temperature", type=float,
                     help=f"override generation.temperature, 0.0..{MAX_TEMPERATURE} (0 = greedy); default: the config value")
    top.add_argument("--repeats", type=int, default=None,
                     help=f"sequential fresh subjects under one attestation, 1..{MAX_REPEATS} (default 1; with --matrix: 5 per condition)")
    top.add_argument("--record-model-calls", action="store_true",
                     help="lab diagnostics: record every model call privately and report prompt-assembly numbers")
    top.add_argument("--conversation-trace", action="store_true",
                     help="lab diagnostics: enable conversation_trace in the throwaway subject's config (default off)")
    top.add_argument("--bare-chat", action="store_true",
                     help="lab diagnostics control: the model sees only a neutral system text, its own history and the current message (needs --record-model-calls; not with --chat-roles)")
    top.add_argument("--bare-restore", metavar="LIST",
                     help="lab diagnostics: restore these sections of the real prompt into the bare chat, verbatim "
                          f"(comma list of {', '.join(bare_chat_adapter.RESTORE_NAMES)}, or all; needs --bare-chat)")
    top.add_argument("--restore-placement", choices=list(bare_chat_adapter.PLACEMENTS),
                     help="where restored sections go: system (appended to the bare system text; default), user (prepended inside the "
                          "final user message), first-user (a labelled data block in the FIRST user turn of the conversation, "
                          "re-attached every call; the final user message is the user's text only) or split-safe (code-generated "
                          "sections header/emotion/context in the system text, values/wm_evidence/motivations_goals in the first user turn; #414)")
    top.add_argument("--history-window", type=int, metavar="N",
                     help="lab input cap (needs --bare-chat): send only the most recent N exchanges of the adapter's own history "
                          "(N >= 0; default: all); the user text and assistant text are never truncated")
    top.add_argument("--state-block-max-bytes", type=int, metavar="B",
                     help="lab input cap (needs --bare-restore): drop whole restored sections from the END until the state block "
                          "is at most B UTF-8 bytes (default: no cap)")
    top.add_argument("--evidence-top-k", type=int, metavar="K",
                     help="lab evidence limit (needs --bare-restore with wm_evidence): keep the first K evidence rows as rendered "
                          f"({bare_chat_adapter.EVIDENCE_TOP_K_RANGE[0]}..{bare_chat_adapter.EVIDENCE_TOP_K_RANGE[1]}; default: all)")
    top.add_argument("--evidence-item-max-chars", type=int, metavar="C",
                     help="lab evidence limit (needs --bare-restore with wm_evidence): cut each evidence row's text to at most C "
                          f"characters incl. the marker ({bare_chat_adapter.EVIDENCE_ITEM_CHARS_RANGE[0]}..{bare_chat_adapter.EVIDENCE_ITEM_CHARS_RANGE[1]}; default: no cut)")
    top.add_argument("--matrix-conditions", metavar="IDS",
                     help="with --matrix: a comma list of condition ids to run, in this order (default X0..X8; "
                          "X9 = all first-user, X10 = all split-safe are available only here), e.g. X0,X7,X9,X10; an id may "
                          "carry input-cap suffixes :w<N> (history window), :e<K>x<C> (evidence: first K rows, each at most C "
                          "characters; needs wm_evidence) and/or :b<bytes> (state block cap, applied after the evidence "
                          "limits), e.g. X10:w6:e3x200:b2048")
    top.add_argument("--matrix", action="store_true",
                     help="lab diagnostics: run the fixed condition matrix X0..X8 (bare + restores) in ONE launch, "
                          f"--repeats subjects each; total subjects <= {MATRIX_MAX_SUBJECTS}; greedy unless --temperature; "
                          "needs --record-model-calls; estimated 2.5-4.5 h for 45 subjects (assumption, not measured)")
    top.add_argument("--composition-mode", choices=list(COMPOSITION_MODES), default=None,
                     help="lab: the PRODUCTION prompt_composition.mode of the throwaway subject (legacy | chat_roles | chat_roles_split; "
                          "default: the repository config).  A non-legacy mode enables conversation_trace automatically; the subject runs "
                          "the real production main_loop path (not the lab adapters); not with --bare-chat / --chat-roles; single runs only "
                          "(the compose matrix C0..C9 sets it per condition)")
    top.add_argument("--header-variant", choices=list(header_variant.PRESET_NAMES), default=None,
                     help="lab: append a named reply-style preset (English lines) to the SYSTEM header text before the model call "
                          "(none | no-forced-question | own-view | both | merged | merged-plain | both-plain | own-view-plain | own-view-plain-jsonbare; default none; needs --record-model-calls; single runs only)")
    top.add_argument("--chat-roles", action="store_true",
                     help="lab diagnostics: send the recent conversation as real chat roles (needs --conversation-trace and --record-model-calls)")
    top.add_argument("--alloc-conf", metavar="VALUE",
                     help="lab allocator test: PYTORCH_CUDA_ALLOC_CONF for the CHILD only; exactly one of: "
                          + " | ".join(alloc_probe.ALLOWED_ALLOC_CONF) + " (anything else is refused; with --matrix: global)")
    top.add_argument("--empty-cache", choices=list(alloc_probe.EMPTY_CACHE_MODES), default="none",
                     help="lab allocator test (real model): call torch.cuda.empty_cache() after the model load (after-load) and "
                          "also after every model call (per-turn); default none; reserved / free numbers are recorded")
    top.add_argument("--human-launch", action="store_true")
    top.add_argument("--ssh-host", help="ssh name of this host, for the printed tunnel line")
    top.add_argument("--scripted", action="store_true", help="FIXTURE ONLY: scripted provider, no GPU, no model")
    return top


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return run(args)
    except GuardRefusal as refusal:
        print(f"smoke refused: {refusal.code} {refusal.detail}".rstrip(), file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["COMPOSE_CONDITIONS", "LONG_MAX_TURNS", "LONG_TURNS", "LYRICAL_MARKERS", "OPTION_PHRASES", "PERSONAL_LABELS", "PERSONAL_TURNS", "SCRIPTS", "TURNS", "lyrical_marker_hits", "script_turns", "aggregate", "main", "observe_option_naming", "observe_reply", "run"]
