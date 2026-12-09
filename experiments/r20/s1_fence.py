"""A controlled lab experiment on WHY the R15 S1 reply arrives in a ```json fence (#523): ``python -m experiments.r20.s1_fence``.

Background (#522, R20 smoke ``--script r15``, gemma-4-12B, C9 = ``chat_roles_split`` + the C9 header, temperature 0.7, 5 runs):
every S1 reply was wrapped in a code fence, so the strict P1 protocol (``experiments.r15_p1.protocol.parse_candidate``: the whole
reply must be ONE strict JSON object) refused it before E2.  Without the fence the required keys were present and correct.

This tool runs ONLY the setup, E and S1 turns of the R15 protocol per fresh throwaway subject (no review, no E2, no S2) under a
NAMED condition, and records COUNTS ONLY per run: fenced yes / no, strict-parseable yes / no, all keys present yes / no, ...  Each
condition changes ONE thing against the baseline ``A`` (see ``CONDITIONS``):

    A  c9-registered         baseline: the observation of #522 (chat_roles_split + C9 header, T 0.7, registered S1 text)
    B  bare-registered       no SUZKA prompt: neutral system text + history + the same S1 message          (cause: SUZKA prompt)
    C  c9-explicit-ja-end    A + an explicit "no code fence / start with {" sentence, Japanese, LAST in the user turn
    D  c9-explicit-en-end    A + the same sentence in English, same position                                (cause: language)
    E  c9-header-json-ja     A, registered S1 text, + a Japanese rule line in the SYSTEM header (cause: position; NOT the same words as C:
                             a standing header line must be conditional, "when asked to answer in JSON ...", and it omits the
                             "no explanation" clause, so C vs E varies position AND that phrasing)
    F  c9-registered-greedy  A at temperature 0 (greedy)                                                    (cause: sampling)
    G  legacy-registered     A with the legacy composition (one user message, no chat roles; follow-up)     (cause: turn structure)
    H  c9-no-style-header    A without the C9 style line (header none; follow-up)                          (cause: the C9 line)

What it never does: no pass / fail on the model, no reply normalisation, no regeneration, no retry, no change of the production
strict parser or of the registered request template (the variants are applied only on SEND, in this lab harness: the S1 request
the protocol builds is untouched).  The analysis helpers below that look INSIDE a fence (``fence_counts``) are for the count
"would this have passed if only the fence were removed" and never feed anything back to the protocol.

Privacy: the results file holds counts and closed labels only (no model text, no request text).  The raw replies are only in the
subject's private directory (0700 / 0600), exactly as for the existing smoke (``p1.turns.jsonl`` and ``model_calls.jsonl``).

The Human's command (real terminal; an agent must never run it with a model).  The model is loaded once PER SUBJECT, as in the smoke:

    python -m experiments.r20.s1_fence --base B --model-id ORG/NAME --hf-home /abs/hf --model-revision <40-hex> \
        --human-launch --conditions A,B [--repeats N] [--no-4bit] [--max-new-tokens N]

``--list`` prints the condition table and the planned number of subjects without touching anything.  ``--scripted`` is FIXTURE ONLY
(scripted provider, no GPU, no model).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from math import comb
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import uuid

import yaml

from experiments.r15_p1.protocol import _S1_REQUEST, TrialRefused, _strict_json, parse_candidate
from experiments.r20 import artifacts, bare_chat_adapter, gpu, header_variant
from experiments.r20.guards import GuardRefusal, check_not_production
from experiments.r20.launch import HumanLaunch, attest_human_launch
from experiments.r20.model_config import (
    MAX_TEMPERATURE,
    ModelOverride,
    check_pinned_revision,
    model_digest,
    validate_config_overrides,
)
from experiments.r20.provider import r15_protocol_script
from experiments.r20.recording_provider import model_input_text, read_calls
from experiments.r20.s0 import S0Session

STAGE = "S1FENCE"
TURN_CAP_S = 120.0
EXIT_REFUSED = 2
EXIT_FAILED = 1
MAX_REPEATS = 10
MAX_SUBJECTS = 60
REQUIRED_KEYS = frozenset({"schema", "phase", "assumed_referent", "assessment", "uncertainty", "evidence_steps", "rationale"})
RESULTS_PREFIX = "results-s1fence-"
Attest = Callable[..., HumanLaunch]

# ---------------------------------------------------------------------------------------------------- request variants
# Lab wording variants of the S1 request.  Applied only on SEND (``S0Session.s1_request_rewrite``); the registered template
# and the protocol's own request are untouched.  Both add the SAME rule; they differ in language only.
EXPLICIT_JA = (
    "\n\n出力の形式: コードブロック(```)やマークダウンは使わず、説明文も付けず、最初の文字を { にして、JSONオブジェクトだけを返してください。"
)
EXPLICIT_EN = (
    "\n\nOutput format: reply with the JSON object only. Do not use a code block (```) or markdown, add no explanation, "
    "and make the first character of the reply {."
)


def _recognised(message: str) -> str:
    if not message.startswith(_S1_REQUEST):  # never rewrite anything that is not the registered S1 request
        raise GuardRefusal("S1_REQUEST_NOT_RECOGNISED", "the S1 request does not start with the registered template")
    return message


def _registered(message: str) -> str:
    return _recognised(message)


def _explicit_ja_end(message: str) -> str:
    return _recognised(message) + EXPLICIT_JA


def _explicit_en_end(message: str) -> str:
    return _recognised(message) + EXPLICIT_EN


REQUEST_VARIANTS: dict[str, Callable[[str], str]] = {
    "registered": _registered, "explicit_ja_end": _explicit_ja_end, "explicit_en_end": _explicit_en_end,
}


@dataclass(frozen=True, slots=True)
class Condition:
    id: str
    name: str
    factor: str  # which hypothesis (#523) this condition separates, vs the baseline A
    stage: int  # 1 = core, 2 = the instruction / sampling conditions, 3 = follow-up only if stage 1 points to the SUZKA prompt
    composition_mode: str | None  # the PRODUCTION prompt_composition.mode of the subject (None: the repository default)
    header_variant: str
    bare_chat: bool
    temperature: float
    request_variant: str
    repeats: int


CONDITIONS: dict[str, Condition] = {c.id: c for c in (
    Condition("A", "c9-registered", "baseline (reproduces #522)", 1, "chat_roles_split", "own-view-plain", False, 0.7, "registered", 10),
    Condition("B", "bare-registered", "SUZKA prompt (hypothesis 2)", 1, None, "none", True, 0.7, "registered", 10),
    Condition("C", "c9-explicit-ja-end", "instruction wording + position: last (hypothesis 3)", 2, "chat_roles_split", "own-view-plain",
              False, 0.7, "explicit_ja_end", 10),
    Condition("D", "c9-explicit-en-end", "instruction language (hypothesis 4)", 2, "chat_roles_split", "own-view-plain",
              False, 0.7, "explicit_en_end", 10),
    Condition("E", "c9-header-json-ja", "instruction position: system header", 2, "chat_roles_split", "own-view-plain-jsonbare",
              False, 0.7, "registered", 10),
    Condition("F", "c9-registered-greedy", "sampling (hypothesis 5)", 2, "chat_roles_split", "own-view-plain", False, 0.0,
              "registered", 3),
    Condition("G", "legacy-registered", "turn structure (hypothesis 6)", 3, "legacy", "own-view-plain", False, 0.7, "registered", 10),
    Condition("H", "c9-no-style-header", "the C9 style line (hypothesis 2)", 3, "chat_roles_split", "none", False, 0.7, "registered", 10),
)}


# ------------------------------------------------------------------------------------------------------------- counting
_FENCE_BLOCK = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n?(.*?)```", re.DOTALL)  # also a one-line ```json{...}```


def _strict_ok(text: str) -> bool:
    """The production check, unchanged: the whole reply is one strict S1 candidate."""

    try:
        parse_candidate(text, phase="S1", has_reveal=False)
    except TrialRefused:
        return False
    return True


def _bare_object(text: str) -> bool:
    try:
        return type(_strict_json(text.encode("utf-8"))) is dict
    except (TrialRefused, UnicodeError):
        return False


def _keys_complete(text: str) -> bool:
    try:
        data = _strict_json(text.encode("utf-8"))
    except (TrialRefused, UnicodeError):
        return False
    return type(data) is dict and REQUIRED_KEYS <= set(data)


def fence_counts(response: str) -> dict[str, Any]:
    """Counts and closed labels of ONE S1 reply (never text).

    ``strict_ok`` is the production parser's verdict, unchanged.  ``keys_complete_unfenced`` / ``would_pass_unfenced`` look INSIDE
    the first fenced block (analysis only: they answer "was the fence the only problem?"; the protocol never sees this).
    """

    empty = not response.strip()
    fenced = "```" in response
    block = _FENCE_BLOCK.search(response) if fenced else None
    inner = block.group(2).strip() if block else None
    candidate = inner if fenced else response
    strict_ok = _strict_ok(response)
    tag = None
    if fenced:
        raw_tag = block.group(1).strip().lower() if block else None
        tag = "unclosed" if raw_tag is None else "none" if not raw_tag else "json" if raw_tag == "json" else "other"
    outside = bool(block) and bool((response[: block.start()] + response[block.end():]).strip())
    would_pass = candidate is not None and _strict_ok(candidate)
    if empty:
        label = "EMPTY"
    elif strict_ok:
        label = "BARE_OK"
    elif fenced and would_pass:
        label = "FENCED_WOULD_PASS"
    elif fenced:
        label = "FENCED_OTHER"
    elif _bare_object(response):
        label = "BARE_REFUSED"  # one strict JSON object, but not an acceptable S1 candidate (e.g. a value outside the closed sets)
    else:
        label = "NO_JSON"
    return {
        "reply_class": label,
        "fenced": fenced,
        "starts_with_fence": response.lstrip().startswith("```"),
        "ends_with_fence": response.rstrip().endswith("```"),
        "fence_tag": tag,
        "text_outside_fence": outside,
        "strict_ok": strict_ok,
        "keys_complete_unfenced": candidate is not None and _keys_complete(candidate),
        "would_pass_unfenced": would_pass,
        "chars": len(response),
    }


def exact_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float] | None:
    """The exact (Clopper-Pearson) two-sided interval of a rate; ``None`` for no trials.  Read it, do not threshold on it."""

    if trials <= 0:
        return None
    alpha = (1.0 - confidence) / 2.0

    def tail_ge(p: float) -> float:  # P(X >= successes)
        return sum(comb(trials, i) * p**i * (1 - p) ** (trials - i) for i in range(successes, trials + 1))

    def tail_le(p: float) -> float:  # P(X <= successes)
        return sum(comb(trials, i) * p**i * (1 - p) ** (trials - i) for i in range(0, successes + 1))

    def solve(function: Callable[[float], float], target: float, increasing: bool) -> float:
        low, high = 0.0, 1.0
        for _ in range(60):
            middle = (low + high) / 2
            if (function(middle) < target) == increasing:
                low = middle
            else:
                high = middle
        return (low + high) / 2

    lower = 0.0 if successes == 0 else solve(tail_ge, alpha, True)  # P(X>=k) rises with p
    upper = 1.0 if successes == trials else solve(tail_le, alpha, False)  # P(X<=k) falls with p
    return round(lower, 3), round(upper, 3)


def summarize(condition: Condition, runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts over the runs of ONE condition that reached the S1 reply."""

    reached = [run["counts"] for run in runs if run.get("counts") is not None]
    n = len(reached)

    def count(key: str) -> int:
        return sum(1 for row in reached if row[key] is True)

    classes: dict[str, int] = {}
    for row in reached:
        classes[row["reply_class"]] = classes.get(row["reply_class"], 0) + 1
    raw = [run["raw_output_fenced"] for run in runs if run.get("raw_output_fenced") is not None]
    return {
        "condition": condition.id, "name": condition.name, "factor": condition.factor,
        "planned": condition.repeats, "runs": len(runs), "reached_s1": n,
        "not_reached": sum(1 for run in runs if run.get("counts") is None),
        "fenced": count("fenced"), "fenced_ci95": exact_interval(count("fenced"), n),
        "strict_ok": count("strict_ok"), "keys_complete_unfenced": count("keys_complete_unfenced"),
        "would_pass_unfenced": count("would_pass_unfenced"), "text_outside_fence": count("text_outside_fence"),
        "raw_output_fenced": sum(1 for value in raw if value is True), "raw_output_seen": len(raw),
        "reply_classes": dict(sorted(classes.items())),
    }


# ------------------------------------------------------------------------------------------------------------ the runner
def _check_arguments(args: argparse.Namespace) -> tuple[Condition, ...]:
    wanted = [part.strip().upper() for part in (args.conditions or "A,B").split(",")]
    if not wanted or any(not part for part in wanted) or len(set(wanted)) != len(wanted):
        raise GuardRefusal("S1FENCE_CONDITIONS", "--conditions: a comma list of distinct ids, e.g. A,B")
    unknown = [part for part in wanted if part not in CONDITIONS]
    if unknown:
        raise GuardRefusal("S1FENCE_CONDITION_UNKNOWN", f"{', '.join(unknown)}; known: {', '.join(CONDITIONS)}")
    chosen = tuple(CONDITIONS[part] for part in wanted)
    if args.repeats is not None:
        if not 1 <= args.repeats <= MAX_REPEATS:
            raise GuardRefusal("S1FENCE_REPEATS_OUT_OF_RANGE", f"1..{MAX_REPEATS}")
        chosen = tuple(replace(condition, repeats=args.repeats) for condition in chosen)
    for condition in chosen:
        if not 0.0 <= condition.temperature <= MAX_TEMPERATURE:
            raise GuardRefusal("TEMPERATURE_OUT_OF_RANGE", f"0.0..{MAX_TEMPERATURE}")
        header_variant.check_preset(condition.header_variant)
        if condition.request_variant not in REQUEST_VARIANTS:
            raise GuardRefusal("S1FENCE_VARIANT_UNKNOWN", condition.request_variant)
    total = sum(condition.repeats for condition in chosen)
    if total > MAX_SUBJECTS:
        raise GuardRefusal("S1FENCE_TOO_MANY_SUBJECTS", f"{total} > {MAX_SUBJECTS}")
    return chosen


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
    )


def _new_session(
    base: Path, condition: Condition, model: ModelOverride | None, launch: HumanLaunch | None,
) -> S0Session:
    """ONE fresh throwaway subject for ``condition`` (a seam: the tests replace it with a fake)."""

    overrides = (
        validate_config_overrides({"prompt_composition.mode": condition.composition_mode}) or None
        if condition.composition_mode is not None else None
    )
    real = model is not None
    return S0Session(
        base, profile="S0", model=replace(model, temperature=condition.temperature) if model is not None else None,
        launch=launch, turn_cap_s=TURN_CAP_S,
        script=None if real else r15_protocol_script(), default_answer=None if real else "synthetic visible answer (fixture only)",
        record_calls=True, bare_chat=condition.bare_chat, config_overrides=overrides,
        header_variant=header_variant.check_preset(condition.header_variant),
        s1_only=True, s1_request_rewrite=REQUEST_VARIANTS[condition.request_variant],
    )


def _carrier(rows: list[dict[str, Any]], sent: str | None) -> dict[str, Any] | None:
    """The recorded model call that carried the S1 request (the last call whose input holds it)."""

    if not sent:
        return None
    return next((row for row in reversed(rows) if sent in model_input_text(row)), None)


def _applied(row: dict[str, Any] | None, key: str) -> bool | None:
    if row is None:
        return None
    report = row.get(key)
    return report.get("applied") is True if isinstance(report, dict) else False


def _config_mode(session: Any) -> str | None:
    path = getattr(session.subject, "config_path", None)
    if path is None:
        return None
    try:
        section = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("prompt_composition")
    except (OSError, ValueError, yaml.YAMLError):
        return None
    return section.get("mode") if isinstance(section, dict) and isinstance(section.get("mode"), str) else None


def _one_subject(
    base: Path, condition: Condition, ordinal: int, *, model: ModelOverride | None, launch: HumanLaunch | None,
) -> tuple[dict[str, Any], int]:
    """ONE fresh subject: setup, E, S1.  Returns (the run's counts and labels, exit code)."""

    session = _new_session(base, condition, model, launch)
    print(f"s1fence {condition.id} ({condition.name}) run {ordinal}/{condition.repeats}: "
          + ("FIXTURE ONLY (scripted provider)" if model is None else f"REAL MODEL {model.model_id}")
          + f"; subject {session.subject.run_id} (throwaway, port {session.subject.port})")
    private_directory = artifacts.private_dir(session.subject.run_dir)
    counts: dict[str, Any] | None = None
    carrier: dict[str, Any] | None = None
    ended, detail, code = "completed", "", 0
    started = time.monotonic()
    try:
        session.start()
        session.activate()
        session.run_r15_protocol()  # S1-only: stops right after the S1 reply
        if session.s1_response is None:
            ended, code = "NO_S1_REPLY", EXIT_FAILED
        else:
            counts = fence_counts(session.s1_response)
            carrier = _carrier(read_calls(private_directory), session.s1_sent)
    except GuardRefusal as refusal:
        ended, detail = refusal.code, refusal.detail
        code = 0 if refusal.code == "P1_PROTOCOL_REFUSED" else EXIT_REFUSED  # a refused setup / E turn is a per-subject outcome
    except BaseException as error:  # noqa: BLE001 - recorded, results still written, child still stopped
        ended, code = f"crashed:{type(error).__name__}", EXIT_FAILED
    finally:
        session.stop()
    sampling = carrier.get("sampling") if carrier is not None else None
    raw = carrier.get("output") if carrier is not None else None
    run: dict[str, Any] = {
        "kind": "observed", "condition": condition.id, "run": ordinal, "run_id": session.subject.run_id, "ended": ended,
        "seconds": round(time.monotonic() - started, 1),
        "counts": counts,
        "raw_output_fenced": ("```" in raw) if isinstance(raw, str) else None,  # the model's own text, before the app's reply path
        "applied": {
            "config_composition_mode": _config_mode(session),
            "bare_chat": _applied(carrier, bare_chat_adapter.RECORD_KEY),
            "header_variant": _applied(carrier, header_variant.RECORD_KEY),
            "carrier_call_found": carrier is not None,
        },
        "sampling": None if not isinstance(sampling, dict) else {
            "temperature": sampling.get("temperature"), "do_sample": sampling.get("do_sample")},
        "s1_request_chars_sent": None if session.s1_sent is None else len(session.s1_sent),
        "private_dir": str(private_directory),  # the raw replies (p1.turns.jsonl, model_calls.jsonl): private, never reported
    }
    if detail:
        run["detail"] = detail[:200]
    return run, code


def _write_results(path: Path, payload: dict[str, Any]) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, indent=1, default=str)


def table(summaries: list[dict[str, Any]]) -> list[str]:
    lines = [f"{'cond':<5}{'name':<24}{'reached':>8}{'fenced':>8}{'strict_ok':>10}{'keys_ok*':>9}{'pass*':>7}  fenced 95% interval"]
    for row in summaries:
        interval = row["fenced_ci95"]
        lines.append(
            f"{row['condition']:<5}{row['name']:<24}{row['reached_s1']:>3}/{row['planned']:<4}{row['fenced']:>8}{row['strict_ok']:>10}"
            f"{row['keys_complete_unfenced']:>9}{row['would_pass_unfenced']:>7}  "
            + ("n/a" if interval is None else f"{interval[0]:.2f}..{interval[1]:.2f}"))
    lines.append("* analysis only: counted inside the fence; the strict parser (strict_ok) is unchanged and decides nothing here.")
    return lines


def _summary_lines(args: argparse.Namespace, model: ModelOverride, conditions: tuple[Condition, ...]) -> list[str]:
    return [
        f"model id: {model.model_id}", f"revision: {model.revision}", f"hf_home: {model.hf_home}", f"4-bit: {model.load_in_4bit}",
        f"base: {args.base}", "turns per subject: setup, E, S1 (no review, no E2, no S2)",
        *[f"condition {c.id} {c.name}: x{c.repeats}, T={c.temperature}, composition={c.composition_mode or 'default'}, "
          f"header={c.header_variant}, bare={c.bare_chat}, S1 text={c.request_variant}" for c in conditions],
        f"fresh subjects in total: {sum(c.repeats for c in conditions)}; model calls are recorded privately",
        "a fresh throwaway subject per run; no production state is touched; observations only, no verdict",
    ]


def list_conditions() -> list[str]:
    lines = [f"{c.id}  stage {c.stage}  x{c.repeats:<3} {c.name:<22} T={c.temperature:<4} {c.factor}" for c in CONDITIONS.values()]
    lines.append(f"stage 1 = A,B ({sum(CONDITIONS[i].repeats for i in 'AB')} subjects); stage 2 = C,D,E,F "
                 f"({sum(CONDITIONS[i].repeats for i in 'CDEF')} subjects); stage 3 = G,H (follow-up only).")
    return lines


def _run(
    args: argparse.Namespace, *, attest: Attest, gpu_runner: Callable[[], str] | None,
) -> int:
    conditions = _check_arguments(args)
    base = Path(args.base)
    check_not_production(base)  # BEFORE anything is created
    model = _model(args)
    launch: HumanLaunch | None = None
    revision = ""
    if model is not None:
        revision = check_pinned_revision(model)
        assert model.revision is not None
        launch = attest(
            STAGE, model_digest(model), human_flag=bool(args.human_launch), revision8=model.revision[:8],
            before_confirm=lambda _terminal: _summary_lines(args, model, conditions),
        )
        gpu.check_free(runner=gpu_runner)
    launch_id = uuid.uuid4().hex[:10]
    results_path = Path(base) / f"{RESULTS_PREFIX}{launch_id}.json"
    runs: dict[str, list[dict[str, Any]]] = {c.id: [] for c in conditions}
    stopped: dict[str, Any] | None = None
    code = 0

    def payload() -> dict[str, Any]:
        summaries = [summarize(c, runs[c.id]) for c in conditions]
        return {
            "kind": "observations", "verdict": None, "fixture_only": model is None, "launch": launch_id,
            "model_revision": revision or None, "issue": 523,
            "conditions": {c.id: asdict(c) for c in conditions},
            "runs": runs, "summary": summaries, "stopped": stopped,
        }

    first = True
    for condition in conditions:
        for ordinal in range(1, condition.repeats + 1):
            if model is not None and not first:
                try:
                    gpu.check_free(runner=gpu_runner)  # before EVERY subject
                except GuardRefusal as refusal:
                    stopped = {"before": f"{condition.id}#{ordinal}", "code": refusal.code, "detail": refusal.detail}
                    code = EXIT_REFUSED
                    break
            first = False
            run, run_code = _one_subject(base, condition, ordinal, model=model, launch=launch)
            runs[condition.id].append(run)
            counts = run["counts"]
            print(f"  -> {run['ended']}" + ("" if counts is None else f": {counts['reply_class']} (fenced={counts['fenced']}, strict_ok={counts['strict_ok']})"))
            _write_results(results_path, payload())  # after every subject: Ctrl-C keeps what was done
            if run_code:
                code = run_code
                stopped = {"before": f"{condition.id}#{ordinal + 1}", "code": run["ended"], "detail": "the previous run did not complete"}
                break
        if code:
            break
    _write_results(results_path, payload())
    print("\n".join(table([summarize(c, runs[c.id]) for c in conditions])))
    print(f"results (counts and labels only): {results_path}")
    print(artifacts.RETENTION_NOTE.strip())
    print("These are observations, not a verdict on the model.")
    return code


def run(args: argparse.Namespace) -> int:
    """The public entry: real terminal, real environment, real GPU probe."""

    return _run(args, attest=attest_human_launch, gpu_runner=None)


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="experiments.r20.s1_fence", description=__doc__.split("\n\n")[0])
    top.add_argument("--base", help="absolute directory for the throwaway subjects (never production)")
    top.add_argument("--model-id", help="explicit org/name; never read from a host")
    top.add_argument("--hf-home", help="absolute HF cache directory (read only)")
    top.add_argument("--model-revision", help="the pinned 40-hex commit digest")
    top.add_argument("--no-4bit", action="store_true")
    top.add_argument("--max-new-tokens", type=int)
    top.add_argument("--conditions", metavar="IDS", help=f"comma list of condition ids ({', '.join(CONDITIONS)}); default A,B")
    top.add_argument("--repeats", type=int, default=None,
                     help=f"fresh subjects per condition, 1..{MAX_REPEATS} (default: the condition's own, 10; F: 3 because greedy)")
    top.add_argument("--list", action="store_true", help="print the condition table and exit (touches nothing)")
    top.add_argument("--human-launch", action="store_true")
    top.add_argument("--scripted", action="store_true", help="FIXTURE ONLY: scripted provider, no GPU, no model")
    return top


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.list:
        print("\n".join(list_conditions()))
        return 0
    if not args.base:
        print("s1fence refused: --base is required", file=sys.stderr)
        return EXIT_REFUSED
    try:
        return run(args)
    except GuardRefusal as refusal:
        print(f"s1fence refused: {refusal.code} {refusal.detail}".rstrip(), file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["CONDITIONS", "REQUEST_VARIANTS", "Condition", "exact_interval", "fence_counts", "main", "parser", "run", "summarize"]
