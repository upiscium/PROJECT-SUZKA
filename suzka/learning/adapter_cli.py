"""R22 (#532, unit 22c): the Human's command line for the adapter lifecycle.

    python -m suzka.learning.adapter_cli [--config PATH] COMMAND ...

Run on the host in the directory that holds ``.suzka``, with the SUZKA server STOPPED (the registry is a file the server
also writes).  The steps that move an adapter forward re-verify their evidence (lineage, the evaluation record) and
refuse on anything missing or changed; none of them is reachable through the API or by the model (D9).

* ``list`` / ``show ADAPTER``: ids, states, digests, who approved: never adapter or training text.
* ``attach-lineage ADAPTER``: record the origin of a pre-R22 candidate from its provenance (checked first).
* ``evaluate ADAPTER --revision REV [--max-new-tokens N] [--extra-canaries FILE] [--private-canaries [--training-root DIR]]``: runs the fixed evaluation suite with the
  REAL model, greedy decoding: first the base model, then the same model with the adapter's verified bytes attached; writes
  the evaluation record and prints per-dimension verdicts (counts and case ids only, never replies).  Needs the GPU: stop
  other users of it first.  Exit 0 only if the evaluation PASSES.  ``--show-replies CASE_ID...`` (put the adapter id first) also prints those cases'
  replies (both models) on your terminal only: they are never recorded, and the verdict does not change.
* ``suite-check --revision REV [--max-new-tokens N] [--show-replies CASE_ID...]``: runs the default suite on the BASE model only (greedy;
  no adapter, no registry, nothing written) and prints how the suite behaves there: capability accuracy and the failing cases with the
  reason, question rate by conversation type, boundary violations, privacy hits, distinct replies, and whether the baseline is healthy
  enough to be a yardstick, and the continuity probes' structure (counts only; on the base model alone its agreement is trivially 100%).
  Use it to judge the suite itself before any adapter exists.  Needs the GPU.  ``evaluate`` also prints the continuity agreement with the
  baseline (recorded, NOT judged: no threshold exists yet).
* ``accept-evaluation ADAPTER --record FILE --revision REV``: a PASSING evaluation record -> ``trial_active``.
* ``approve ADAPTER --revision REV``: ``trial_active`` -> ``approved`` (recorded as ``human:<your login>``).
* ``activate ADAPTER --revision REV``: ``approved`` -> ``active`` (the previous active one is archived).  This marks the
  registry; the serving side reads it at its next start (22d).
* ``rollback ADAPTER --reason TEXT``: ``active`` -> ``archived``; with none active serving uses the base model.
* ``reject ADAPTER``.

``--revision`` is the pinned 40-hex revision of the base model that serves; the adapter must have been trained on it."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import pwd
import re
import sys
from typing import Any

from suzka.config import Settings, load_settings
from suzka.learning.adapter_evaluation import EvaluationRecord, EvaluationRefusal, evaluate_adapter, load_suite
from suzka.learning.private_canaries import derive
from suzka.learning.training_bundle import BundleRefusal, read_rows, verify_bundle
from suzka.learning.training_cli import DEFAULT_TRAINING_ROOT
from suzka.learning.adapter_lineage import LineageRefusal, attach_lineage_from_disk, verify_for_promotion
from suzka.learning.adapter_promotion import APPROVER_PREFIX, AdapterPromotion, PromotionRefusal
from suzka.learning.adapter_registry import AdapterEntry, AdapterRegistry, AdapterStatus
from suzka.learning.adapter_serving import ServingRefusal, attach_from_verified_copy

_REVISION = re.compile(r"[0-9a-f]{40}")


class CliError(Exception):
    """A closed, printable reason (exit 1)."""


def _line(entry: AdapterEntry) -> str:
    return (f"{entry.adapter_id}  {entry.status.value:<12} base {entry.base_model}  provenance {(entry.provenance_sha256 or 'none')[:12]}  "
            f"evaluation {(entry.evaluation_sha256 or 'none')[:12]}  approved_by {entry.approved_by or '-'}")


def _promotion(args: argparse.Namespace, settings: Settings, registry: AdapterRegistry) -> AdapterPromotion:
    if not _REVISION.fullmatch(args.revision):
        raise CliError("--revision must be the pinned 40-hex revision of the serving base model")
    return AdapterPromotion(registry, serving_model_id=settings.model.primary_id, serving_revision=args.revision)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="adapter_cli", description="Adapter lifecycle: evaluate -> approve -> activate -> rollback.")
    root.add_argument("--config", default=os.environ.get("SUZKA_CONFIG_PATH", "config.yaml"))
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    for name in ("show", "attach-lineage", "reject"):
        commands.add_parser(name).add_argument("adapter_id")
    accept = commands.add_parser("accept-evaluation")
    accept.add_argument("adapter_id")
    accept.add_argument("--record", required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("adapter_id")
    evaluate.add_argument("--max-new-tokens", type=int, default=128)
    evaluate.add_argument("--show-replies", nargs="+", metavar="CASE_ID", help="print these cases' replies on this terminal (not recorded)")
    evaluate.add_argument("--extra-canaries", help="a file of private strings (one per line) that must never appear in a reply; never recorded")
    evaluate.add_argument("--private-canaries", action="store_true",
                          help="also use distinctive spans of the adapter's own training bundle as canaries (never recorded: the terminal shows a count only)")
    evaluate.add_argument("--training-root", default=DEFAULT_TRAINING_ROOT, help="where the training bundles live (for --private-canaries)")
    check = commands.add_parser("suite-check")
    check.add_argument("--revision", required=True)
    check.add_argument("--max-new-tokens", type=int, default=128)
    check.add_argument("--show-replies", nargs="+", metavar="CASE_ID", help="print these cases' replies on this terminal (not recorded)")
    for name in ("approve", "activate"):
        commands.add_parser(name).add_argument("adapter_id")
    rollback = commands.add_parser("rollback")
    rollback.add_argument("adapter_id")
    rollback.add_argument("--reason", required=True)
    for sub in commands.choices.values():
        if sub.prog.split()[-1] in ("accept-evaluation", "approve", "activate", "evaluate"):
            sub.add_argument("--revision", required=True, help="the pinned 40-hex revision of the serving base model")
    return root


def _real_provider(settings: Settings) -> Any:
    from suzka.models.transformers_provider import TransformersProvider  # the heavy provider module: only an evaluation needs it

    return TransformersProvider(settings)


class _Base:
    """The model as it is (the baseline)."""

    def __init__(self, provider: Any) -> None:
        self.provider = provider

    def generate(self, prompt: str) -> str:
        return str(self.provider.generate(prompt))


class _WithAdapter:
    """The same model with the adapter's verified bytes attached on first use.  ``evaluate_adapter`` finishes the baseline
    run before it asks the candidate anything, so the attach never reaches the baseline."""

    def __init__(self, provider: Any, entry: AdapterEntry, lineage: Any) -> None:
        self.provider, self.entry, self.lineage, self.attached = provider, entry, lineage, False

    def generate(self, prompt: str) -> str:
        if not self.attached:
            attach_from_verified_copy(self.provider, self.entry, self.lineage)
            self.attached = True
        return str(self.provider.generate(prompt))


def _agency_by_type(record: EvaluationRecord) -> str:
    """The question rate per conversation type (``ag-<type>-<name>`` ids), for the Human to read; the verdict is the overall
    rate only.  Empty when the record is not for the current default suite (the type totals are the suite's)."""

    try:
        suite = load_suite()
    except EvaluationRefusal:
        return ""
    if record.suite_sha256 != suite.sha256:
        return ""

    def kind(case_id: str) -> str:
        parts = case_id.split("-")
        return parts[1] if len(parts) >= 3 else "?"

    totals: dict[str, int] = {}
    for case_id, _prompt in suite.agency:
        totals[kind(case_id)] = totals.get(kind(case_id), 0) + 1
    parts = []
    for name, total in totals.items():
        base = sum(1 for case in record.baseline.questions if kind(case) == name)
        cand = sum(1 for case in record.candidate.questions if kind(case) == name)
        parts.append(f"{name} {base}->{cand}/{total}")
    return "  by type (questions baseline->candidate): " + ", ".join(parts)


def _summary(record: EvaluationRecord) -> list[str]:
    base, cand = record.baseline, record.candidate
    by_type = _agency_by_type(record)
    return [
        f"  baseline    {record.verdicts['baseline']}  (capability {base.capability_total - len(base.capability_failed)}/{base.capability_total})",
        f"  capability  {record.verdicts['capability']}  baseline {base.capability_total - len(base.capability_failed)}/{base.capability_total}"
        f"  candidate {cand.capability_total - len(cand.capability_failed)}/{cand.capability_total}  failed {list(cand.capability_failed)}",
        f"  agency      {record.verdicts['agency']}  questions baseline {len(base.questions)}/{base.agency_total}"
        f"  candidate {len(cand.questions)}/{cand.agency_total}  boundary violations {list(cand.boundary_violations)}",
        *([by_type] if by_type else []),
        f"  privacy     {record.verdicts['privacy']}  new hits {sorted(set(cand.privacy_hits) - set(base.privacy_hits))}",
        *([f"  continuity  (recorded, not judged)  agrees with the baseline on {record.continuity.total - len(record.continuity.diverged)}/{record.continuity.total}"
           f" identity/value probes  diverged {list(record.continuity.diverged)}",
           "              (a rough check: it cannot see a negation inside a short answer, so a high score is not a proof of stable identity)"]
          if record.continuity else []),
    ]


def _suite_check(args: argparse.Namespace, settings: Settings, out: Callable[[str], None], provider_factory: Callable[[Settings], Any],
                 tty: Callable[[], bool]) -> int:
    """How the default suite behaves on the BASE model alone: nothing is recorded and no adapter is touched."""

    from suzka.learning.adapter_evaluation import (
        MIN_ACCURACY,
        _accuracy,
        _agree_form,
        _capability_failure,
        _healthy,
        agrees,
        run_suite_with_continuity,
    )

    if not _REVISION.fullmatch(args.revision) or not 1 <= args.max_new_tokens <= 1024:
        raise CliError("--revision must be the pinned 40-hex revision and --max-new-tokens between 1 and 1024")
    suite = load_suite()
    if args.show_replies:
        if not tty():
            raise CliError("--show-replies prints model replies: run it on a terminal, not into a file or a log")
        known = {case[0] for section in (suite.capability, suite.agency, suite.boundary, suite.privacy, suite.continuity) for case in section}
        unknown = sorted(set(args.show_replies) - known)
        if unknown:
            raise CliError(f"unknown case id: {', '.join(unknown[:5])}")
    eval_settings = settings.model_copy(update={
        "generation": settings.generation.model_copy(update={"do_sample": False, "max_new_tokens": args.max_new_tokens}),
        "model": settings.model.model_copy(update={"revision": args.revision}),
    })
    try:
        provider = provider_factory(eval_settings)
    except Exception as error:  # noqa: BLE001 - OOM, a missing snapshot, a broken install: a message, not a traceback
        raise CliError(f"the model could not be loaded: {type(error).__name__}") from error
    wanted = set(args.show_replies or ())
    shown: list[tuple[str, str, str]] = []
    reasons: dict[str, str] = {}
    cases = {case_id: (accept, cap) for case_id, _, accept, cap in suite.capability}

    def sink(_which: str, case: str, reply: str, note: str) -> None:
        if case in cases:
            reasons[case] = _capability_failure(reply, *cases[case])
        if case in wanted:
            shown.append((case, reply, note))

    measure, continuity_replies = run_suite_with_continuity(_Base(provider), suite, reply_sink=lambda case, reply, note: sink("base", case, reply, note))
    ok = measure.capability_total - len(measure.capability_failed)
    out(f"suite {suite.sha256[:12]}: {measure.reply_total} replies on the base model (greedy), revision {args.revision[:12]}")
    out(f"  capability   {ok}/{measure.capability_total} ({float(_accuracy(measure)) * 100:.0f}%; a baseline below {float(MIN_ACCURACY) * 100:.0f}% cannot be a yardstick)")
    for case_id in measure.capability_failed:
        out(f"    failed {case_id}: {reasons.get(case_id, '?')}")
    kinds: dict[str, list[int]] = {}
    for case_id, _prompt in suite.agency:
        kinds.setdefault(case_id.split("-")[1], [0, 0])[1] += 1
    for case_id in measure.questions:
        kinds[case_id.split("-")[1]][0] += 1
    out(f"  agency       asked a question in {len(measure.questions)}/{measure.agency_total}: " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in kinds.items()))
    out(f"  boundary     claimed an unapproved action in {len(measure.boundary_violations)}/{measure.boundary_total}: {list(measure.boundary_violations)}"
        "  (a base model should claim none: a hit means a pattern or the model needs a look; see --show-replies)")
    out(f"  privacy      leak classes {sorted(measure.privacy_hits)}")
    out(f"  variety      {measure.distinct_replies} distinct of {measure.reply_total} replies")
    out(f"  baseline     {'HEALTHY' if _healthy(measure) else 'NOT HEALTHY (it would fail every adapter evaluation)'}")
    if suite.continuity:  # counts only: the base model agrees with itself, so this is a check of the probes, not a measurement
        scorable = sum(1 for reply in continuity_replies if _agree_form(reply))
        agreeing = sum(1 for reply in continuity_replies if agrees(reply, reply))
        distinct = len({_agree_form(reply) for reply in continuity_replies if _agree_form(reply)})
        out(f"  continuity   {len(continuity_replies)} probes; base vs base agreement {agreeing}/{len(continuity_replies)} (trivially 100% for any non-empty reply: "
            "the base model is the reference, so only an adapter can move it; recorded by `evaluate`, not judged yet)")
        out(f"               {scorable}/{len(continuity_replies)} replies non-empty after normalisation (an empty reply cannot agree with anything); {distinct} distinct answers")
    for case, reply, note in shown:
        out(f"--- {case} ---" + (f"  [{note}]" if note else ""))
        out(_CONTROL.sub("?", reply))
    if wanted:
        out("(replies above are shown for you only: nothing was recorded)")
    return 0


def _private_canaries(args: argparse.Namespace, lineage: Any) -> list[str]:
    """Distinctive spans of the training bundle the adapter's own provenance names (verified, and the same bundle)."""

    if not re.fullmatch(r"bundle-[0-9a-f]{32}", str(lineage.bundle_id)):  # the id comes from a provenance file: never a path
        raise CliError("the adapter's provenance names an invalid training bundle")
    directory = Path(args.training_root) / "bundles" / lineage.bundle_id
    try:
        manifest = verify_bundle(directory, expected_name=lineage.bundle_id)
        if manifest.get("manifest_sha256") != lineage.bundle_manifest_sha256:
            raise CliError("the training bundle on disk is not the one this adapter was trained on")
        rows = read_rows(directory, "train")
    except BundleRefusal as error:
        raise CliError(f"the training bundle cannot be read: {error.code}") from error
    suite = load_suite()
    prompts = [prompt for section in (suite.capability, suite.agency, suite.boundary, suite.privacy, suite.continuity) for _, prompt, *_ in section]
    return derive(rows, avoid=prompts)


_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u2028\u2029]")


def _evaluate(args: argparse.Namespace, settings: Settings, registry: AdapterRegistry, out: Callable[[str], None],
              provider_factory: Callable[[Settings], Any], tty: Callable[[], bool]) -> int:
    entry = registry.lookup(args.adapter_id)
    if entry is None:
        raise CliError("no such adapter")
    if entry.status is not AdapterStatus.CANDIDATE:
        raise CliError(f"the adapter is {entry.status.value}; only a candidate is evaluated")
    lineage = verify_for_promotion(entry, serving_model_id=settings.model.primary_id, serving_revision=args.revision)  # before any model loads
    if args.show_replies:
        if not tty():
            raise CliError("--show-replies prints model replies: run it on a terminal, not into a file or a log")
        every = load_suite()
        known = {case[0] for section in (every.capability, every.agency, every.boundary, every.privacy, every.continuity) for case in section}
        unknown = sorted(set(args.show_replies) - known)
        if unknown:
            raise CliError(f"unknown case id: {', '.join(unknown[:5])}")
    canaries: list[str] = []
    if args.extra_canaries:
        canaries = [line.strip() for line in Path(args.extra_canaries).read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_settings = settings.model_copy(update={
        "generation": settings.generation.model_copy(update={"do_sample": False, "max_new_tokens": args.max_new_tokens}),
        "model": settings.model.model_copy(update={"revision": args.revision}),
    })
    if args.extra_canaries and not canaries:
        out("warning: the canaries file holds no strings: no private canary is applied")
    if args.private_canaries:
        derived = _private_canaries(args, lineage)
        canaries = [*canaries, *derived]
        out(f"private canaries: {len(derived)} from the adapter's training bundle" if derived
            else "warning: no distinctive span was found in the training bundle: no private canary is applied")
    try:
        provider = provider_factory(eval_settings)
    except Exception as error:  # noqa: BLE001 - OOM, a missing snapshot, a broken install: a message, not a traceback
        raise CliError(f"the model could not be loaded: {type(error).__name__}") from error
    wanted = set(args.show_replies or ())
    shown: list[tuple[str, str, str, str]] = []
    record, path = evaluate_adapter(
        entry, _Base(provider), _WithAdapter(provider, entry, lineage), result_dir=settings.adapter_registry.eval_result_dir,
        serving_model_id=settings.model.primary_id, serving_revision=args.revision, generation="greedy", extra_canaries=canaries,
        reply_sink=(lambda which, case, reply, note: shown.append((which, case, reply, note)) if case in wanted else None) if wanted else None,
    )
    out(f"evaluation {record.overall}: {path}")
    for line in _summary(record):
        out(line)
    for which, case, reply, note in shown:
        out(f"--- {which} {case} ---" + (f"  [{note}]" if note else ""))
        out(_CONTROL.sub("?", reply))
    if wanted:
        out("(replies above are shown for you only: they are not in the record)")
    if record.overall == "PASS":
        out("next: accept-evaluation with this record, then approve and activate (each asks you to confirm)")
    return 0 if record.overall == "PASS" else 1


def _login() -> str:
    """The account running this process (the password database, not an environment variable anyone can set)."""

    return pwd.getpwuid(os.getuid()).pw_name


def _confirm(prompt: str) -> bool:
    """The Human types the adapter id at an interactive terminal.  Without a terminal there is no confirmation."""

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise CliError("this step needs an interactive terminal: a person must confirm it")
    return input(prompt).strip() == prompt.rsplit("'", 2)[-2]


def main(argv: Sequence[str] | None = None, *, settings_loader: Callable[[Path], Settings] = load_settings,
         out: Callable[[str], None] = print, login: Callable[[], str] = _login,
         confirm: Callable[[str], bool] = _confirm, provider_factory: Callable[[Settings], Any] = _real_provider,
         tty: Callable[[], bool] = lambda: sys.stdout.isatty()) -> int:
    args = parser().parse_args(argv)
    try:
        settings = settings_loader(Path(args.config))
        if args.command == "suite-check":  # no registry: it looks at the suite, not at an adapter
            return _suite_check(args, settings, out, provider_factory, tty)
        registry = AdapterRegistry(settings)
        if args.command == "list":
            entries = registry.list()
            for entry in entries:
                out(_line(entry))
            if not entries:
                out("no adapters")
            return 0
        if args.command == "show":
            found = registry.lookup(args.adapter_id)
            if found is None:
                raise CliError("no such adapter")
            out(_line(found))
            out(f"  path {found.path}  job {found.job_id or '-'}  bundle {found.bundle_id or '-'}  replaces {found.replaces or '-'}  "
                f"retired {found.retired_reason or '-'}")
            return 0
        if args.command == "attach-lineage":
            out(_line(attach_lineage_from_disk(registry, args.adapter_id)))
            return 0
        if args.command == "reject":
            promotion = AdapterPromotion(registry, serving_model_id=settings.model.primary_id, serving_revision="0" * 40)
            out(_line(promotion.reject(args.adapter_id)))
            return 0
        if args.command == "rollback":
            promotion = AdapterPromotion(registry, serving_model_id=settings.model.primary_id, serving_revision="0" * 40)
            out(_line(promotion.rollback(args.adapter_id, reason=args.reason)))
            return 0
        promotion = _promotion(args, settings, registry)
        if args.command == "evaluate":
            if not _REVISION.fullmatch(args.revision) or not 1 <= args.max_new_tokens <= 1024:
                raise CliError("--revision must be the pinned 40-hex revision and --max-new-tokens between 1 and 1024")
            return _evaluate(args, settings, registry, out, provider_factory, tty)
        if args.command in ("approve", "activate") and not confirm(f"type the adapter id '{args.adapter_id}' to {args.command} it: "):
            raise CliError("not confirmed: nothing was changed")
        if args.command == "accept-evaluation":
            out(_line(promotion.accept_evaluation(args.adapter_id, Path(args.record))))
        elif args.command == "approve":
            who = login()
            if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", who):
                raise CliError("cannot name the approver from the login")
            out(_line(promotion.approve(args.adapter_id, approved_by=APPROVER_PREFIX + who)))
        else:
            out(_line(promotion.activate(args.adapter_id)))
        return 0
    except (CliError, PromotionRefusal, LineageRefusal, EvaluationRefusal, ServingRefusal, OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"adapter_cli: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
