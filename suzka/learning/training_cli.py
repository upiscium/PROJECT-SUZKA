"""R21 (#525, unit 21c-3): the Human's command line for governed training.

    python -m suzka.learning.training_cli [--config PATH] [--training-root DIR] COMMAND ...

Run it in the directory that holds ``.suzka`` (like the server: relative paths resolve against the working
directory), with the SUZKA server STOPPED: the memory store is opened as the server opens it (the same startup scrub of
legacy private fields), and one training runner owns the jobs root.

Commands (the flow of #525's positive E2E):

* ``check-env``: library versions, CUDA, the HF cache and offline flag (no model is loaded).
* ``candidates``: the unarchived committed episodes, as ids, times, emotion numbers and LENGTHS only; ``*`` marks the
  ones the SLEEP rule would pick.  ``show EPISODE_ID`` prints one episode's visible text, on your terminal, because you
  asked for it.
* ``adoption-template --out FILE EPISODE_ID...``: a skeleton adoption list with an EMPTY reason for each id.  You write
  the reasons; an empty reason is refused.  Nothing is adopted until you list it (consent is yours: D9).
* ``build-bundle --adopt FILE ...``: governance (adoption, inspection, fixed split) and the immutable bundle; prints the
  bundle id and counts, never text.
* ``request BUNDLE_ID``: a QUEUED job (``requested_by`` HUMAN).  ``run JOB_ID``: reconcile, check the admission gate,
  start the job, show progress; Ctrl-C (or SIGTERM) cancels it.  ``status [JOB_ID]``, ``cancel JOB_ID``.
* ``import JOB_ID``: the adapter becomes a registry CANDIDATE with its provenance.  Nothing is evaluated, approved or
  activated here (R22), and fixture results are never imported by this command.

The admission gate is the Journal's soft band, computed from the live Journal bytes (active file plus rotated
segments) against the configured limits without opening the Journal: above ``max_total_bytes - soft_band_bytes`` a NEW
job does not start (a running job is never interrupted by it).

Output is ids, counts, states and numbers; model text appears only for ``show``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from typing import Any, Final, Protocol

from suzka.config import Settings, load_settings
from suzka.learning.adapter_registry import AdapterRegistry
from suzka.learning.qlora_command import training_command
from suzka.learning.qlora_worker import check_environment
from suzka.learning.training_bundle import BundleRefusal, BundleSpec, build_bundle, verify_bundle, write_bundle
from suzka.learning.training_governance import CandidateRecord, GovernanceRefusal, govern, parse_adoption_list
from suzka.learning.training_import import ImportRefusal, import_job
from suzka.learning.training_job_runner import JobRunner
from suzka.learning.training_job_store import ACTIVE, JobRefusal, JobState, JobStore, Requester, TrainingJob
from suzka.learning.training_result import ResultRefusal, validate_result

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_TRAINING_ROOT: Final = ".suzka/training"
PROGRESS_SECONDS: Final = 5.0
SOFT_RULE_AROUSAL: Final = 0.7  # the SLEEP selection rule (suzka/learning/sleep_consolidation.py), for the marker only
SOFT_RULE_VALENCE: Final = 0.6
_REVISION: Final = re.compile(r"[0-9a-f]{40}")


class CliError(Exception):
    """A closed, printable reason (exit 1)."""


class MemoryReader(Protocol):
    def unarchived(self) -> list[Any]: ...

    def committed(self, episode_id: str) -> Any | None: ...


class _Memory:
    """The real reader: the server's own memory system (committed DB1 records only)."""

    def __init__(self, settings: Settings) -> None:
        from suzka.memory import DualMemorySystem

        self.system = DualMemorySystem(settings)

    def unarchived(self) -> list[Any]:
        return list(self.system._get_unarchived_episodic_records())  # noqa: SLF001 - what SLEEP itself reads

    def committed(self, episode_id: str) -> Any | None:
        found = self.system.get_committed_episodic(episode_id)
        return None if found is None else found.record


def default_memory(settings: Settings) -> MemoryReader:
    return _Memory(settings)


@dataclass(frozen=True, slots=True)
class Paths:
    root: Path
    bundles: Path
    jobs: Path
    adapters: Path
    store: Path


def _paths(args: argparse.Namespace) -> Paths:
    root = Path(args.training_root).absolute()
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    if root.is_symlink() or os.stat(root).st_mode & 0o077:
        raise CliError("the training root must be a private (0700) directory that is not a link")
    return Paths(root, root / "bundles", root / "jobs", root / "adapters", root / "jobs.sqlite3")


def journal_live_bytes(journal_path: Path) -> int:
    """Live Journal bytes: the active file plus the rotated segments ``<name>.<8 digits>`` (archives are not counted)."""

    total = journal_path.stat().st_size if journal_path.exists() else 0
    pattern = re.compile(re.escape(journal_path.name) + r"\.\d{8}$")
    if journal_path.parent.is_dir():
        total += sum(entry.stat().st_size for entry in journal_path.parent.iterdir() if pattern.fullmatch(entry.name) and entry.is_file())
    return total


def admission_gate(settings: Settings) -> Callable[[], bool]:
    """True while a NEW job may start: the Journal is below its soft band (or has no limit)."""

    limit = settings.event_journal.max_total_bytes
    band = settings.event_journal.soft_band_bytes
    path = Path(settings.event_journal.path)

    def admits() -> bool:
        if limit is None:
            return True
        return journal_live_bytes(path) <= limit - band

    return admits


def _is_soft_rule(record: Any) -> bool:
    return bool(record.emotion_arousal > SOFT_RULE_AROUSAL or abs(record.emotion_valence) > SOFT_RULE_VALENCE)


def _candidate(record: Any) -> CandidateRecord:
    return CandidateRecord(
        episode_id=record.id, context_id=record.context_id, user_input=record.user_input, response=record.response,
        metadata=dict(record.metadata or {}),
    )


# ------------------------------------------------------------------------------------------- commands


def cmd_candidates(args: argparse.Namespace, memory: MemoryReader, out: Callable[[str], None]) -> int:
    records = sorted(memory.unarchived(), key=lambda r: (r.created_at, r.id))
    if args.limit:
        records = records[-args.limit:]
    out("  id                                         created (UTC)         arousal valence  in/out chars")
    for record in records:
        mark = "*" if _is_soft_rule(record) else " "
        out(f"{mark} {record.id:<42} {record.created_at[:19]:<21} {record.emotion_arousal:7.2f} {record.emotion_valence:7.2f}  "
            f"{len(record.user_input)}/{len(record.response)}")
    out(f"{len(records)} unarchived committed episodes; * = the SLEEP rule would select it (arousal > {SOFT_RULE_AROUSAL} or |valence| > {SOFT_RULE_VALENCE})")
    return 0


def cmd_opportunity(settings: Settings, paths: Paths, memory: MemoryReader, out: Callable[[str], None]) -> int:
    """Is this a good moment to learn?  Read-only (#526 stage 1): counts and states, never text."""

    from suzka.chat_log import ChatLogStore
    from suzka.learning.training_opportunity import assess, describe, facts_from_records, gpu_memory, read_job_facts

    last_training, active, known = read_job_facts(paths.store)
    try:
        last_chat = ChatLogStore(settings.chat_log.path).last_activity() if Path(settings.chat_log.path).exists() else None
    except Exception:  # noqa: BLE001 - an unreadable log is "no chat seen", not a failure of this report
        last_chat = None
    opportunity = assess(episodes=facts_from_records(memory.unarchived()), last_training_utc=last_training, job_active=active,
                         last_chat_utc=last_chat, journal_admits=admission_gate(settings)(), gpu=gpu_memory(), job_state_known=known)
    for line in describe(opportunity):
        out(line)
    return 0


def cmd_show(args: argparse.Namespace, memory: MemoryReader, out: Callable[[str], None]) -> int:
    record = memory.committed(args.episode_id)
    if record is None:
        raise CliError("no committed episode has that id")
    out(f"episode {record.id}  context {record.context_id}  arousal {record.emotion_arousal:.2f}  valence {record.emotion_valence:.2f}")
    out("--- input ---")
    out(record.user_input)
    out("--- response ---")
    out(record.response)
    return 0


def cmd_adoption_template(args: argparse.Namespace, out: Callable[[str], None]) -> int:
    path = Path(args.out)
    if path.exists():
        raise CliError("the output file exists: it is never overwritten")
    template = {"schema": 1, "adopted": [{"episode_id": episode_id, "reason": ""} for episode_id in args.episode_ids]}
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(template, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    out(f"wrote {path}: write a reason for each episode (an empty reason is refused); an episode you remove is not adopted")
    return 0


def cmd_build_bundle(args: argparse.Namespace, settings: Settings, paths: Paths, memory: MemoryReader, out: Callable[[str], None]) -> int:
    try:
        adoptions = parse_adoption_list(json.loads(Path(args.adopt).read_text(encoding="utf-8")))
    except GovernanceRefusal as refusal:
        raise CliError(f"refused: {refusal.code} {refusal.detail}") from refusal
    except (OSError, ValueError) as error:
        raise CliError(f"cannot read the adoption list: {type(error).__name__}") from error
    unarchived = memory.unarchived()
    by_id = {record.id: record for record in unarchived}
    adopted_records = []
    for adoption in adoptions:
        record = by_id.get(adoption.episode_id) or memory.committed(adoption.episode_id)
        if record is None:
            raise CliError("an adopted episode is not a committed episode")
        adopted_records.append(record)
    parameters: dict[str, int | float | str | bool] = {
        "r": args.rank, "lora_alpha": args.lora_alpha, "lora_dropout": args.lora_dropout, "learning_rate": args.learning_rate,
        "max_steps": args.steps, "max_seq_len": args.max_seq_len, "gradient_accumulation_steps": args.accumulation,
        "per_device_batch_size": 1, "quantization": "nf4", "compute_dtype": "bfloat16",
    }
    spec = BundleSpec(args.base_model or settings.model.primary_id, args.revision, args.seed, parameters, args.code_version)
    try:
        split, _ = govern([_candidate(r) for r in adopted_records], adoptions, seed=args.seed)
        bundle = build_bundle(split, spec, not_adopted=max(0, len(unarchived) - len(adoptions)))
        directory, created = write_bundle(paths.bundles, bundle)
    except (GovernanceRefusal, BundleRefusal) as refusal:
        raise CliError(f"refused: {refusal.code} {refusal.detail}") from refusal
    counts = bundle.manifest["counts"]
    out(f"{'created' if created else 'exists'}: {bundle.bundle_id}  adopted {counts['adopted']} (train {counts['train']}, validation {counts['validation']}), "
        f"not adopted {counts['not_adopted']}, duplicate groups {counts['duplicate_groups']}")
    out(f"  {directory}")
    return 0


def _store(paths: Paths) -> JobStore:
    return JobStore(paths.store)


def _runner(args: argparse.Namespace, settings: Settings, paths: Paths, store: JobStore) -> JobRunner:
    hf_home = Path(args.hf_home or os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    extra = {"CUDA_VISIBLE_DEVICES": args.cuda_visible_devices} if args.cuda_visible_devices is not None else {}
    command = training_command(REPO_ROOT, hf_home, backend=args.backend, extra_environment=extra)
    return JobRunner(store, paths.jobs, paths.bundles, command, admission=admission_gate(settings), grace_s=args.grace)


def cmd_request(args: argparse.Namespace, paths: Paths, out: Callable[[str], None]) -> int:
    try:
        job = _store(paths).request(args.bundle_id, Requester.HUMAN, idempotency_key=args.key)
    except JobRefusal as refusal:
        raise CliError(f"refused: {refusal.code} {refusal.detail}") from refusal
    out(f"{job.job_id}  {job.state.value}  bundle {job.bundle_id}")
    return 0


def _summary(job: TrainingJob, paths: Paths) -> str:
    text = f"{job.job_id}  {job.state.value}  reason {job.reason}  exit {job.exit_code}"
    if job.state is JobState.COMPLETED:
        try:
            manifest = verify_bundle(paths.bundles / job.bundle_id)
            result = validate_result(paths.jobs / job.job_id / "result.json", paths.jobs / job.job_id / "adapter",
                                     job_id=job.job_id, bundle_manifest=manifest, allow_fixture=True)
            peak = "n/a" if result.peak_reserved_bytes is None else f"{result.peak_reserved_bytes / 2**30:.2f} GiB reserved"
            if result.backend == "fixture":
                text += "\n  (fixture backend: nothing was trained, and import will refuse it)"
            text += (f"\n  backend {result.backend}, steps {result.steps_done}, loss {result.first_loss:.4f} -> {result.last_loss:.4f}, "
                     f"validation {result.validation_before} -> {result.validation_after}, peak VRAM {peak}, {result.seconds:.0f} s")
        except (BundleRefusal, ResultRefusal) as refusal:
            text += f"\n  the result does not validate ({refusal.code}); import will refuse it"
    return text


def _interrupt(*_: object) -> None:
    raise KeyboardInterrupt


def cmd_run(args: argparse.Namespace, settings: Settings, paths: Paths, out: Callable[[str], None]) -> int:
    store = _store(paths)
    previous = signal.signal(signal.SIGTERM, _interrupt)  # before start: a SIGTERM never leaves a child unattended
    try:
        try:
            runner = _runner(args, settings, paths, store)
        except JobRefusal as refusal:
            raise CliError(f"refused: {refusal.code} {refusal.detail}") from refusal
        try:
            for ended in runner.reconcile():  # a job a previous CLI left behind is resolved first
                out(f"reconciled {ended.job_id}: {ended.state.value} ({ended.reason})")
            try:
                job = runner.start(args.job_id)
            except JobRefusal as refusal:
                raise CliError(f"not started: {refusal.code} {refusal.detail}") from refusal
            out(f"{job.job_id}  {job.state.value}" + ("" if job.state is JobState.RUNNING else f" ({job.reason})"))
            started = time.monotonic()
            try:
                while job.state in ACTIVE:
                    job = runner.wait(job.job_id, PROGRESS_SECONDS)
                    if job.state in ACTIVE:
                        out(f"  ... running {time.monotonic() - started:.0f} s")
            except KeyboardInterrupt:
                out("cancelling ...")
                signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl-C must not abandon the cancel
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                try:
                    job = runner.cancel(args.job_id)
                except JobRefusal:  # it ended between the last look and the interrupt
                    job = store.get(args.job_id)
                finally:
                    signal.signal(signal.SIGINT, signal.default_int_handler)
                    signal.signal(signal.SIGTERM, _interrupt)
            out(_summary(job, paths))
            return 0 if job.state is JobState.COMPLETED else 1
        finally:
            runner.close()
    finally:
        signal.signal(signal.SIGTERM, previous)


def cmd_status(args: argparse.Namespace, paths: Paths, out: Callable[[str], None]) -> int:
    store = _store(paths)
    try:
        jobs = [store.get(args.job_id)] if args.job_id else store.list_jobs()
    except JobRefusal as refusal:
        raise CliError(f"refused: {refusal.code}") from refusal
    for job in jobs:
        imported = store.get_import(job.job_id) if job.state is JobState.COMPLETED else None
        out(_summary(job, paths) + (f"\n  imported as {imported[0]}" if imported else ""))
    if not jobs:
        out("no jobs")
    return 0


def cmd_cancel(args: argparse.Namespace, settings: Settings, paths: Paths, out: Callable[[str], None]) -> int:
    """Cancel a job left behind (reconciled first).  A job owned by a live ``run`` is cancelled with Ctrl-C there:
    this command then reports RUNNER_LOCKED."""

    store = _store(paths)
    try:
        runner = _runner(args, settings, paths, store)
    except JobRefusal as refusal:
        raise CliError(f"not cancelled: {refusal.code} {refusal.detail}") from refusal
    try:
        runner.reconcile()
        out(_summary(runner.cancel(args.job_id), paths))
    except JobRefusal as refusal:
        raise CliError(f"not cancelled: {refusal.code} {refusal.detail}") from refusal
    finally:
        runner.close()
    return 0


def cmd_import(args: argparse.Namespace, settings: Settings, paths: Paths, out: Callable[[str], None]) -> int:
    store = _store(paths)
    try:
        imported = import_job(store, paths.jobs, paths.bundles, AdapterRegistry(settings), paths.adapters, args.job_id)  # never allow_fixture
    except (ImportRefusal, JobRefusal) as refusal:
        raise CliError(f"not imported: {refusal.code} {refusal.detail}") from refusal
    out(f"{'imported' if imported.created else 'already imported'}: {imported.adapter_id} (candidate, never evaluated or activated here)")
    out(f"  {imported.adapter_dir}  bundle {imported.bundle_id}")
    return 0


# ------------------------------------------------------------------------------------------- the entry


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="training_cli", description="Governed training: adoption, bundle, job, import.")
    root.add_argument("--config", default=os.environ.get("SUZKA_CONFIG_PATH", "config.yaml"))
    root.add_argument("--training-root", default=DEFAULT_TRAINING_ROOT)
    commands = root.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-env")
    check.add_argument("--model-id")
    check.add_argument("--revision")
    cands = commands.add_parser("candidates")
    cands.add_argument("--limit", type=int, default=0, help="only the newest N")
    commands.add_parser("opportunity")
    show = commands.add_parser("show")
    show.add_argument("episode_id")
    template = commands.add_parser("adoption-template")
    template.add_argument("--out", required=True)
    template.add_argument("episode_ids", nargs="+")
    build = commands.add_parser("build-bundle")
    build.add_argument("--adopt", required=True)
    build.add_argument("--seed", type=int, required=True)
    build.add_argument("--revision", required=True, help="the pinned 40-hex revision of the base model")
    build.add_argument("--code-version", required=True, help="the git commit of this code (git rev-parse --short HEAD)")
    build.add_argument("--base-model", help="default: the configured primary model")
    build.add_argument("--steps", type=int, default=30)
    build.add_argument("--rank", type=int, default=16)
    build.add_argument("--lora-alpha", type=int, default=32)
    build.add_argument("--lora-dropout", type=float, default=0.05)
    build.add_argument("--learning-rate", type=float, default=2e-4)
    build.add_argument("--max-seq-len", type=int, default=2048)
    build.add_argument("--accumulation", type=int, default=8)
    request = commands.add_parser("request")
    request.add_argument("bundle_id")
    request.add_argument("--key", help="an idempotency key: the same key returns the same job")
    for name in ("run", "cancel"):
        runner_parser = commands.add_parser(name)
        runner_parser.add_argument("job_id")
        runner_parser.add_argument("--backend", choices=("qlora", "fixture"), default="qlora", help="fixture: a plumbing check that trains nothing")
        runner_parser.add_argument("--hf-home")
        runner_parser.add_argument("--cuda-visible-devices")
        runner_parser.add_argument("--grace", type=float, default=15.0)
    status = commands.add_parser("status")
    status.add_argument("job_id", nargs="?")
    imp = commands.add_parser("import")
    imp.add_argument("job_id")
    return root


def main(argv: Sequence[str] | None = None, *, memory_factory: Callable[[Settings], MemoryReader] = default_memory,
         settings_loader: Callable[[Path], Settings] = load_settings, out: Callable[[str], None] = print) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "check-env":
            out(json.dumps(check_environment(args.model_id, args.revision), sort_keys=True, indent=2))
            return 0
        if args.command == "adoption-template":
            return cmd_adoption_template(args, out)
        settings = settings_loader(Path(args.config))
        paths = _paths(args)
        if args.command == "build-bundle" and not _REVISION.fullmatch(args.revision):
            raise CliError("--revision must be the pinned 40-hex revision")
        if args.command == "opportunity":
            return cmd_opportunity(settings, paths, memory_factory(settings), out)
        if args.command in ("candidates", "show", "build-bundle"):
            memory = memory_factory(settings)
            if args.command == "candidates":
                return cmd_candidates(args, memory, out)
            if args.command == "show":
                return cmd_show(args, memory, out)
            return cmd_build_bundle(args, settings, paths, memory, out)
        if args.command == "request":
            return cmd_request(args, paths, out)
        if args.command == "run":
            return cmd_run(args, settings, paths, out)
        if args.command == "status":
            return cmd_status(args, paths, out)
        if args.command == "cancel":
            return cmd_cancel(args, settings, paths, out)
        return cmd_import(args, settings, paths, out)
    except CliError as error:
        print(f"training_cli: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
