"""R22 (#532, unit 22c): the Human's command line for the adapter lifecycle.

    python -m suzka.learning.adapter_cli [--config PATH] COMMAND ...

Run on the host in the directory that holds ``.suzka``, with the SUZKA server STOPPED (the registry is a file the server
also writes).  The steps that move an adapter forward re-verify their evidence (lineage, the evaluation record) and
refuse on anything missing or changed; none of them is reachable through the API or by the model (D9).

* ``list`` / ``show ADAPTER``: ids, states, digests, who approved: never adapter or training text.
* ``attach-lineage ADAPTER``: record the origin of a pre-R22 candidate from its provenance (checked first).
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

from suzka.config import Settings, load_settings
from suzka.learning.adapter_lineage import LineageRefusal, attach_lineage_from_disk
from suzka.learning.adapter_promotion import APPROVER_PREFIX, AdapterPromotion, PromotionRefusal
from suzka.learning.adapter_registry import AdapterEntry, AdapterRegistry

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
    for name in ("approve", "activate"):
        commands.add_parser(name).add_argument("adapter_id")
    rollback = commands.add_parser("rollback")
    rollback.add_argument("adapter_id")
    rollback.add_argument("--reason", required=True)
    for sub in commands.choices.values():
        if sub.prog.split()[-1] in ("accept-evaluation", "approve", "activate"):
            sub.add_argument("--revision", required=True, help="the pinned 40-hex revision of the serving base model")
    return root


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
         confirm: Callable[[str], bool] = _confirm) -> int:
    args = parser().parse_args(argv)
    try:
        settings = settings_loader(Path(args.config))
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
    except (CliError, PromotionRefusal, LineageRefusal, OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"adapter_cli: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
