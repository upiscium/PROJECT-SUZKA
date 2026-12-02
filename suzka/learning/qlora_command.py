"""R21 (#525, unit 21c-1): the command the job runner starts for a training job.

``training_command(...)`` returns a ``CommandFor`` (see ``training_job_runner``): argv is
``python -m suzka.learning.qlora_worker --bundle <dir> --job-id <id> --backend <name>`` with NO shell, and the child's
whole environment is built here from a short allow-list, so the worker never inherits the API's secrets, tokens or
proxies; ``HOME`` and the Triton cache point into the job's own private directory.  The Hugging Face cache is explicit and OFFLINE is forced (a training job never reaches the network).
"""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
import sys
from typing import Final

from suzka.learning.training_job_runner import CommandFor, JobCommand
from suzka.learning.training_job_store import TrainingJob

# What the child may inherit from the parent's environment (library path for CUDA, the process's own PATH).
INHERITED: Final = ("PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL")
FIXED: Final = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONUNBUFFERED": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


def training_environment(
    repo_root: Path, hf_home: Path, parent: Mapping[str, str] | None = None, extra: Mapping[str, str] | None = None,
    job_dir: Path | None = None,
) -> dict[str, str]:
    """The child's whole environment: the allow-listed inherited names, the fixed offline settings, the explicit
    cache and import path, then ``extra`` (e.g. ``CUDA_VISIBLE_DEVICES``).  Nothing else of the parent's is passed."""

    parent = os.environ if parent is None else parent
    environment = {name: parent[name] for name in INHERITED if name in parent}
    environment.update(FIXED)
    environment["HF_HOME"] = str(hf_home)
    environment["PYTHONPATH"] = str(repo_root)
    if job_dir is not None:  # libraries that write caches (triton, matplotlib, ...) write them inside the job's own private directory
        environment["HOME"] = str(job_dir)
        environment["TRITON_CACHE_DIR"] = str(job_dir / "triton")
    environment.update(extra or {})
    return environment


def training_command(
    repo_root: Path, hf_home: Path, *, backend: str = "qlora", python: str | None = None, fixture_step_seconds: float = 0.0,
    parent_environment: Mapping[str, str] | None = None, extra_environment: Mapping[str, str] | None = None,
) -> CommandFor:
    if backend not in ("qlora", "fixture"):
        raise ValueError("backend must be qlora or fixture")
    interpreter = python or sys.executable

    def command_for(job: TrainingJob, bundle_dir: Path, job_dir: Path) -> JobCommand:
        argv = [interpreter, "-m", "suzka.learning.qlora_worker", "--bundle", str(bundle_dir), "--job-id", job.job_id, "--backend", backend]
        if backend == "fixture" and fixture_step_seconds:
            argv += ["--fixture-step-seconds", str(fixture_step_seconds)]
        return JobCommand(argv, training_environment(repo_root, hf_home, parent_environment, extra_environment, job_dir))

    return command_for


__all__ = ["FIXED", "INHERITED", "training_command", "training_environment"]
