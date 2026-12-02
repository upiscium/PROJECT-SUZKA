"""R21 (#525, unit 21c-1): the training worker, one process per Training Job.

    python -m suzka.learning.qlora_worker --bundle <bundle dir> --job-id <job id> --backend qlora

The job runner (21b) starts it with the job directory as the working directory.  It

1. verifies the bundle (``verify_bundle``: a bundle that fails never trains) and reads the settings from the
   bundle's manifest, so the job's base model, revision, seed and hyperparameters are the bundle's, nothing else;
2. trains a LoRA adapter for ``max_steps`` optimizer steps (bounded) with the chosen backend;
3. writes the adapter into ``./adapter/`` and, as its LAST act, ``./result.json`` (``training_result``).

``SIGTERM`` / ``SIGINT`` stop it between micro-steps without writing a result (the runner then records the job as
CANCELLED).  Exit codes: 0 done, 1 failed (an unexpected error: only the exception TYPE is printed, never record
text), 2 refused (bad bundle, no CUDA, missing libraries, not offline), 143 stopped by a signal.

Backends:

* ``qlora``: the real one.  4-bit NF4 with double quantization and bf16 compute, a LoRA adapter on all linear
  layers, gradient checkpointing, ``use_cache=False``, a paged 8-bit optimizer, batch 1 with gradient accumulation
  (#271 / #272's conservative initial values), the SAME model class and processor the serving provider uses
  (``AutoModelForImageTextToText`` / ``AutoProcessor``), the chat template for (user, assistant) pairs with the loss
  on the assistant tokens, and OFFLINE only (the base model must already be in the Hugging Face cache at the pinned
  revision).  It is exercised on a real GPU only by the lab run (21d): the tests cover everything around it.
  The example is ``prompt + answer`` where the prompt is the chat template WITH the generation prompt, exactly what the
  serving side feeds the model (Gemma 4's ends in an empty thought channel) and the answer is what the template adds
  after their shared prefix (the reply and its end-of-turn): ``split_example``.  Experiments on the real processor
  found that ``apply_chat_template`` returns ``list[list[int]]`` and that the generation prompt is NOT a prefix of the
  full conversation; both are handled and tested.
  Limits of the example (a design limit of the bundle, which holds only input and output): one user turn, no system
  prompt, no earlier turns, the reply as the template trims it.  The serving side also has system-prompt and
  multi-turn paths (``generate_chat`` / ``generate_messages``); an adapter trained here is a single-turn adapter.
  Rows whose reply the template would change (empty after trimming, a thought-channel tag) are refused
  (``ANSWER_ALTERED``) rather than trained on in a different form.
* ``fixture``: trains nothing and writes a tiny stand-in adapter, marked ``"backend": "fixture"`` in the result, which
  ``validate_result`` refuses unless the caller opts in.  It exists to test the runner, the result and the import.

Importing this module imports ``suzka.learning`` (and so torch) before ``signal`` handlers exist: a SIGTERM in that
window ends the process with -15, which the runner treats the same as 143 for a job whose cancel was requested.

No wall-clock enters the manifest or the bundle; the result's ``seconds`` is the job's own measure.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
from typing import Any, Final, Protocol

from suzka.learning.safetensors_header import write_minimal
from suzka.learning.training_bundle import BundleRefusal, read_rows, verify_bundle
from suzka.learning.training_result import DEFAULT_RANK, MAX_RESULT_BYTES, SCHEMA, canonical, describe_adapter

EXIT_OK: Final = 0
EXIT_FAILED: Final = 1
EXIT_REFUSED: Final = 2
EXIT_SIGNALLED: Final = 143
MAX_SEQ_DEFAULT: Final = 2048
ADAPTER_DIR: Final = "adapter"
RESULT_FILE: Final = "result.json"


class WorkerRefusal(Exception):
    """A closed reason the worker cannot start or continue (exit 2)."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class Stopped(Exception):
    """A stop signal arrived between steps."""


@dataclass(frozen=True, slots=True)
class TrainOutcome:
    steps_done: int
    first_loss: float
    last_loss: float
    validation_before: float | None
    validation_after: float | None
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None


class Backend(Protocol):
    name: str

    def train(
        self, manifest: Mapping[str, Any], train_rows: Sequence[Mapping[str, str]], validation_rows: Sequence[Mapping[str, str]],
        adapter_dir: Path, should_stop: Callable[[], bool],
    ) -> TrainOutcome: ...


# ------------------------------------------------------------------------------------------- fixture


class FixtureBackend:
    """Trains nothing: a deterministic stand-in so the runner, result and import can be tested without a GPU."""

    name = "fixture"

    def __init__(self, step_seconds: float = 0.0) -> None:
        self.step_seconds = step_seconds

    def train(
        self, manifest: Mapping[str, Any], train_rows: Sequence[Mapping[str, str]], validation_rows: Sequence[Mapping[str, str]],
        adapter_dir: Path, should_stop: Callable[[], bool],
    ) -> TrainOutcome:
        parameters = manifest["hyperparameters"]
        steps = int(parameters["max_steps"])
        losses: list[float] = []
        for step in range(steps):
            if should_stop():
                raise Stopped
            if self.step_seconds:
                time.sleep(self.step_seconds)
            losses.append(round(3.0 / (1.0 + step) + (manifest["seed"] % 7) / 100.0, 6))
        (adapter_dir / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "base_model_name_or_path": manifest["base_model"]["id"], "r": parameters.get("r", DEFAULT_RANK),
            "fixture": True,
        }), encoding="utf-8")
        rank = int(parameters.get("r", DEFAULT_RANK))
        prefix = "base_model.model.model.language_model.layers.0.self_attn.q_proj"
        zeros = lambda count: b"\x00" * (4 * count)  # noqa: E731 - F32 zeros
        write_minimal(adapter_dir / "adapter_model.safetensors", {  # a VALID file with LoRA-shaped tensors, no real weights
            f"{prefix}.lora_A.weight": ("F32", [rank, 8], zeros(rank * 8)),
            f"{prefix}.lora_B.weight": ("F32", [8, rank], zeros(8 * rank)),
        })
        return TrainOutcome(steps, losses[0], losses[-1], losses[0] + 0.5, losses[-1] + 0.5, None, None)


# ---------------------------------------------------------------------------------------- real QLoRA


def check_environment(model_id: str | None = None, revision: str | None = None) -> dict[str, Any]:
    """What a real job needs, reported without loading a model: library versions, CUDA, the HF cache and offline flag."""

    report: dict[str, Any] = {"offline": os.environ.get("HF_HUB_OFFLINE") == "1", "libraries": {}, "cuda": None, "hf_cache": None}
    for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "safetensors"):
        try:
            module = __import__(name)
            report["libraries"][name] = str(getattr(module, "__version__", "unknown"))
        except Exception as error:  # noqa: BLE001 - a broken install is a finding, not a crash
            report["libraries"][name] = f"missing ({type(error).__name__})"
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            report["cuda"] = {"device": torch.cuda.get_device_name(0), "free_bytes": int(free), "total_bytes": int(total)}
        else:
            report["cuda"] = {"device": None}
    except Exception as error:  # noqa: BLE001
        report["cuda"] = {"error": type(error).__name__}
    if model_id and revision:
        root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
        snapshot = root / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision
        report["hf_cache"] = {"snapshot_present": snapshot.is_dir()}
    return report


MAX_TEMPLATE_TAIL: Final = 16  # tokens a generation prompt may add after the shared prefix (Gemma 4: an empty thought channel)


def _ids(output: Any) -> list[int]:
    """The token ids of ONE conversation from ``apply_chat_template`` / a tokenizer: a ``list[int]``.

    A processor returns ``input_ids`` as ``list[list[int]]`` (a batch of one), a tokenizer may return a tensor or a
    flat list; anything that is not exactly one sequence is refused."""

    ids = output["input_ids"] if not isinstance(output, list) else output
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise WorkerRefusal("UNSUPPORTED_TEMPLATE")
        ids = ids[0]
    if not ids or not all(isinstance(item, int) for item in ids):
        raise WorkerRefusal("UNSUPPORTED_TEMPLATE")
    return [int(item) for item in ids]


def split_example(prompt_ids: Sequence[int], full_ids: Sequence[int]) -> tuple[list[int], list[int]]:
    """(the prompt part, the answer part) of one training example, matching what the SERVING side feeds the model.

    The serving side generates after ``prompt_ids`` (the chat template with the generation prompt); the answer
    tokens, and the end-of-turn that follows them, are what ``full_ids`` (the template with the assistant turn) holds
    AFTER the prefix it shares with ``prompt_ids``.  The example is ``prompt_ids + answer``: the prompt exactly as
    served (Gemma 4's generation prompt ends in an empty thought channel that the full conversation does not
    contain), then the answer.  Refused (``UNSUPPORTED_TEMPLATE``) if the two do not share a prefix, if the prompt
    adds more than ``MAX_TEMPLATE_TAIL`` tokens after it, or if there is no answer token."""

    common = 0
    for left, right in zip(prompt_ids, full_ids, strict=False):
        if left != right:
            break
        common += 1
    answer = list(full_ids[common:])
    if common == 0 or not answer or len(prompt_ids) - common > MAX_TEMPLATE_TAIL:
        raise WorkerRefusal("UNSUPPORTED_TEMPLATE")
    return list(prompt_ids), answer


def _check_answer_survived(processor: Any, output: str, answer: Sequence[int]) -> None:
    """The template trims the reply and strips a thought channel: refuse a row whose answer would be changed into
    something else (an empty reply would train on the end-of-turn alone; a reply with a thought-channel tag would
    train on what is left).  Compared without whitespace, so a tokenizer's spacing does not refuse a good row."""

    wanted = "".join(output.split())
    tokenizer = getattr(processor, "tokenizer", processor)
    got = "".join(tokenizer.decode(list(answer)).split())
    if not wanted or not got.startswith(wanted):
        raise WorkerRefusal("ANSWER_ALTERED")


def _encode(processor: Any, row: Mapping[str, str], max_len: int) -> dict[str, Any]:
    """Token ids and labels for one (input, output) pair: ``prompt + answer``, the loss on the answer tokens only."""

    import torch

    user = [{"role": "user", "content": [{"type": "text", "text": row["input"]}]}]
    both = [*user, {"role": "assistant", "content": [{"type": "text", "text": row["output"]}]}]
    if getattr(processor, "chat_template", None):
        prompt_ids = _ids(processor.apply_chat_template(
            user, add_generation_prompt=True, tokenize=True, return_dict=True, enable_thinking=False))
        full_ids = _ids(processor.apply_chat_template(both, tokenize=True, return_dict=True, enable_thinking=False))
    else:  # a plain checkpoint: the legacy completion format
        from suzka.learning.dream_dataset_generator import DreamDatasetRecord, format_training_text

        tokenizer = getattr(processor, "tokenizer", processor)
        prompt_ids = _ids(tokenizer(f"ユーザー: {row['input']}\n私: "))
        full_ids = _ids(tokenizer(format_training_text(DreamDatasetRecord(row["input"], row["output"]))))
    prompt, answer = split_example(prompt_ids, full_ids)
    _check_answer_survived(processor, row["output"], answer)
    if len(prompt) >= max_len:
        raise WorkerRefusal("ROW_TOO_LONG")  # not even one answer token fits: never an all-masked row
    ids = (prompt + answer)[:max_len]  # a long answer loses its tail (and the end-of-turn), never its start
    labels = [-100] * len(prompt) + ids[len(prompt):]
    return {
        "input_ids": torch.tensor([ids]), "labels": torch.tensor([labels]),
        "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
    }


def _batch(item: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value.to("cuda") for key, value in item.items()}


def _language_model_targets(model: Any) -> Any:
    """The LoRA targets: the language model's linear layers only (not a vision / audio tower, which a text-only
    training never reaches), or ``"all-linear"`` for a model with no ``language_model`` module."""

    names = [
        name for name, module in model.named_modules()
        if "language_model" in name and type(module).__name__ in ("Linear", "Linear4bit", "Linear8bitLt") and not name.endswith("lm_head")
    ]
    return names or "all-linear"


class QloraBackend:
    """The real backend.  Not exercised on a GPU by the tests (the lab run, 21d, does); see the module docstring."""

    name = "qlora"

    def train(
        self, manifest: Mapping[str, Any], train_rows: Sequence[Mapping[str, str]], validation_rows: Sequence[Mapping[str, str]],
        adapter_dir: Path, should_stop: Callable[[], bool],
    ) -> TrainOutcome:
        try:
            import torch
        except Exception as error:  # noqa: BLE001
            raise WorkerRefusal("ENVIRONMENT_MISSING") from error
        if not torch.cuda.is_available():
            raise WorkerRefusal("NO_CUDA")
        try:
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        except Exception as error:  # noqa: BLE001
            raise WorkerRefusal("ENVIRONMENT_MISSING") from error
        parameters = manifest["hyperparameters"]
        base, tokenizer_ref = manifest["base_model"], manifest["tokenizer"]
        max_steps = int(parameters["max_steps"])
        max_len = int(parameters.get("max_seq_len", MAX_SEQ_DEFAULT))
        accumulation = int(parameters.get("gradient_accumulation_steps", 8))
        if int(parameters.get("per_device_batch_size", 1)) != 1:
            raise WorkerRefusal("UNSUPPORTED_BATCH")  # one example per micro-step; the accumulation is the batch
        if not train_rows:
            raise WorkerRefusal("NO_TRAINING_ROWS")
        seed = int(manifest["seed"])
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
        processor = AutoProcessor.from_pretrained(tokenizer_ref["id"], revision=tokenizer_ref["revision"], local_files_only=True)
        examples = [_encode(processor, row, max_len) for row in train_rows]  # a row that cannot be encoded refuses BEFORE the model loads
        validation = [_encode(processor, row, max_len) for row in validation_rows]
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base_model = AutoModelForImageTextToText.from_pretrained(
            base["id"], revision=base["revision"], quantization_config=quantization, device_map={"": 0},
            dtype=torch.bfloat16, local_files_only=True,
        )
        base_model.config.use_cache = False
        # What ``prepare_model_for_kbit_training`` does, WITHOUT its cast of every bf16 parameter to fp32 (a ~1B-parameter
        # tied embedding and the vision / audio towers would cost gigabytes): checkpointing, input grads, bf16 autocast.
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()
        model: Any = get_peft_model(base_model, LoraConfig(
            r=int(parameters.get("r", DEFAULT_RANK)), lora_alpha=int(parameters.get("lora_alpha", 32)),
            lora_dropout=float(parameters.get("lora_dropout", 0.05)), target_modules=_language_model_targets(base_model),
            bias="none", task_type="CAUSAL_LM",
        ))
        trainable = [p for p in model.parameters() if p.requires_grad]
        try:
            import bitsandbytes as bnb

            optimizer: Any = bnb.optim.PagedAdamW8bit(trainable, lr=float(parameters.get("learning_rate", 2e-4)))
        except Exception as error:  # noqa: BLE001
            raise WorkerRefusal("ENVIRONMENT_MISSING") from error

        def forward_loss(item: Mapping[str, Any]) -> Any:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**_batch(item)).loss
            if not bool(torch.isfinite(loss)):
                raise WorkerRefusal("NON_FINITE_LOSS")  # never step on NaN: the weights would be lost hours before the end
            return loss

        def mean_loss(items: Sequence[Mapping[str, Any]]) -> float:
            model.eval()
            total = 0.0
            with torch.no_grad():
                for item in items:
                    if should_stop():
                        raise Stopped
                    total += float(forward_loss(item))
            model.train()
            return total / max(1, len(items))

        before = mean_loss(validation) if validation else None
        model.train()
        order = list(range(len(examples)))
        random.shuffle(order)
        cursor = 0
        first = last = 0.0
        for step in range(max_steps):
            step_loss = 0.0
            for _ in range(accumulation):
                if should_stop():
                    raise Stopped
                loss = forward_loss(examples[order[cursor % len(order)]]) / accumulation
                cursor += 1
                loss.backward()
                step_loss += float(loss)
            try:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            except RuntimeError as error:  # a non-finite gradient: never step on it
                raise WorkerRefusal("NON_FINITE_LOSS") from error
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if step == 0:
                first = step_loss
            last = step_loss
        after = mean_loss(validation) if validation else None
        model.save_pretrained(str(adapter_dir))
        return TrainOutcome(
            max_steps, first, last, before, after, int(torch.cuda.max_memory_allocated()), int(torch.cuda.max_memory_reserved()),
        )


# ------------------------------------------------------------------------------------------------ run


def _write_result(directory: Path, payload: dict[str, Any]) -> None:
    data = canonical(payload) + b"\n"
    if len(data) > MAX_RESULT_BYTES:
        raise WorkerRefusal("RESULT_TOO_LARGE")
    temporary = directory / ".result.tmp"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.rename(temporary, directory / RESULT_FILE)  # the result appears whole or not at all, and last


def run(argv: Sequence[str] | None = None, *, backends: Mapping[str, Backend] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qlora_worker", description="One bounded LoRA training run for one Training Job.")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--job-id")
    parser.add_argument("--backend", choices=("qlora", "fixture"), default="qlora")
    parser.add_argument("--fixture-step-seconds", type=float, default=0.0)
    parser.add_argument("--check-environment", action="store_true", help="print the environment report as JSON and exit")
    parser.add_argument("--model-id")
    parser.add_argument("--revision")
    args = parser.parse_args(argv)
    if args.check_environment:
        print(json.dumps(check_environment(args.model_id, args.revision), sort_keys=True))
        return EXIT_OK
    if args.bundle is None or args.job_id is None:
        parser.error("--bundle and --job-id are required")
    stop = {"flag": False}

    def request_stop(_signum: int, _frame: Any) -> None:
        stop["flag"] = True

    previous_handlers = {number: signal.signal(number, request_stop) for number in (signal.SIGTERM, signal.SIGINT)}
    started = time.monotonic()
    try:
        try:
            manifest = verify_bundle(args.bundle)
        except BundleRefusal as refusal:
            raise WorkerRefusal("BUNDLE_INVALID") from refusal
        if args.backend == "qlora" and os.environ.get("HF_HUB_OFFLINE") != "1":
            raise WorkerRefusal("NOT_OFFLINE")  # a training job never reaches the network
        backend = (backends or {"qlora": QloraBackend(), "fixture": FixtureBackend(args.fixture_step_seconds)})[args.backend]
        train_rows, validation_rows = read_rows(args.bundle, "train"), read_rows(args.bundle, "validation")
        directory = Path.cwd()
        adapter_dir = directory / ADAPTER_DIR
        adapter_dir.mkdir(mode=0o700)
        outcome = backend.train(manifest, train_rows, validation_rows, adapter_dir, lambda: stop["flag"])
        files = describe_adapter(adapter_dir)
        _write_result(directory, {
            "schema": SCHEMA, "backend": backend.name, "job_id": args.job_id, "bundle_id": manifest["bundle_id"],
            "base_model": manifest["base_model"], "seed": manifest["seed"], "hyperparameters": manifest["hyperparameters"],
            "steps_done": outcome.steps_done, "losses": {"first": outcome.first_loss, "last": outcome.last_loss},
            "validation": {"before": outcome.validation_before, "after": outcome.validation_after, "rows": len(validation_rows)},
            "resources": {
                "peak_allocated_bytes": outcome.peak_allocated_bytes, "peak_reserved_bytes": outcome.peak_reserved_bytes,
                "seconds": round(time.monotonic() - started, 3),
            },
            "adapter": {"files": files, "total_bytes": sum(item["bytes"] for item in files.values())},
        })
        return EXIT_OK
    except Stopped:
        return EXIT_SIGNALLED
    except WorkerRefusal as refusal:
        print(f"qlora_worker: refused: {refusal.code}", file=sys.stderr)
        return EXIT_REFUSED
    except BaseException as error:  # noqa: BLE001 - only the TYPE is printed: a traceback could quote record text
        print(f"qlora_worker: failed: {type(error).__name__}", file=sys.stderr)
        return EXIT_FAILED
    finally:  # an in-process caller (a test) gets its own handlers back
        for number, handler in previous_handlers.items():
            signal.signal(number, handler)


if __name__ == "__main__":
    sys.exit(run())
