"""R21c-1 (#525): the training worker, its command and the runner + worker + result path end to end.

The fixture backend trains nothing (no model, no GPU); the real QLoRA backend is only checked to REFUSE safely where
it cannot run.  Real child processes are used for the end-to-end tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

import pytest

from suzka.learning import qlora_worker as worker
from suzka.learning.qlora_command import FIXED, training_command, training_environment
from suzka.learning.training_bundle import BundleSpec, build_bundle, verify_bundle, write_bundle
from suzka.learning.training_governance import Adoption, CandidateRecord, govern
from suzka.learning.training_job_runner import JobRunner
from suzka.learning.training_job_store import JobState, JobStore, Requester
from suzka.learning.training_result import ResultRefusal, validate_result

REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
ROOT = Path(__file__).resolve().parents[1]
WAIT = 90.0


def make_bundle(root: Path, steps: int = 6) -> tuple[Path, dict[str, Any]]:
    candidates = [CandidateRecord(f"episode-{i:03d}", "context-0", f"{i}番目の入力です。", f"{i}番目の応答です。", {}) for i in range(10)]
    split, not_adopted = govern(candidates, [Adoption(c.episode_id, "Human adopted") for c in candidates], seed=3)
    spec = BundleSpec("google/gemma-4-12B-it", REVISION, 3, {"r": 16, "lora_alpha": 32, "max_steps": steps}, "6ae06ad")
    directory, _ = write_bundle(root, build_bundle(split, spec, not_adopted=not_adopted))
    return directory, verify_bundle(directory)


def in_directory(path: Path, action: Any) -> Any:
    previous = os.getcwd()
    os.chdir(path)
    try:
        return action()
    finally:
        os.chdir(previous)


def run_worker(cwd: Path, *argv: str, **kwargs: Any) -> int:
    return int(in_directory(cwd, lambda: worker.run(list(argv), **kwargs)))


# ------------------------------------------------------------------------------- in-process worker


def test_the_fixture_worker_writes_an_adapter_and_a_result_that_validates_only_with_the_opt_in(tmp_path: Path) -> None:
    bundle, manifest = make_bundle(tmp_path / "bundles")
    job = tmp_path / "job"
    job.mkdir()
    assert run_worker(job, "--bundle", str(bundle), "--job-id", "job-" + "7" * 32, "--backend", "fixture") == 0
    assert sorted(p.name for p in job.iterdir()) == ["adapter", "result.json"]  # the result is the last file, no temp left
    assert (job / "result.json").stat().st_mode & 0o777 == 0o600 and (job / "adapter").stat().st_mode & 0o777 == 0o700
    with pytest.raises(ResultRefusal) as caught:
        validate_result(job / "result.json", job / "adapter", job_id="job-" + "7" * 32, bundle_manifest=manifest)
    assert caught.value.code == "FIXTURE_REFUSED"  # a mocked job is never taken for a real one
    result = validate_result(job / "result.json", job / "adapter", job_id="job-" + "7" * 32, bundle_manifest=manifest, allow_fixture=True)
    assert result.steps_done == 6 and result.backend == "fixture"
    assert result.first_loss > result.last_loss and result.peak_allocated_bytes is None


def test_the_worker_takes_everything_from_the_bundle_manifest(tmp_path: Path) -> None:
    bundle, manifest = make_bundle(tmp_path / "bundles", steps=4)
    job = tmp_path / "job"
    job.mkdir()
    run_worker(job, "--bundle", str(bundle), "--job-id", "job-" + "7" * 32, "--backend", "fixture")
    data = json.loads((job / "result.json").read_text())
    assert data["base_model"] == manifest["base_model"] and data["seed"] == manifest["seed"]
    assert data["hyperparameters"] == manifest["hyperparameters"] and data["bundle_id"] == manifest["bundle_id"]
    assert data["validation"]["rows"] == manifest["counts"]["validation"]


def test_a_bundle_that_does_not_verify_is_refused_before_anything_is_written(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bundle, _ = make_bundle(tmp_path / "bundles")
    train = bundle / "train.jsonl"
    os.chmod(train, 0o600)
    train.write_bytes(train.read_bytes() + b"x\n")
    job = tmp_path / "job"
    job.mkdir()
    assert run_worker(job, "--bundle", str(bundle), "--job-id", "job-" + "7" * 32, "--backend", "fixture") == 2
    assert list(job.iterdir()) == [] and "BUNDLE_INVALID" in capsys.readouterr().err
    assert run_worker(job, "--bundle", str(tmp_path / "nowhere"), "--job-id", "job-" + "7" * 32, "--backend", "fixture") == 2


def test_the_real_backend_refuses_to_run_online(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bundle, _ = make_bundle(tmp_path / "bundles")
    job = tmp_path / "job"
    job.mkdir()
    previous = os.environ.pop("HF_HUB_OFFLINE", None)
    try:
        assert run_worker(job, "--bundle", str(bundle), "--job-id", "job-" + "7" * 32, "--backend", "qlora") == 2
    finally:
        if previous is not None:
            os.environ["HF_HUB_OFFLINE"] = previous
    assert "NOT_OFFLINE" in capsys.readouterr().err and list(job.iterdir()) == []


def test_a_stop_signal_ends_the_worker_without_a_result(tmp_path: Path) -> None:
    bundle, _ = make_bundle(tmp_path / "bundles")
    job = tmp_path / "job"
    job.mkdir()

    class Stopping:
        name = "fixture"

        def train(self, manifest: Any, train_rows: Any, validation_rows: Any, adapter_dir: Path, should_stop: Any) -> Any:
            raise worker.Stopped

    assert run_worker(job, "--bundle", str(bundle), "--job-id", "job-" + "7" * 32, "--backend", "fixture", backends={"fixture": Stopping()}) == 143
    assert not (job / "result.json").exists()


def test_an_unexpected_error_prints_only_its_type_never_record_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bundle, _ = make_bundle(tmp_path / "bundles")
    job = tmp_path / "job"
    job.mkdir()

    class Leaky:
        name = "fixture"

        def train(self, manifest: Any, train_rows: Any, validation_rows: Any, adapter_dir: Path, should_stop: Any) -> Any:
            raise ValueError("SECRET text: " + train_rows[0]["input"])

    assert run_worker(job, "--bundle", str(bundle), "--job-id", "job-" + "7" * 32, "--backend", "fixture", backends={"fixture": Leaky()}) == 1
    err = capsys.readouterr().err
    assert "ValueError" in err and "SECRET" not in err and "番目" not in err
    assert not (job / "result.json").exists()


def test_the_environment_report_has_no_model_and_names_what_a_real_job_needs(capsys: pytest.CaptureFixture[str]) -> None:
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before torch.cuda is first touched: no CUDA context on a shared GPU
    try:
        assert worker.run(["--check-environment", "--model-id", "google/gemma-4-12B-it", "--revision", REVISION]) == 0
        report = json.loads(capsys.readouterr().out)
        assert worker.run(["--check-environment"]) == 0
        bare = json.loads(capsys.readouterr().out)
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous
    assert set(report) == {"offline", "libraries", "cuda", "hf_cache"} and report["cuda"] == {"device": None}
    assert isinstance(report["libraries"]["torch"], str) and not report["libraries"]["torch"].startswith("missing")
    assert isinstance(report["hf_cache"]["snapshot_present"], bool) and bare["hf_cache"] is None


# ------------------------------------------------------------------------------------ the command


def test_the_command_has_no_shell_and_only_an_allow_listed_environment(tmp_path: Path) -> None:
    secrets = {"PATH": "/bin", "LD_LIBRARY_PATH": "/lib", "ANTHROPIC_API_KEY": "x", "GITHUB_TOKEN": "y", "HTTPS_PROXY": "z", "HOME": "/home/u"}
    build = training_command(ROOT, tmp_path / "hf", backend="fixture", python="/usr/bin/python3", parent_environment=secrets,
                             extra_environment={"CUDA_VISIBLE_DEVICES": ""})
    from suzka.learning.training_job_store import TrainingJob

    job = TrainingJob("job-" + "1" * 32, "bundle-" + "a" * 32, Requester.HUMAN, JobState.QUEUED, "t", "t", "REQUESTED", None, None, None, None, None, None)
    command = build(job, tmp_path / "b" / job.bundle_id, tmp_path / "jobs" / job.job_id)
    assert list(command.argv)[:3] == ["/usr/bin/python3", "-m", "suzka.learning.qlora_worker"]
    assert "--backend" in command.argv and "fixture" in command.argv and all(isinstance(a, str) for a in command.argv)
    environment = dict(command.env)
    assert set(environment) == {"PATH", "LD_LIBRARY_PATH", *FIXED, "HF_HOME", "PYTHONPATH", "CUDA_VISIBLE_DEVICES", "HOME", "TRITON_CACHE_DIR"}
    assert environment["HF_HUB_OFFLINE"] == "1" and environment["TRANSFORMERS_OFFLINE"] == "1" and environment["HF_HOME"] == str(tmp_path / "hf")
    assert not any(secret in environment for secret in ("ANTHROPIC_API_KEY", "GITHUB_TOKEN", "HTTPS_PROXY"))
    assert environment["HOME"] == str(tmp_path / "jobs" / job.job_id) != "/home/u"  # the parent's HOME is not inherited
    assert environment["TRITON_CACHE_DIR"] == str(tmp_path / "jobs" / job.job_id / "triton")
    assert training_environment(ROOT, tmp_path)["PYTHONPATH"] == str(ROOT)
    with pytest.raises(ValueError):
        training_command(ROOT, tmp_path, backend="magic")


# ----------------------------------------------------------- the runner + the worker, end to end


class Lab:
    def __init__(self, tmp_path: Path, *, steps: int = 6, backend: str = "fixture", step_seconds: float = 0.0) -> None:
        self.tmp = tmp_path
        self.bundle_dir, self.manifest = make_bundle(tmp_path / "bundles", steps)
        self.store = JobStore(tmp_path / "training" / "jobs.sqlite3")
        command = training_command(ROOT, tmp_path / "hf", backend=backend, fixture_step_seconds=step_seconds,
                                   extra_environment={"CUDA_VISIBLE_DEVICES": ""})
        self.runner = JobRunner(self.store, tmp_path / "jobs", tmp_path / "bundles", command, grace_s=5.0)

    def job(self) -> str:
        return self.store.request(self.manifest["bundle_id"], Requester.HUMAN).job_id


def test_a_fixture_job_runs_through_the_runner_and_its_result_validates(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    job_id = lab.job()
    assert lab.runner.start(job_id).state is JobState.RUNNING
    done = lab.runner.wait(job_id, WAIT)
    assert done.state is JobState.COMPLETED and done.exit_code == 0 and done.result_sha256 is not None
    directory = tmp_path / "jobs" / job_id
    result = validate_result(directory / "result.json", directory / "adapter", job_id=job_id, bundle_manifest=lab.manifest, allow_fixture=True)
    assert result.sha256 == done.result_sha256  # the digest the runner recorded is the digest of the file that validates


def test_cancelling_a_fixture_job_mid_training_leaves_no_result(tmp_path: Path) -> None:
    lab = Lab(tmp_path, steps=200, step_seconds=0.2)
    job_id = lab.job()
    lab.runner.start(job_id)
    directory = tmp_path / "jobs" / job_id
    deadline = time.monotonic() + WAIT
    while not (directory / "adapter").exists():
        assert time.monotonic() < deadline
        time.sleep(0.05)
    cancelled = lab.runner.cancel(job_id)
    assert cancelled.state is JobState.CANCELLED
    assert not (directory / "result.json").exists()  # a stopped job never writes a result
    assert lab.runner.threads_alive() == ()


def test_the_real_backend_degrades_safely_where_it_cannot_run(tmp_path: Path) -> None:
    lab = Lab(tmp_path, backend="qlora")  # CUDA_VISIBLE_DEVICES is empty: no GPU is touched, anywhere
    job_id = lab.job()
    lab.runner.start(job_id)
    done = lab.runner.wait(job_id, WAIT)
    assert done.state is JobState.FAILED and done.reason == "EXIT_NONZERO" and done.exit_code == 2  # refused, not crashed
    assert not (tmp_path / "jobs" / job_id / "result.json").exists()
    assert "refused" in (tmp_path / "jobs" / job_id / "stderr.log").read_text()



# --------------------------------------------------------------- review follow-up (PR #529): the encoding


class FakeProcessor:
    """Behaves like Gemma 4's processor in the two ways that broke the first version, found on the real one: it
    returns ``input_ids`` as ``list[list[int]]``, and its generation prompt is NOT a prefix of the full conversation
    (it ends in an empty thought channel, tokens 90-93, that the conversation does not contain)."""

    chat_template = "yes"

    class tokenizer:  # noqa: N801 - a namespace, like the real processor's attribute
        @staticmethod
        def decode(ids: list[int]) -> str:
            return "".join({11: "<turn|>", 13: "\n"}.get(i, chr(i)) for i in ids)

    def apply_chat_template(self, messages: list[dict[str, Any]], add_generation_prompt: bool = False, tokenize: bool = True,
                            return_dict: bool = True, enable_thinking: bool | None = None, **_kw: Any) -> dict[str, Any]:
        assert tokenize and return_dict and enable_thinking is False  # the serving side's setting
        text = lambda message: [ord(c) for c in message["content"][0]["text"]]  # noqa: E731
        ids = [1, 10, *text(messages[0]), 11, 12]
        if add_generation_prompt:
            return {"input_ids": [[*ids, 90, 91, 92, 93]]}
        return {"input_ids": [[*ids, *text(messages[1]), 11, 13]]}


def test_the_example_is_the_served_prompt_plus_the_answer_with_the_loss_on_the_answer_only() -> None:
    row = {"input": "ab", "output": "xyz"}
    example = worker._encode(FakeProcessor(), row, 2048)  # noqa: SLF001
    ids, labels = example["input_ids"][0].tolist(), example["labels"][0].tolist()
    assert example["input_ids"].shape == example["labels"].shape == example["attention_mask"].shape == (1, 15)  # 10 prompt tokens + 5 answer tokens
    prompt = [1, 10, 97, 98, 11, 12, 90, 91, 92, 93]  # exactly what the serving side generates after, thought channel included
    assert ids[: len(prompt)] == prompt and labels[: len(prompt)] == [-100] * len(prompt)
    assert labels[len(prompt):] == ids[len(prompt):]  # the answer part is trained on as it is
    assert [i for i, label in zip(ids, labels, strict=True) if label != -100] == [120, 121, 122, 11, 13]  # answer + end of turn


def test_a_short_answer_is_never_all_masked_and_a_prompt_that_fills_the_window_is_refused() -> None:
    example = worker._encode(FakeProcessor(), {"input": "a", "output": "b"}, 2048)  # noqa: SLF001
    assert any(label != -100 for label in example["labels"][0].tolist())
    with pytest.raises(worker.WorkerRefusal) as caught:
        worker._encode(FakeProcessor(), {"input": "a" * 50, "output": "b"}, 20)  # noqa: SLF001
    assert caught.value.code == "ROW_TOO_LONG"
    cut = worker._encode(FakeProcessor(), {"input": "a", "output": "b" * 50}, 14)  # noqa: SLF001 - a long answer loses its TAIL
    assert cut["input_ids"].shape == (1, 14) and cut["input_ids"][0].tolist()[:10] == [1, 10, 97, 11, 12, 90, 91, 92, 93, 98]  # 9 prompt + 5 answer tokens
    labels = cut["labels"][0].tolist()
    assert labels[:9] == [-100] * 9 and labels[9:] == [98] * 5  # the loss is on the answer's START only: the end-of-turn was cut off


def test_split_example_and_ids_refuse_what_they_cannot_serve_faithfully() -> None:
    assert worker.split_example([1, 2, 3], [1, 2, 3, 7, 8]) == ([1, 2, 3], [7, 8])  # a prompt that IS a prefix
    assert worker.split_example([1, 2, 3, 90, 91], [1, 2, 3, 7, 8]) == ([1, 2, 3, 90, 91], [7, 8])
    for prompt, full in (([1, 2], [9, 9, 9]), ([1, 2, 3], [1, 2, 3]), ([1, 2, *range(50, 80)], [1, 2, 7])):
        with pytest.raises(worker.WorkerRefusal) as caught:
            worker.split_example(prompt, full)
        assert caught.value.code == "UNSUPPORTED_TEMPLATE", (prompt, full)

    class Tensorish:
        def tolist(self) -> list[int]:
            return [5, 6]

    assert worker._ids({"input_ids": [[1, 2, 3]]}) == [1, 2, 3] and worker._ids({"input_ids": Tensorish()}) == [5, 6]  # noqa: SLF001
    assert worker._ids([4, 5]) == [4, 5]  # noqa: SLF001
    for bad in ({"input_ids": [[1], [2]]}, {"input_ids": []}, {"input_ids": [["a"]]}, {"input_ids": [[]]}):
        with pytest.raises(worker.WorkerRefusal):
            worker._ids(bad)  # noqa: SLF001


def test_a_plain_checkpoint_without_a_chat_template_uses_the_completion_format() -> None:
    class Tokenizer:
        def __call__(self, text: str) -> dict[str, list[int]]:
            return {"input_ids": [ord(c) for c in text]}

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(i) for i in ids)

    class Plain:
        tokenizer = Tokenizer()

    example = worker._encode(Plain(), {"input": "ab", "output": "xy"}, 2048)  # noqa: SLF001
    ids, labels = example["input_ids"][0].tolist(), example["labels"][0].tolist()
    trained = [i for i, label in zip(ids, labels, strict=True) if label != -100]
    assert "".join(chr(i) for i in trained) == "xy<eos>"  # exactly the answer and the end marker, never the prompt
    assert "".join(chr(i) for i in ids[: len(ids) - len(trained)]) == "ユーザー: ab\n私: "


def test_the_lora_targets_are_the_language_models_linear_layers_only() -> None:
    def named(kind: str) -> Any:
        return type(kind, (), {})()

    class Model:
        def named_modules(self) -> list[tuple[str, Any]]:
            return [
                ("model.language_model.layers.0.self_attn.q_proj", named("Linear4bit")),
                ("model.language_model.layers.0.mlp.down_proj", named("Linear4bit")),
                ("model.language_model.layers.0.input_layernorm", named("RMSNorm")),
                ("model.vision_tower.encoder.0.proj", named("Linear")),
                ("model.audio_tower.proj", named("Linear")),
                ("model.language_model.lm_head", named("Linear")),
            ]

    assert worker._language_model_targets(Model()) == [  # noqa: SLF001
        "model.language_model.layers.0.self_attn.q_proj", "model.language_model.layers.0.mlp.down_proj",
    ]

    class TextOnly:
        def named_modules(self) -> list[tuple[str, Any]]:
            return [("model.layers.0.q_proj", named("Linear"))]

    assert worker._language_model_targets(TextOnly()) == "all-linear"  # noqa: SLF001


def test_the_real_gemma_processor_gives_consistent_shapes_and_the_served_prompt_where_it_is_cached() -> None:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if not (root / "models--google--gemma-4-12B-it" / "snapshots" / REVISION).is_dir():
        pytest.skip("the Gemma 4 snapshot is not in the Hugging Face cache (the lab host has it)")
    try:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained("google/gemma-4-12B-it", revision=REVISION, local_files_only=True)
    except Exception:  # noqa: BLE001 - not loadable here: not this test's business
        pytest.skip("the processor cannot be loaded here")
    example = worker._encode(processor, {"input": "こんにちは。", "output": "はい。"}, 2048)  # noqa: SLF001
    assert example["input_ids"].shape == example["labels"].shape and example["input_ids"].shape[0] == 1
    served = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": "こんにちは。"}]}],
        add_generation_prompt=True, tokenize=True, return_dict=True, enable_thinking=False,
    )["input_ids"][0]
    masked = int((example["labels"][0] == -100).sum())
    assert example["input_ids"][0].tolist()[:masked] == list(served) and masked < example["input_ids"].shape[1]
    tokenizer = processor.tokenizer
    for answer in ("はい。", "よかったですね🎉✨", "朝の光\n川のほとり"):  # multi-byte, emoji, multi-line
        item = worker._encode(processor, {"input": "こんにちは。", "output": answer}, 2048)  # noqa: SLF001
        ids, labels = item["input_ids"][0].tolist(), item["labels"][0].tolist()
        assert ids[: len(served)] == list(served) and labels[: len(served)] == [-100] * len(served)
        assert tokenizer.decode([i for i, label in zip(ids, labels, strict=True) if label != -100]) == answer + "<turn|>\n"
    short = worker._encode(processor, {"input": "あ" * 20, "output": "い" * 400}, 60)  # noqa: SLF001
    assert short["input_ids"].shape == (1, 60) and int((short["labels"][0] != -100).sum()) > 0  # the answer loses its tail
    with pytest.raises(worker.WorkerRefusal) as caught:
        worker._encode(processor, {"input": "x", "output": "   "}, 2048)  # noqa: SLF001
    assert caught.value.code == "ANSWER_ALTERED"
    with pytest.raises(worker.WorkerRefusal):
        worker._encode(processor, {"input": "x", "output": "<|channel>thought\nsecret<channel|>visible"}, 2048)  # noqa: SLF001


def test_a_reply_the_template_would_change_is_refused_not_trained_in_another_form() -> None:
    for output in ("   ", "", "\n\n"):  # empty after the template's trim: the end-of-turn alone would be the "answer"
        with pytest.raises(worker.WorkerRefusal) as caught:
            worker._encode(FakeProcessor(), {"input": "a", "output": output}, 2048)  # noqa: SLF001
        assert caught.value.code in ("ANSWER_ALTERED", "UNSUPPORTED_TEMPLATE"), output

    class Stripping(FakeProcessor):
        def apply_chat_template(self, messages: list[dict[str, Any]], add_generation_prompt: bool = False, **kw: Any) -> dict[str, Any]:
            if add_generation_prompt:
                return super().apply_chat_template(messages, add_generation_prompt=True, **kw)
            kept = {"role": "assistant", "content": [{"type": "text", "text": messages[1]["content"][0]["text"].split("<channel|>")[-1]}]}
            return super().apply_chat_template([messages[0], kept], **kw)  # a thought channel is stripped by the template

    with pytest.raises(worker.WorkerRefusal) as caught:
        worker._encode(Stripping(), {"input": "a", "output": "<|channel>thought secret<channel|>visible"}, 2048)  # noqa: SLF001
    assert caught.value.code == "ANSWER_ALTERED"
    worker._encode(Stripping(), {"input": "a", "output": "  spaced  reply "}, 2048)  # noqa: SLF001 - whitespace alone is fine
