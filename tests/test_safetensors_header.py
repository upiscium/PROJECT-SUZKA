"""R21c-2 (#525): the dependency-free safetensors header reader and the LoRA checks.  Files under tmp_path only."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any

import pytest

from suzka.learning import safetensors_header as sh
from suzka.learning.safetensors_header import WeightsRefusal, check_lora, read_header, write_minimal

PREFIX = "base_model.model.model.language_model.layers.0.self_attn.q_proj"


def lora(rank: int = 16, prefix: str = PREFIX) -> dict[str, Any]:
    return {
        f"{prefix}.lora_A.weight": ("F32", [rank, 8], b"\x00" * 4 * rank * 8),
        f"{prefix}.lora_B.weight": ("F32", [8, rank], b"\x00" * 4 * 8 * rank),
    }


def raw_file(path: Path, header: Any, body: bytes = b"") -> Path:
    encoded = header if isinstance(header, bytes) else json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + body)
    return path


def code_of(function: Any, *args: Any, **kwargs: Any) -> str:
    with pytest.raises(WeightsRefusal) as caught:
        function(*args, **kwargs)
    return caught.value.code


def test_a_valid_file_is_read_and_a_lora_of_the_right_rank_passes(tmp_path: Path) -> None:
    path = tmp_path / "w.safetensors"
    write_minimal(path, lora())
    table = read_header(path)
    assert set(table) == set(lora()) and table[f"{PREFIX}.lora_A.weight"]["shape"] == [16, 8]
    assert check_lora(table, 16) == 1


def test_a_file_written_by_the_real_library_is_read_too(tmp_path: Path) -> None:
    try:
        import torch
        from safetensors.torch import save_file
    except Exception:  # noqa: BLE001
        pytest.skip("safetensors / torch are not installed here")
    path = tmp_path / "real.safetensors"
    save_file({
        f"{PREFIX}.lora_A.weight": torch.zeros(16, 8, dtype=torch.bfloat16),
        f"{PREFIX}.lora_B.weight": torch.zeros(8, 16, dtype=torch.float32),
    }, str(path), metadata={"format": "pt"})
    table = read_header(path)  # a genuine file: metadata, bf16 and f32, the library's own offsets
    assert {meta["dtype"] for meta in table.values()} == {"BF16", "F32"} and check_lora(table, 16) == 1


def test_malformed_files_are_refused_with_a_closed_code(tmp_path: Path) -> None:
    def refused(path: Path) -> str:
        return code_of(read_header, path)

    short = tmp_path / "short"
    short.write_bytes(b"abc")
    assert refused(short) == "WEIGHTS_INVALID"
    zero = tmp_path / "zero"
    zero.write_bytes(struct.pack("<Q", 0))
    assert refused(zero) == "WEIGHTS_INVALID"
    huge = tmp_path / "huge"
    huge.write_bytes(struct.pack("<Q", sh.MAX_HEADER_BYTES + 1) + b"{}")
    assert refused(huge) == "WEIGHTS_INVALID"
    beyond = tmp_path / "beyond"
    beyond.write_bytes(struct.pack("<Q", 1000) + b"{}")
    assert refused(beyond) == "WEIGHTS_INVALID"
    assert refused(raw_file(tmp_path / "notjson", b"{not json")) == "WEIGHTS_INVALID"
    assert refused(raw_file(tmp_path / "notobject", [1, 2])) == "WEIGHTS_INVALID"
    assert refused(raw_file(tmp_path / "empty", {})) == "WEIGHTS_INVALID"
    assert refused(raw_file(tmp_path / "meta", {"__metadata__": {"a": 1}})) == "WEIGHTS_INVALID"
    assert refused(tmp_path / "missing") == "WEIGHTS_INVALID"
    link = tmp_path / "link"
    link.symlink_to(short)
    assert refused(link) == "WEIGHTS_INVALID"


def test_tensor_entries_and_byte_ranges_must_tile_the_data_exactly(tmp_path: Path) -> None:
    def entry(start: int, end: int, shape: list[int] | None = None, dtype: str = "F32") -> dict[str, Any]:
        return {"dtype": dtype, "shape": shape or [1], "data_offsets": [start, end]}

    ok = {"a.lora_A.weight": entry(0, 4), "b.lora_B.weight": entry(4, 8)}
    read_header(raw_file(tmp_path / "ok", ok, b"\x00" * 8))
    cases = {
        "gap": ({"a": entry(0, 4), "b": entry(8, 12)}, b"\x00" * 12),
        "overlap": ({"a": entry(0, 4), "b": entry(2, 6)}, b"\x00" * 6),
        "short-data": (ok, b"\x00" * 7),
        "long-data": (ok, b"\x00" * 9),
        "reversed": ({"a": entry(4, 0)}, b"\x00" * 4),
        "negative": ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [-1, 3]}}, b"\x00" * 4),
        "shape-bytes": ({"a": entry(0, 4, [2, 2])}, b"\x00" * 4),  # 4 elements of F32 need 16 bytes
        "extra-key": ({"a": {**entry(0, 4), "extra": 1}}, b"\x00" * 4),
        "bad-shape": ({"a": entry(0, 4, [-1])}, b"\x00" * 4),
        "offsets-type": ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, "4"]}}, b"\x00" * 4),
    }
    for name, (header, body) in cases.items():
        assert code_of(read_header, raw_file(tmp_path / name, header, body)) == "WEIGHTS_INVALID", name


def test_check_lora_refuses_anything_that_is_not_a_lora_of_this_rank_on_the_language_model(tmp_path: Path) -> None:
    def table_of(tensors: dict[str, Any]) -> dict[str, Any]:
        path = tmp_path / f"t{len(list(tmp_path.iterdir()))}.safetensors"
        write_minimal(path, tensors)
        return read_header(path)

    assert code_of(check_lora, table_of(lora(4)), 16) == "WEIGHTS_NOT_LORA"  # another rank
    assert code_of(check_lora, table_of(lora(prefix="base_model.model.model.vision_tower.encoder.0.proj")), 16) == "WEIGHTS_NOT_LORA"
    check_lora(table_of(lora(prefix="base_model.model.model.vision_tower.encoder.0.proj")), 16, language_model_only=False)
    assert code_of(check_lora, table_of({f"{PREFIX}.weight": ("F32", [4, 4], b"\x00" * 64)}), 4) == "WEIGHTS_NOT_LORA"  # a full weight
    only_a = {f"{PREFIX}.lora_A.weight": lora()[f"{PREFIX}.lora_A.weight"]}
    assert code_of(check_lora, table_of(only_a), 16) == "WEIGHTS_NOT_LORA"  # B is missing
    assert code_of(check_lora, table_of({f"{PREFIX}.lora_A.weight": ("F32", [16], b"\x00" * 64),
                                         f"{PREFIX}.lora_B.weight": ("F32", [8, 16], b"\x00" * 512)}), 16) == "WEIGHTS_NOT_LORA"  # one dimension
    assert code_of(check_lora, table_of({f"{PREFIX}.lora_A.weight": ("I64", [16, 8], b"\x00" * 1024),
                                         f"{PREFIX}.lora_B.weight": ("I64", [8, 16], b"\x00" * 1024)}), 16) == "WEIGHTS_NOT_LORA"  # not a float
    two = {**lora(), **lora(prefix="base_model.model.model.language_model.layers.1.self_attn.q_proj")}
    assert check_lora(table_of(two), 16) == 2


# --------------------------------------------------------------- review follow-up (PR #530)


def test_a_dtype_that_is_not_a_string_is_a_closed_refusal_not_an_exception(tmp_path: Path) -> None:
    for dtype in (["F32"], 5, None, {"a": 1}):
        header = {"a.lora_A.weight": {"dtype": dtype, "shape": [1], "data_offsets": [0, 4]}}
        assert code_of(read_header, raw_file(tmp_path / f"d{abs(hash(str(dtype)))}", header, b"\x00" * 4)) == "WEIGHTS_INVALID", dtype


def test_a_hostile_shape_is_refused_at_once(tmp_path: Path) -> None:
    import time

    started = time.monotonic()
    huge = {"a": {"dtype": "F32", "shape": [10**18] * 200_000, "data_offsets": [0, 4]}}
    assert code_of(read_header, raw_file(tmp_path / "huge", huge, b"\x00" * 4)) == "WEIGHTS_INVALID"
    deep = {"a": {"dtype": "F32", "shape": [1] * (sh.MAX_DIMENSIONS + 1), "data_offsets": [0, 4]}}
    assert code_of(read_header, raw_file(tmp_path / "deep", deep, b"\x00" * 4)) == "WEIGHTS_INVALID"
    big = {"a": {"dtype": "F32", "shape": [2**30, 2**30], "data_offsets": [0, 4]}}
    assert code_of(read_header, raw_file(tmp_path / "big", big, b"\x00" * 4)) == "WEIGHTS_INVALID"
    assert time.monotonic() - started < 5.0  # it used to take about half a minute for the first of these


def test_a_duplicate_key_and_a_header_that_does_not_begin_with_a_brace_are_refused(tmp_path: Path) -> None:
    duplicate = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    assert code_of(read_header, raw_file(tmp_path / "dup", duplicate, b"\x00" * 4)) == "WEIGHTS_INVALID"
    assert code_of(read_header, raw_file(tmp_path / "space", b' {"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}', b"\x00" * 4)) == "WEIGHTS_INVALID"
    short = tmp_path / "short-prefix"
    short.write_bytes(struct.pack("<Q", 5) + b"{")
    assert code_of(read_header, short) == "WEIGHTS_INVALID"


def test_the_language_model_check_is_a_path_segment_not_a_substring(tmp_path: Path) -> None:
    def table_of(prefix: str) -> dict[str, Any]:
        path = tmp_path / f"p{abs(hash(prefix))}.safetensors"
        write_minimal(path, lora(prefix=prefix))
        return read_header(path)

    check_lora(table_of("base_model.model.model.language_model.layers.0.q_proj"), 16)
    for bad in ("base_model.model.model.vision_tower.language_model_x.q_proj", "base_model.model.language_model.audio_tower.q_proj",
                "base_model.model.language_model2.q_proj", "base_model.model.model.language_model.vision_model.q_proj"):
        assert code_of(check_lora, table_of(bad), 16) == "WEIGHTS_NOT_LORA", bad
