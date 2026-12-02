"""R21 (#525, unit 21c-2): a dependency-free reader for the safetensors HEADER, and the LoRA checks built on it.

A safetensors file is ``8 bytes (little-endian header length N) + N bytes of JSON + the tensor bytes``.  The header
names every tensor with its dtype, shape and byte range, so the weights file can be checked WITHOUT loading a tensor
(no torch, no GPU, no pickle): is it a well-formed file whose ranges tile the data exactly, and do its tensors look
like a LoRA adapter of the rank the bundle asked for, on the language model only?

``write_minimal`` writes a valid file from raw bytes; the fixture training backend and the tests use it.  Nothing
here reads a tensor value.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import re
import stat
import struct
from typing import Any, Final

MAX_HEADER_BYTES: Final = 16 * 1024 * 1024
MAX_TENSORS: Final = 8192
MAX_DIMENSIONS: Final = 8  # a LoRA weight has two; no tensor of a model needs more
MAX_ELEMENTS: Final = 2**48  # far above any real tensor; the bound keeps the arithmetic small
_NON_LANGUAGE: Final = frozenset({"vision_tower", "vision_model", "audio_tower", "audio_model", "multi_modal_projector", "embed_vision", "embed_audio"})
DTYPE_BYTES: Final = {"F32": 4, "BF16": 2, "F16": 2}
_LORA_A: Final = re.compile(r"^(?P<module>.+)\.lora_A(?:\.[A-Za-z0-9_]+)?\.weight$")
_LORA_B: Final = re.compile(r"^(?P<module>.+)\.lora_B(?:\.[A-Za-z0-9_]+)?\.weight$")


class WeightsRefusal(ValueError):
    """A closed refusal; ``detail`` names the tensor or the rule, never tensor values."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")  # other readers may keep the first, the last or fail: never ambiguous here
        result[key] = value
    return result


def read_header(path: Path) -> dict[str, dict[str, Any]]:
    """The tensor table of a safetensors file (name -> dtype, shape, data_offsets), checked for well-formedness.

    Opened once without following links; the type and the size come from the SAME descriptor.  The header must be a
    JSON object that begins with ``{`` with no duplicate key.  A dtype outside ``DTYPE_BYTES`` is accepted here but
    its byte range cannot be checked against its shape; ``check_lora`` refuses it."""

    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as error:  # missing, a link, unreadable
        raise WeightsRefusal("WEIGHTS_INVALID", "cannot be opened as a regular file") from error
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode):
            raise WeightsRefusal("WEIGHTS_INVALID", "not a regular file")
        size = status.st_size
        if size < 8:
            raise WeightsRefusal("WEIGHTS_INVALID", "shorter than the length prefix")
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise WeightsRefusal("WEIGHTS_INVALID", "the length prefix is incomplete")
            (length,) = struct.unpack("<Q", prefix)
            if length == 0 or length > MAX_HEADER_BYTES or 8 + length > size:
                raise WeightsRefusal("WEIGHTS_INVALID", "header length is out of bounds")
            raw = handle.read(length)
            if len(raw) != length or raw[:1] != b"{":
                raise WeightsRefusal("WEIGHTS_INVALID", "the header is incomplete or does not begin with {")
    finally:
        os.close(descriptor)
    try:
        header = json.loads(raw, object_pairs_hook=_no_duplicates)
    except (ValueError, RecursionError) as error:
        raise WeightsRefusal("WEIGHTS_INVALID", "header is not JSON (or has a duplicate key)") from error
    if type(header) is not dict:
        raise WeightsRefusal("WEIGHTS_INVALID", "header is not an object")
    data_length = size - 8 - length
    table: dict[str, dict[str, Any]] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            if type(meta) is not dict or not all(type(k) is str and type(v) is str for k, v in meta.items()):
                raise WeightsRefusal("WEIGHTS_INVALID", "metadata is not a string map")
            continue
        if type(meta) is not dict or set(meta) != {"dtype", "shape", "data_offsets"} or type(name) is not str:
            raise WeightsRefusal("WEIGHTS_INVALID", "a tensor entry has the wrong keys")
        offsets, shape = meta["data_offsets"], meta["shape"]
        if type(meta["dtype"]) is not str:
            raise WeightsRefusal("WEIGHTS_INVALID", "a tensor's dtype is not a string")
        if type(offsets) is not list or len(offsets) != 2 or not all(type(v) is int and v >= 0 for v in offsets) or offsets[0] > offsets[1]:
            raise WeightsRefusal("WEIGHTS_INVALID", "a tensor's data_offsets are malformed")
        if type(shape) is not list or len(shape) > MAX_DIMENSIONS or not all(type(v) is int and v >= 0 for v in shape):
            raise WeightsRefusal("WEIGHTS_INVALID", "a tensor's shape is malformed or has too many dimensions")
        elements = 1
        for dimension in shape:
            elements *= dimension
            if elements > MAX_ELEMENTS:  # cut off before the product grows: a hostile header cannot cost CPU time
                raise WeightsRefusal("WEIGHTS_INVALID", "a tensor's shape is implausibly large")
        table[name] = {"dtype": meta["dtype"], "shape": shape, "data_offsets": offsets}
    if not table or len(table) > MAX_TENSORS:
        raise WeightsRefusal("WEIGHTS_INVALID", "no tensors, or too many")
    cursor = 0
    for name, meta in sorted(table.items(), key=lambda item: item[1]["data_offsets"][0]):
        start, end = meta["data_offsets"]
        if start != cursor:
            raise WeightsRefusal("WEIGHTS_INVALID", "the tensor byte ranges do not tile the data exactly")
        width = DTYPE_BYTES.get(meta["dtype"])
        if width is not None:
            elements = 1
            for dimension in meta["shape"]:
                elements *= dimension
            if end - start != elements * width:
                raise WeightsRefusal("WEIGHTS_INVALID", f"{name}: the byte range does not match dtype and shape")
        cursor = end
    if cursor != data_length:
        raise WeightsRefusal("WEIGHTS_INVALID", "the tensor ranges do not end at the end of the file")
    return table


def check_lora(table: Mapping[str, Mapping[str, Any]], rank: int, *, language_model_only: bool = True) -> int:
    """Check that the tensors are a LoRA adapter of rank ``rank``; returns the number of adapted modules.

    Every tensor is a ``lora_A`` or ``lora_B`` weight of two dimensions, of an allowed float dtype; each module has
    both, ``A`` is ``[rank, in]`` and ``B`` is ``[out, rank]`` (only the rank dimensions are compared: the in / out
    widths belong to the base layer, which this module does not see); and (the training adapts the language model
    only) every name has a ``language_model`` path segment and none has a vision / audio segment."""

    modules: dict[str, dict[str, Sequence[int]]] = {}
    for name, meta in table.items():
        if meta["dtype"] not in DTYPE_BYTES:
            raise WeightsRefusal("WEIGHTS_NOT_LORA", f"{name}: dtype {meta['dtype']} is not an allowed float type")
        if len(meta["shape"]) != 2:
            raise WeightsRefusal("WEIGHTS_NOT_LORA", f"{name}: a LoRA weight has two dimensions")
        match_a, match_b = _LORA_A.match(name), _LORA_B.match(name)
        if match_a is None and match_b is None:
            raise WeightsRefusal("WEIGHTS_NOT_LORA", f"{name}: not a lora_A / lora_B weight")
        if language_model_only:
            segments = name.split(".")
            if "language_model" not in segments or _NON_LANGUAGE.intersection(segments):
                raise WeightsRefusal("WEIGHTS_NOT_LORA", f"{name}: not part of the language model")
        match = match_a or match_b
        assert match is not None
        modules.setdefault(match.group("module"), {})["A" if match_a else "B"] = meta["shape"]
    for module, parts in modules.items():
        if set(parts) != {"A", "B"}:
            raise WeightsRefusal("WEIGHTS_NOT_LORA", f"{module}: lora_A and lora_B must both be present")
        a_shape, b_shape = parts["A"], parts["B"]
        if a_shape[0] != rank or b_shape[1] != rank:
            raise WeightsRefusal("WEIGHTS_NOT_LORA", f"{module}: the rank is not {rank}")
    return len(modules)


def write_minimal(path: Path, tensors: Mapping[str, tuple[str, Sequence[int], bytes]]) -> None:
    """Write a valid safetensors file from (dtype, shape, raw bytes) per tensor (for the fixture backend and tests)."""

    header: dict[str, Any] = {}
    cursor = 0
    body = b""
    for name in sorted(tensors):
        dtype, shape, data = tensors[name]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [cursor, cursor + len(data)]}
        cursor += len(data)
        body += data
    encoded = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + body)


__all__ = ["DTYPE_BYTES", "WeightsRefusal", "check_lora", "read_header", "write_minimal"]
