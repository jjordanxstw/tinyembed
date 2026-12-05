"""Reader and writer for the .temb weight format, versions 1 and 2.

The format is specified in docs/weight-format.md. This module only depends on
NumPy, so it can be used by the exporter and by tests that need no download.
"""

from __future__ import annotations

import itertools
import os
import re
import struct
from collections.abc import Iterable
from dataclasses import dataclass, fields
from enum import IntEnum
from pathlib import Path

import numpy as np

MAGIC = b"TEMB"
VERSION = 1
# Version 2 adds int8 weight tensors. A file without them is written as version 1.
QUANTIZED_VERSION = 2
SUPPORTED_VERSIONS = (VERSION, QUANTIZED_VERSION)
HEADER_SIZE = 128
ENTRY_SIZE = 104
NAME_SIZE = 64
ALIGNMENT = 64
MAX_DIMS = 4

# Header: magic, version, file_size, tensor_table_offset, tensor_count, nine u32
# fields (arch .. position_offset), layer_norm_eps, nine u32 fields
# (activation .. tokenizer_flags), 24 reserved bytes.
_HEADER = struct.Struct("<4sIQQI9If9I24x")
# Entry: name, offset, size, dtype, n_dims, shape[4].
_ENTRY = struct.Struct("<64sQQII4I")
assert _HEADER.size == HEADER_SIZE
assert _ENTRY.size == ENTRY_SIZE

_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,63}")

ARCH_BERT = 1
ACTIVATION_GELU = 1
POOLING_MEAN = 1
TOKENIZER_SENTENCEPIECE_UNIGRAM = 1

TOKENIZER_ADD_DUMMY_PREFIX = 0x1
TOKENIZER_REMOVE_EXTRA_WHITESPACES = 0x2
TOKENIZER_ESCAPE_WHITESPACES = 0x4


class DType(IntEnum):
    """Element types, with the numeric values the file uses."""

    F32 = 0
    F16 = 1
    I32 = 2
    I8 = 3
    U8 = 4


NUMPY_DTYPES = {
    DType.F32: np.dtype("<f4"),
    DType.F16: np.dtype("<f2"),
    DType.I32: np.dtype("<i4"),
    DType.I8: np.dtype("i1"),
    DType.U8: np.dtype("u1"),
}


class PieceType(IntEnum):
    """SentencePiece piece types, as stored in tokenizer.types."""

    NORMAL = 1
    UNKNOWN = 2
    CONTROL = 3
    USER_DEFINED = 4
    UNUSED = 5
    BYTE = 6


class FormatError(ValueError):
    """Raised when data does not follow the .temb format."""


@dataclass(frozen=True)
class ModelConfig:
    """The model hyperparameters stored in the header, in header order."""

    arch: int
    n_layers: int
    hidden_size: int
    n_heads: int
    intermediate_size: int
    vocab_size: int
    max_positions: int
    type_vocab_size: int
    position_offset: int
    layer_norm_eps: float
    activation: int
    pooling: int
    tokenizer_type: int
    n_tokens: int
    bos_id: int
    eos_id: int
    pad_id: int
    unk_id: int
    tokenizer_flags: int


@dataclass(frozen=True)
class TensorInfo:
    """A tensor table entry."""

    name: str
    dtype: DType
    shape: tuple[int, ...]
    offset: int
    size: int


def dtype_of(array: np.ndarray) -> DType:
    """Returns the file dtype for a NumPy array, or raises FormatError."""
    for dtype, np_dtype in NUMPY_DTYPES.items():
        if array.dtype.kind == np_dtype.kind and array.dtype.itemsize == np_dtype.itemsize:
            return dtype
    raise FormatError(f"unsupported array dtype {array.dtype}")


def _align(value: int) -> int:
    return (value + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def _check_tensors(tensors: list[tuple[str, np.ndarray]]) -> None:
    if not tensors:
        raise FormatError("a model needs at least one tensor")
    seen: set[str] = set()
    for name, array in tensors:
        if not _NAME_RE.fullmatch(name):
            raise FormatError(f"invalid tensor name {name!r}")
        if name in seen:
            raise FormatError(f"duplicate tensor name {name!r}")
        seen.add(name)
        if not 1 <= array.ndim <= MAX_DIMS:
            raise FormatError(f"{name}: {array.ndim} dimensions, expected 1 to {MAX_DIMS}")
        if array.size == 0:
            raise FormatError(f"{name}: empty tensors are not allowed")
        if any(dim >= 2**32 for dim in array.shape):
            raise FormatError(f"{name}: dimension too large")
        dtype_of(array)


def write_temb(
    path: str | os.PathLike[str], config: ModelConfig, tensors: Iterable[tuple[str, np.ndarray]]
) -> int:
    """Writes a .temb file and returns its size in bytes.

    Tensors are written in the given order, each at the next 64-byte aligned
    offset, as little-endian, row-major data. The file is written to a
    temporary name first and renamed when complete, so a failed export never
    leaves a truncated file behind.
    """
    tensors = list(tensors)
    _check_tensors(tensors)

    table_end = HEADER_SIZE + len(tensors) * ENTRY_SIZE
    entries = []
    position = _align(table_end)
    end = position
    for name, array in tensors:
        dtype = dtype_of(array)
        size = array.size * array.dtype.itemsize
        entries.append(TensorInfo(name, dtype, tuple(array.shape), position, size))
        end = position + size
        position = _align(end)

    quantized = any(dtype_of(array) == DType.I8 for _, array in tensors)
    header = _HEADER.pack(
        MAGIC,
        QUANTIZED_VERSION if quantized else VERSION,
        end,
        HEADER_SIZE,
        len(tensors),
        *(getattr(config, f.name) for f in fields(ModelConfig)),
    )

    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    with open(temporary, "wb") as out:
        out.write(header)
        for entry in entries:
            shape = list(entry.shape) + [1] * (MAX_DIMS - len(entry.shape))
            out.write(
                _ENTRY.pack(
                    entry.name.encode("ascii"),
                    entry.offset,
                    entry.size,
                    int(entry.dtype),
                    len(entry.shape),
                    *shape,
                )
            )
        for entry, (_, array) in zip(entries, tensors, strict=True):
            out.write(b"\0" * (entry.offset - out.tell()))
            data = np.ascontiguousarray(array, dtype=NUMPY_DTYPES[entry.dtype])
            out.write(memoryview(data).cast("B"))
        if out.tell() != end:
            raise FormatError(f"wrote {out.tell()} bytes, expected {end}")
    os.replace(temporary, path)
    return end


def read_temb(path: str | os.PathLike[str]) -> tuple[ModelConfig, list[TensorInfo]]:
    """Reads the header and tensor table of a .temb file and checks the layout.

    This checks the structure (sizes, bounds, alignment, overlaps, names), not
    the model-specific rules that the C loader also enforces.
    """
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        header = f.read(HEADER_SIZE)
        if len(header) < 4 or header[:4] != MAGIC:
            raise FormatError("bad magic")
        if len(header) < HEADER_SIZE:
            raise FormatError("truncated header")
        values = _HEADER.unpack(header)
        _, version, declared_size, table_offset, count = values[:5]
        if version not in SUPPORTED_VERSIONS:
            raise FormatError(f"unsupported version {version}")
        if declared_size != file_size:
            raise FormatError(f"header says {declared_size} bytes, file has {file_size}")
        table_end = table_offset + count * ENTRY_SIZE
        if table_offset < HEADER_SIZE or count == 0 or table_end > file_size:
            raise FormatError("invalid tensor table location")
        config = ModelConfig(*values[5:])

        f.seek(table_offset)
        table = f.read(count * ENTRY_SIZE)

    tensors = []
    for i in range(count):
        raw_name, offset, size, dtype, n_dims, *shape = _ENTRY.unpack_from(table, i * ENTRY_SIZE)
        name = raw_name.rstrip(b"\0").decode("ascii", errors="replace")
        if not _NAME_RE.fullmatch(name) or b"\0" in raw_name[: len(name)]:
            raise FormatError(f"invalid tensor name {raw_name!r}")
        if dtype not in DType._value2member_map_ or not 1 <= n_dims <= MAX_DIMS:
            raise FormatError(f"{name}: invalid dtype or dimensions")
        if any(shape[d] != 1 for d in range(n_dims, MAX_DIMS)) or 0 in shape[:n_dims]:
            raise FormatError(f"{name}: invalid shape")
        dtype = DType(dtype)
        if int(np.prod(shape[:n_dims], dtype=object)) * NUMPY_DTYPES[dtype].itemsize != size:
            raise FormatError(f"{name}: size does not match shape")
        if offset % ALIGNMENT or offset < table_end or offset + size > file_size:
            raise FormatError(f"{name}: invalid offset")
        tensors.append(TensorInfo(name, dtype, tuple(shape[:n_dims]), offset, size))

    if len({t.name for t in tensors}) != len(tensors):
        raise FormatError("duplicate tensor names")
    ordered = sorted(tensors, key=lambda t: t.offset)
    for before, after in itertools.pairwise(ordered):
        if after.offset < before.offset + before.size:
            raise FormatError(f"{before.name} and {after.name} overlap")
    return config, tensors


def load_tensor(path: str | os.PathLike[str], info: TensorInfo) -> np.ndarray:
    """Returns the data of one tensor as a read-only memory-mapped array."""
    return np.memmap(
        path, dtype=NUMPY_DTYPES[info.dtype], mode="r", offset=info.offset, shape=info.shape
    )
