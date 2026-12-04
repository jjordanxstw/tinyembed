"""Helpers shared by the tools tests: tiny models built without any download."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

import charsmap
import export_model
import temb

# The same tiny model as tests/fixture.c in the C test suite.
FIXTURE_PIECES = [
    "<s>",
    "<pad>",
    "</s>",
    "<unk>",
    "▁hello",
    "▁world",
    "▁",
    "h",
    "e",
    "l",
    "o",
    "<mask>",
]
FIXTURE_TYPES = [3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 3]
FIXTURE_CONFIG = temb.ModelConfig(
    arch=temb.ARCH_BERT,
    n_layers=2,
    hidden_size=8,
    n_heads=2,
    intermediate_size=16,
    vocab_size=16,
    max_positions=12,
    type_vocab_size=2,
    position_offset=0,
    layer_norm_eps=1e-12,
    activation=temb.ACTIVATION_GELU,
    pooling=temb.POOLING_MEAN,
    tokenizer_type=temb.TOKENIZER_SENTENCEPIECE_UNIGRAM,
    n_tokens=12,
    bos_id=0,
    eos_id=2,
    pad_id=1,
    unk_id=3,
    tokenizer_flags=7,
)


def bert_shapes(config: temb.ModelConfig) -> list[tuple[str, tuple[int, ...]]]:
    """Names and shapes of the encoder weights, in file order."""
    h, i = config.hidden_size, config.intermediate_size
    dims = {"H": h, "I": i}
    shapes = [
        ("embeddings.word_embeddings.weight", (config.vocab_size, h)),
        ("embeddings.position_embeddings.weight", (config.max_positions, h)),
        ("embeddings.token_type_embeddings.weight", (config.type_vocab_size, h)),
        ("embeddings.LayerNorm.weight", (h,)),
        ("embeddings.LayerNorm.bias", (h,)),
    ]
    for layer in range(config.n_layers):
        for suffix, rows, cols in export_model.LAYER_TENSORS:
            shape = (dims[rows],) if cols is None else (dims[rows], dims[cols])
            shapes.append((f"encoder.layer.{layer}.{suffix}", shape))
    return shapes


def fixture_weights(config: temb.ModelConfig) -> list[tuple[str, np.ndarray]]:
    """Weights whose values match fixture_f32_value() in tests/fixture.c."""
    tensors = []
    for index, (name, shape) in enumerate(bert_shapes(config)):
        count = int(np.prod(shape))
        values = index + (np.arange(count) % 256) / 256
        tensors.append((name, values.astype("<f4").reshape(shape)))
    return tensors


def fixture_vocabulary() -> export_model.Vocabulary:
    scores = [-float(i) if t == 1 else 0.0 for i, t in enumerate(FIXTURE_TYPES)]
    return export_model.Vocabulary(
        pieces=list(FIXTURE_PIECES),
        scores=np.array(scores, dtype="<f4"),
        types=np.array(FIXTURE_TYPES, dtype=np.uint8),
        special={"bos": 0, "pad": 1, "eos": 2, "unk": 3},
    )


# The normalization map of the C fixture (see charsmap_entries in tests/fixture.c).
FIXTURE_CHARSMAP = {
    "o" + chr(0x308): "o",  # o followed by COMBINING DIAERESIS
    chr(0xA0): " ",  # NO-BREAK SPACE
    chr(0x200B): "",  # ZERO WIDTH SPACE
    chr(0xFF45): "e",  # FULLWIDTH LATIN SMALL LETTER E
    chr(0xFF48): "h",  # FULLWIDTH LATIN SMALL LETTER H
}


def fixture_tensors() -> list[tuple[str, np.ndarray]]:
    """All tensors of the C test fixture, in the same order."""
    return fixture_weights(FIXTURE_CONFIG) + export_model.tokenizer_tensors(
        fixture_vocabulary(), charsmap.build(FIXTURE_CHARSMAP)
    )


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Writes a minimal safetensors file (F32, F16 or BF16 given as uint16 bits)."""
    names = {"float32": "F32", "float16": "F16", "uint16": "BF16"}
    header, blobs, offset = {}, [], 0
    for name, array in tensors.items():
        data = np.ascontiguousarray(array).tobytes()
        header[name] = {
            "dtype": names[array.dtype.name],
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        blobs.append(data)
        offset += len(data)
    header["__metadata__"] = {"format": "pt"}
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))


def _varint(value: int) -> bytes:
    value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def pb_varint(number: int, value: int) -> bytes:
    """A protobuf varint field."""
    return _varint(number << 3) + _varint(value)


def pb_bytes(number: int, payload: bytes) -> bytes:
    """A protobuf length-delimited field."""
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def pb_float(number: int, value: float) -> bytes:
    """A protobuf fixed32 float field."""
    return _varint(number << 3 | 5) + struct.pack("<f", value)


def spm_model_bytes(
    pieces: list[tuple[str, float, int]], model_type: int = 1, charsmap: bytes = b""
) -> bytes:
    """Serializes a small SentencePiece ModelProto."""
    out = b""
    for text, score, piece_type in pieces:
        out += pb_bytes(
            1, pb_bytes(1, text.encode()) + pb_float(2, score) + pb_varint(3, piece_type)
        )
    trainer = (
        pb_varint(3, model_type)
        + pb_varint(40, 0)
        + pb_varint(41, 1)
        + pb_varint(42, 2)
        + pb_varint(43, -1)
    )
    normalizer = pb_bytes(1, b"nmt_nfkc") + pb_bytes(2, charsmap) + pb_varint(4, 1)
    return out + pb_bytes(2, trainer) + pb_bytes(3, normalizer)


def binary(env_name: str) -> str:
    """Path of a built tinyembed program, from an environment variable.

    Tests that need one are skipped when the variable is unset, unless
    TINYEMBED_REQUIRE_BINARIES=1 (as in CI), which makes them fail instead.
    """
    path = os.environ.get(env_name)
    if not path:
        if os.environ.get("TINYEMBED_REQUIRE_BINARIES") == "1":
            pytest.fail(f"{env_name} is not set")
        pytest.skip(f"set {env_name} to run this test")
    return path
