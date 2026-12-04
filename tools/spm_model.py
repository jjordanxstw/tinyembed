"""Reads SentencePiece model files (sentencepiece_model.proto) without protobuf.

Only the fields the exporter needs are decoded: the pieces with their scores
and types, the trainer settings that describe the algorithm and the special
tokens, and the normalizer settings. Unknown fields are skipped, as protobuf
requires.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum

# Wire types.
_VARINT = 0
_FIXED64 = 1
_LENGTH_DELIMITED = 2
_FIXED32 = 5


class ModelType(IntEnum):
    """TrainerSpec.ModelType."""

    UNIGRAM = 1
    BPE = 2
    WORD = 3
    CHAR = 4


class DecodeError(ValueError):
    """Raised when the data is not a valid SentencePiece model."""


@dataclass
class Piece:
    piece: str
    score: float = 0.0
    type: int = 1  # NORMAL


@dataclass
class TrainerSpec:
    model_type: int = ModelType.UNIGRAM
    vocab_size: int = 8000
    byte_fallback: bool = False
    unk_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    pad_id: int = -1


@dataclass
class NormalizerSpec:
    name: str = ""
    precompiled_charsmap: bytes = b""
    add_dummy_prefix: bool = True
    remove_extra_whitespaces: bool = True
    escape_whitespaces: bool = True


@dataclass
class SentencePieceModel:
    pieces: list[Piece] = field(default_factory=list)
    trainer_spec: TrainerSpec = field(default_factory=TrainerSpec)
    normalizer_spec: NormalizerSpec = field(default_factory=NormalizerSpec)


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise DecodeError("truncated varint")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
        if shift >= 64:
            raise DecodeError("varint too long")


def _fields(data: bytes):
    """Yields (field number, wire type, value) for each field of a message.

    Varints are returned as unsigned integers, length-delimited fields as
    bytes, and fixed-width fields as their raw bytes.
    """
    pos = 0
    while pos < len(data):
        key, pos = _read_varint(data, pos)
        number, wire_type = key >> 3, key & 7
        if number == 0:
            raise DecodeError("field number 0")
        if wire_type == _VARINT:
            value, pos = _read_varint(data, pos)
        elif wire_type == _FIXED64:
            value, pos = data[pos : pos + 8], pos + 8
        elif wire_type == _LENGTH_DELIMITED:
            length, pos = _read_varint(data, pos)
            value, pos = data[pos : pos + length], pos + length
        elif wire_type == _FIXED32:
            value, pos = data[pos : pos + 4], pos + 4
        else:
            raise DecodeError(f"unsupported wire type {wire_type}")
        if pos > len(data):
            raise DecodeError("truncated field")
        yield number, wire_type, value


def _int32(value: int) -> int:
    """Interprets a varint as a two's complement int32 (negative values use 10 bytes)."""
    value &= 0xFFFFFFFFFFFFFFFF
    if value >= 1 << 63:
        value -= 1 << 64
    return value


def _expect(wire_type: int, expected: int, name: str) -> None:
    if wire_type != expected:
        raise DecodeError(f"{name}: wire type {wire_type}, expected {expected}")


def _parse_piece(data: bytes) -> Piece:
    piece = Piece(piece="")
    for number, wire_type, value in _fields(data):
        if number == 1:
            _expect(wire_type, _LENGTH_DELIMITED, "piece")
            piece.piece = value.decode("utf-8")
        elif number == 2:
            _expect(wire_type, _FIXED32, "score")
            piece.score = struct.unpack("<f", value)[0]
        elif number == 3:
            _expect(wire_type, _VARINT, "type")
            piece.type = value
    return piece


def _parse_trainer_spec(data: bytes) -> TrainerSpec:
    spec = TrainerSpec()
    varints = {
        3: "model_type",
        4: "vocab_size",
        40: "unk_id",
        41: "bos_id",
        42: "eos_id",
        43: "pad_id",
    }
    for number, wire_type, value in _fields(data):
        if number in varints:
            _expect(wire_type, _VARINT, varints[number])
            setattr(spec, varints[number], _int32(value))
        elif number == 35:
            _expect(wire_type, _VARINT, "byte_fallback")
            spec.byte_fallback = bool(value)
    return spec


def _parse_normalizer_spec(data: bytes) -> NormalizerSpec:
    spec = NormalizerSpec()
    for number, wire_type, value in _fields(data):
        if number == 1:
            _expect(wire_type, _LENGTH_DELIMITED, "name")
            spec.name = value.decode("utf-8")
        elif number == 2:
            _expect(wire_type, _LENGTH_DELIMITED, "precompiled_charsmap")
            spec.precompiled_charsmap = bytes(value)
        elif number in (3, 4, 5):
            name = {3: "add_dummy_prefix", 4: "remove_extra_whitespaces", 5: "escape_whitespaces"}
            _expect(wire_type, _VARINT, name[number])
            setattr(spec, name[number], bool(value))
    return spec


def parse_model(data: bytes) -> SentencePieceModel:
    """Decodes a serialized ModelProto."""
    model = SentencePieceModel()
    for number, wire_type, value in _fields(data):
        if number == 1:
            _expect(wire_type, _LENGTH_DELIMITED, "pieces")
            model.pieces.append(_parse_piece(value))
        elif number == 2:
            _expect(wire_type, _LENGTH_DELIMITED, "trainer_spec")
            model.trainer_spec = _parse_trainer_spec(value)
        elif number == 3:
            _expect(wire_type, _LENGTH_DELIMITED, "normalizer_spec")
            model.normalizer_spec = _parse_normalizer_spec(value)
    return model


def load_model(path: str) -> SentencePieceModel:
    """Reads and decodes a SentencePiece .model file."""
    with open(path, "rb") as f:
        return parse_model(f.read())
