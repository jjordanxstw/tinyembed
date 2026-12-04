"""Tests for the minimal SentencePiece model decoder."""

from __future__ import annotations

import struct

import pytest

import spm_model
from helpers import pb_bytes, pb_float, pb_varint, spm_model_bytes


def test_pieces_scores_and_types():
    data = spm_model_bytes([("<unk>", 0.0, 2), ("<s>", 0.0, 3), ("▁hello", -1.5, 1)])
    model = spm_model.parse_model(data)
    assert [(p.piece, p.score, p.type) for p in model.pieces] == [
        ("<unk>", 0.0, 2),
        ("<s>", 0.0, 3),
        ("▁hello", -1.5, 1),
    ]


def test_piece_defaults():
    model = spm_model.parse_model(pb_bytes(1, pb_bytes(1, b"x")))
    assert (model.pieces[0].piece, model.pieces[0].score, model.pieces[0].type) == ("x", 0.0, 1)


def test_trainer_spec():
    trainer = (
        pb_varint(3, spm_model.ModelType.BPE)
        + pb_varint(4, 32000)
        + pb_varint(35, 1)
        + pb_varint(40, 3)
        + pb_varint(41, -1)  # negative int32: a 10-byte varint
        + pb_varint(42, 4)
        + pb_varint(43, 5)
    )
    spec = spm_model.parse_model(pb_bytes(2, trainer)).trainer_spec
    assert spec.model_type == spm_model.ModelType.BPE
    assert spec.vocab_size == 32000
    assert spec.byte_fallback is True
    assert (spec.unk_id, spec.bos_id, spec.eos_id, spec.pad_id) == (3, -1, 4, 5)


def test_trainer_spec_defaults():
    spec = spm_model.parse_model(b"").trainer_spec
    assert spec.model_type == spm_model.ModelType.UNIGRAM
    assert (spec.unk_id, spec.bos_id, spec.eos_id, spec.pad_id) == (0, 1, 2, -1)
    assert spec.byte_fallback is False


def test_normalizer_spec():
    normalizer = (
        pb_bytes(1, b"nmt_nfkc")
        + pb_bytes(2, b"\x00\x01\x02")
        + pb_varint(3, 0)
        + pb_varint(4, 0)
        + pb_varint(5, 0)
    )
    spec = spm_model.parse_model(pb_bytes(3, normalizer)).normalizer_spec
    assert spec.name == "nmt_nfkc"
    assert spec.precompiled_charsmap == b"\x00\x01\x02"
    assert (spec.add_dummy_prefix, spec.remove_extra_whitespaces, spec.escape_whitespaces) == (
        False,
        False,
        False,
    )
    defaults = spm_model.parse_model(b"").normalizer_spec
    assert (defaults.add_dummy_prefix, defaults.remove_extra_whitespaces) == (True, True)


def test_unknown_fields_are_skipped():
    fixed64 = bytes([9 << 3 | 1]) + bytes(8)  # field 9, wire type 1 (fixed64)
    unknown = pb_varint(20, 7) + pb_bytes(21, b"ignored") + pb_float(22, 1.0) + fixed64
    piece = pb_bytes(1, pb_bytes(1, b"a") + pb_varint(9, 1) + pb_float(2, -2.0))
    model = spm_model.parse_model(unknown + piece + unknown)
    assert [(p.piece, p.score) for p in model.pieces] == [("a", -2.0)]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"\x0a", "truncated"),  # key without a length
        (b"\x0a\x05abc", "truncated field"),  # length past the end
        (b"\x08\xff", "truncated varint"),
        (b"\x08" + b"\xff" * 10 + b"\x01", "varint too long"),
        (b"\x0b", "unsupported wire type"),  # start group
        (b"\x00\x00", "field number 0"),
        (pb_varint(1, 5), "wire type"),  # pieces must be a message
        (pb_bytes(1, struct.pack("<B", 2 << 3 | 0) + b"\x01"), "wire type"),  # score as varint
    ],
)
def test_invalid_data(data, message):
    with pytest.raises(spm_model.DecodeError, match=message):
        spm_model.parse_model(data)
