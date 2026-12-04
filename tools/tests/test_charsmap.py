"""Tests for the charsmap builder and reader."""

from __future__ import annotations

import struct

import pytest

import charsmap

NBSP, ZWSP, DIAERESIS = chr(0xA0), chr(0x200B), chr(0x308)
FULLWIDTH_H, FULLWIDTH_E = chr(0xFF48), chr(0xFF45)
MAPPING = {NBSP: " ", FULLWIDTH_H: "h", FULLWIDTH_E: "e", "o" + DIAERESIS: "o", "o": "0", ZWSP: ""}


def test_round_trip():
    data = charsmap.build(MAPPING)
    for key, replacement in MAPPING.items():
        encoded = key.encode()
        assert charsmap.lookup(data, encoded)[-1] == (len(encoded), replacement.encode())


def test_lookup_returns_every_prefix_shortest_first():
    data = charsmap.build(MAPPING)
    assert charsmap.lookup(data, ("o" + DIAERESIS + "x").encode()) == [(1, b"0"), (3, b"o")]
    assert charsmap.lookup(data, b"x") == []
    assert charsmap.lookup(data, b"") == []
    assert charsmap.lookup(data, b"\0o") == []  # lookups stop at NUL, as in SentencePiece


def test_layout():
    data = charsmap.build({"a": "b"})
    (trie_size,) = struct.unpack_from("<I", data)
    assert trie_size % 4 == 0
    assert data[4 + trie_size :] == b"b\0"


def test_validate_accepts_built_maps():
    charsmap.validate(charsmap.build(MAPPING))


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"\x04\x00", "shorter than its header"),
        (b"\x00\x00\x00\x00", "trie size 0"),
        (b"\x06\x00\x00\x00" + bytes(8), "trie size 6"),
        (b"\x08\x00\x00\x00" + bytes(4), "trie size 8"),
        (b"\x04\x00\x00\x00" + bytes(4) + b"x", "do not end with NUL"),
    ],
)
def test_validate_rejects_what_the_loader_rejects(data, message):
    with pytest.raises(ValueError, match=message):
        charsmap.validate(data)


@pytest.mark.parametrize("mapping", [{"": "x"}, {"a\0": "x"}, {"a": "x\0"}])
def test_build_rejects_invalid_entries(mapping):
    with pytest.raises(ValueError, match="invalid entry"):
        charsmap.build(mapping)
