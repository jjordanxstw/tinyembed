"""Builds and reads SentencePiece precompiled normalization maps ("charsmaps").

A charsmap is what SentencePiece stores in NormalizerSpec.precompiled_charsmap
and what .temb files keep in the tokenizer.charsmap tensor:

    u32 trie_size          little-endian, in bytes
    u32 units[trie_size/4] a darts-clone double-array trie of the input strings
    bytes normalized       the replacement strings, each terminated by NUL

A key's value is the offset of its replacement string in `normalized`. The
builder here is small and only meant for test fixtures; real maps come from
the SentencePiece model.
"""

from __future__ import annotations

import struct


def _unit_offset(unit: int) -> int:
    return (unit >> 10) << ((unit & (1 << 9)) >> 6)


def _unit_label(unit: int) -> int:
    return unit & ((1 << 31) | 0xFF)


def _unit_has_leaf(unit: int) -> bool:
    return bool((unit >> 8) & 1)


def _unit_value(unit: int) -> int:
    return unit & ((1 << 31) - 1)


def build(mapping: dict[str, str]) -> bytes:
    """Encodes `mapping` (input string to replacement) as a charsmap."""
    normalized = bytearray()
    values: dict[bytes, int] = {}
    for key, replacement in sorted(mapping.items()):
        if not key or "\0" in key or "\0" in replacement:
            raise ValueError(f"invalid entry {key!r}")
        values[key.encode()] = len(normalized)
        normalized += replacement.encode() + b"\0"

    # A byte trie: each node maps a label to a child node; label 0 holds the value.
    root: dict = {}
    for key, value in values.items():
        node = root
        for byte in key:
            node = node.setdefault(byte, {})
        node[0] = value

    units = [0]
    used = {0}

    def place(node: dict, position: int) -> None:
        labels = sorted(node)
        base = 1
        while any((base ^ label) in used for label in labels):
            base += 1
        offset = position ^ base
        if offset >= 1 << 21:
            raise ValueError("charsmap too large for this builder")
        has_leaf = 0 in node
        units[position] |= (offset << 10) | (int(has_leaf) << 8)
        for label in labels:
            child = base ^ label
            used.add(child)
            if child >= len(units):
                units.extend([0] * (child + 1 - len(units)))
            units[child] = (1 << 31) | node[0] if label == 0 else label
        for label in labels:
            if label != 0:
                place(node[label], base ^ label)

    place(root, 0)
    trie = struct.pack(f"<{len(units)}I", *units)
    return struct.pack("<I", len(trie)) + trie + bytes(normalized)


def validate(charsmap: bytes) -> None:
    """Raises ValueError unless the header and string table are what the C loader accepts."""
    if len(charsmap) < 4:
        raise ValueError("charsmap is shorter than its header")
    (trie_size,) = struct.unpack_from("<I", charsmap)
    if trie_size < 4 or trie_size % 4 or trie_size > len(charsmap) - 4:
        raise ValueError(f"invalid charsmap trie size {trie_size}")
    normalized = charsmap[4 + trie_size :]
    if normalized and normalized[-1] != 0:
        raise ValueError("charsmap strings do not end with NUL")


def lookup(charsmap: bytes, text: bytes) -> list[tuple[int, bytes]]:
    """Returns (length, replacement) for every key that is a prefix of `text`, shortest first."""
    (trie_size,) = struct.unpack_from("<I", charsmap)
    units = struct.unpack_from(f"<{trie_size // 4}I", charsmap, 4)
    normalized = charsmap[4 + trie_size :]
    results = []
    position = _unit_offset(units[0])
    for length, byte in enumerate(text, start=1):
        if byte == 0:
            break
        position ^= byte
        if position >= len(units) or _unit_label(units[position]) != byte:
            break
        has_leaf = _unit_has_leaf(units[position])
        position ^= _unit_offset(units[position])
        if has_leaf:
            start = _unit_value(units[position])
            results.append((length, normalized[start : normalized.index(b"\0", start)]))
    return results
