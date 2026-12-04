"""Tests for the PyTorch reference generator, and that its output is up to date."""

from __future__ import annotations

import numpy as np
import pytest

import make_reference as ref


def test_sketch_dims():
    assert ref.sketch_dims(384) == [0, 96, 192, 288]
    assert ref.sketch_dims(8, 4) == [0, 2, 4, 6]
    assert ref.sketch_dims(10, 3) == [0, 3, 6]


def test_sketch():
    hidden = np.array([[3.0, 0.5, 4.0, -1.0], [0.0, 0.0, 0.0, 2.0]], dtype=np.float32)
    got = ref.sketch(hidden, [0, 3])
    norm = np.sqrt(9 + 0.25 + 16 + 1)
    np.testing.assert_allclose(got, [[norm, 3.0, -1.0], [2.0, 0.0, 2.0]], rtol=1e-12)


def test_format_and_parse_round_trip():
    hidden = np.arange(12, dtype=np.float32).reshape(3, 4) / 7
    embedding = np.array([0.6, -0.8, 0.0, 1e-9], dtype=np.float32)
    cases = [
        ref.Case("ก a", [0, 5, 2], [hidden, hidden * 2], embedding),
        ref.Case("", [0, 2], None, embedding),
    ]
    text = ref.format_reference(["header"], [0, 2], cases)
    assert text.startswith("# header\ndims 0 2\ncase e0b8812061\nids 0 5 2\nlayer 0 ")
    assert text.endswith("\ncase \nids 0 2\nembedding 0.6 -0.8 0 1e-09\n")

    dims, parsed = ref.parse_reference(text)
    assert dims == [0, 2]
    assert [c["text"] for c in parsed] == ["ก a", ""]
    assert parsed[0]["ids"] == [0, 5, 2]
    assert len(parsed[0]["layers"]) == 2
    np.testing.assert_allclose(
        parsed[0]["layers"][1], ref.sketch(hidden * 2, [0, 2]).ravel(), rtol=1e-6
    )
    assert parsed[1]["layers"] == []
    np.testing.assert_allclose(parsed[1]["embedding"], embedding, rtol=1e-6)


def test_parse_rejects_unknown_lines():
    with pytest.raises(ValueError, match="unknown line"):
        ref.parse_reference("dims 0\nweights 1 2\n")


def test_long_text_exceeds_the_token_limit():
    # Every token covers at most a few characters, so this is far more than 512 tokens.
    assert len(ref.long_text()) > 4 * ref.MAX_TOKENS


def test_reference_file_matches_cases():
    """forward_reference.txt must be regenerated whenever CASES changes."""
    dims, cases = ref.parse_reference(ref.OUTPUT.read_text(encoding="utf-8"))
    assert [c["text"] for c in cases] == [text for text, _ in ref.CASES]
    hidden_size = len(cases[0]["embedding"])
    assert dims == ref.sketch_dims(hidden_size)

    n_layers = {len(c["layers"]) for c in cases if c["layers"]}
    assert len(n_layers) == 1  # every case with layers has all of them
    for case, (_, with_layers) in zip(cases, ref.CASES, strict=True):
        ids = case["ids"]
        assert ids[0] == 0 and ids[-1] == 2  # <s> ... </s>
        assert len(ids) <= ref.MAX_TOKENS
        assert bool(case["layers"]) == with_layers
        for layer in case["layers"]:
            assert layer.shape == (len(ids) * (1 + len(dims)),)
        assert case["embedding"].shape == (hidden_size,)
        assert np.linalg.norm(case["embedding"]) == pytest.approx(1.0, abs=1e-5)
    assert len(cases[-1]["ids"]) == ref.MAX_TOKENS  # the long text was truncated
