"""Tests for the helpers of the ONNX Runtime comparison (no ONNX Runtime needed)."""

from __future__ import annotations

import numpy as np
import pytest

import bench_onnx


def test_load_texts_skips_empty_lines(tmp_path):
    path = tmp_path / "texts.txt"
    path.write_text("query: a\n\npassage: ข\r\n", encoding="utf-8")
    assert bench_onnx.load_texts(path) == ["query: a", "passage: ข"]


def test_committed_texts():
    texts = bench_onnx.load_texts(bench_onnx.TEXTS)
    assert len(texts) == 16
    assert all(text.startswith(("query: ", "passage: ")) for text in texts)


def test_percentile_uses_the_nearest_rank():
    values = [5.0, 1.0, 4.0, 2.0, 3.0]
    assert bench_onnx.percentile(values, 50) == 3.0
    assert bench_onnx.percentile(values, 95) == 5.0
    assert bench_onnx.percentile(values, 0) == 1.0
    assert bench_onnx.percentile([7.0], 95) == 7.0


def test_summarize():
    s = bench_onnx.summarize([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0], 2, 50, 2)
    assert s["single"]["p50_ms"] == 2.0
    assert s["single"]["mean_ms"] == 2.5
    # 50 tokens, timed twice, in 10 ms.
    assert s["single"]["tokens_per_s"] == pytest.approx(10000)
    assert s["batch"]["median_ms"] == 20.0
    assert s["batch"]["texts_per_s"] == pytest.approx(100)
    assert s["batch"]["tokens_per_s"] == pytest.approx(2500)


def test_format_table():
    s = bench_onnx.summarize([1.0], [10.0], 1, 10, 1)
    table = bench_onnx.format_table([("engine", 4, s)]).splitlines()
    assert table[0].startswith("| Engine | Threads |")
    assert table[2] == "| engine | 4 | 1.0 | 1.0 | 10000 | 10 | 1000 |"


def test_mean_pool_ignores_padding_and_normalizes():
    hidden = np.array([[[3.0, 0.0], [0.0, 4.0], [100.0, 100.0]]], dtype=np.float32)
    mask = np.array([[1, 1, 0]])
    np.testing.assert_allclose(bench_onnx.mean_pool(hidden, mask), [[0.6, 0.8]], rtol=1e-6)
