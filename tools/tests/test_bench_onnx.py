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


def test_sorted_batches_groups_texts_of_similar_length():
    lengths = [30, 5, 12, 8, 50, 7]
    groups = bench_onnx.sorted_batches(lengths, 4)
    assert groups == [[1, 5, 3, 2], [0, 4]]
    assert sorted(i for group in groups for i in group) == list(range(len(lengths)))


def test_time_engine_times_the_sorted_groups():
    calls = []

    def embed(batch):
        calls.append(list(batch))

    texts = ["a b c", "a", "a b"]
    groups = bench_onnx.sorted_batches([3, 1, 2], 2)
    summary = bench_onnx.time_engine(embed, texts, 6, repeat=1, warmup=0, groups=groups)
    assert summary["sorted"]["size"] == 2
    assert summary["sorted"]["tokens_per_s"] > 0
    # Each text alone, then all at once, then the two sorted groups.
    assert calls[-2:] == [["a", "a b"], ["a b c"]]


def test_format_strategy_table():
    padded = bench_onnx.summarize([1.0], [10.0], 1, 10, 1)
    padded["sorted"] = {"size": 4, "median_ms": 5.0, "tokens_per_s": 2000.0}
    packed = bench_onnx.summarize([2.0], [4.0], 1, 10, 1)
    table = bench_onnx.format_strategy_table([("onnx", 1, padded), ("tinyembed", 1, packed)])
    lines = table.splitlines()
    assert lines[0] == "| Engine | Threads | One call | Sorted groups of 4 | One text at a time |"
    assert lines[2] == "| onnx | 1 | 1000 | 2000 | 10000 |"
    assert lines[3] == "| tinyembed | 1 | 2500 | - | 5000 |"
