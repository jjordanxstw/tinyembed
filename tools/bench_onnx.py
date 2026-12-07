"""Compares the speed of tinyembed with ONNX Runtime and PyTorch on the same texts.

Usage (from the repository root, with tinyembed-bench built in Release):

    uv run --project tools --group bench tools/bench_onnx.py \\
        --bench build/release/bin/tinyembed-bench --threads 1 --threads 8

Every engine goes from text to normalized embedding: tokenization, the
model, mean pooling and L2 normalization. Each text of apps/bench/texts.txt
is embedded alone (`--repeat` timed runs after `--warmup` untimed ones),
then all texts as one batch (padded for ONNX Runtime and PyTorch, packed
for tinyembed), and, for ONNX Runtime and PyTorch, all texts again sorted
by length in groups of `--sorted-batch`, so that each group pads only to
its own longest text. The model is exported to ONNX on first use; ONNX Runtime
also runs a dynamically quantized int8 copy, and tinyembed its int8 export
if `--model-int8` exists. Results go to stdout as a Markdown table; see
docs/benchmarks.md for how to read them.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from export_model import DEFAULT_MODEL, DEFAULT_REVISION

ROOT = Path(__file__).resolve().parent.parent
TEXTS = ROOT / "apps" / "bench" / "texts.txt"
MAX_TOKENS = 512


def load_texts(path: Path) -> list[str]:
    """Non-empty lines of a UTF-8 file, as tinyembed-bench reads them."""
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


def percentile(values: list[float], p: float) -> float:
    """The p-th percentile by the nearest-rank method, like tinyembed-bench."""
    ordered = sorted(values)
    rank = math.ceil(p / 100 * len(ordered))
    return ordered[min(max(rank, 1), len(ordered)) - 1]


def summarize(
    single_ms: list[float], batch_ms: list[float], n_texts: int, n_tokens: int, repeat: int
) -> dict:
    """The latency and throughput figures that tinyembed-bench reports."""
    batch = percentile(batch_ms, 50)
    return {
        "single": {
            "p50_ms": percentile(single_ms, 50),
            "p95_ms": percentile(single_ms, 95),
            "mean_ms": sum(single_ms) / len(single_ms),
            "tokens_per_s": n_tokens * repeat / sum(single_ms) * 1000,
        },
        "batch": {
            "median_ms": batch,
            "texts_per_s": n_texts / batch * 1000,
            "tokens_per_s": n_tokens / batch * 1000,
        },
    }


def format_table(rows: list[tuple[str, int, dict]]) -> str:
    """Rows of (engine, threads, summary) as a Markdown table."""
    lines = [
        "| Engine | Threads | Single text p50 (ms) | p95 (ms) | Single tokens/s "
        "| Batch (ms) | Batch tokens/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for engine, threads, s in rows:
        single, batch = s["single"], s["batch"]
        lines.append(
            f"| {engine} | {threads} | {single['p50_ms']:.1f} | {single['p95_ms']:.1f} "
            f"| {single['tokens_per_s']:.0f} | {batch['median_ms']:.0f} "
            f"| {batch['tokens_per_s']:.0f} |"
        )
    return "\n".join(lines)


def sorted_batches(lengths: list[int], size: int) -> list[list[int]]:
    """Indices of the texts sorted by length, in groups of `size`.

    Each group is padded only to its own longest text, which is how a caller
    avoids most of the padding (sentence-transformers also sorts by length
    before it makes batches).
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    return [order[i : i + size] for i in range(0, len(order), size)]


def format_strategy_table(rows: list[tuple[str, int, dict]]) -> str:
    """Tokens per second of each way of embedding all texts, as a Markdown table.

    "One call" is one padded batch for ONNX Runtime and PyTorch and one packed
    batch for tinyembed; "Sorted groups" exists only for the padding engines.
    """
    sizes = {s["sorted"]["size"] for _, _, s in rows if "sorted" in s}
    size = f" of {sizes.pop()}" if len(sizes) == 1 else ""
    lines = [
        f"| Engine | Threads | One call | Sorted groups{size} | One text at a time |",
        "|---|---:|---:|---:|---:|",
    ]
    for engine, threads, s in rows:
        grouped = f"{s['sorted']['tokens_per_s']:.0f}" if "sorted" in s else "-"
        lines.append(
            f"| {engine} | {threads} | {s['batch']['tokens_per_s']:.0f} | {grouped} "
            f"| {s['single']['tokens_per_s']:.0f} |"
        )
    return "\n".join(lines)


def time_engine(
    embed,
    texts: list[str],
    n_tokens: int,
    repeat: int,
    warmup: int,
    groups: list[list[int]] | None = None,
) -> dict:
    """Times embed(list_of_texts) on each text alone and on all texts at once.

    With `groups` (from sorted_batches), also times all texts embedded group
    by group, and adds it to the summary as "sorted".
    """
    single = []
    for text in texts:
        for run in range(warmup + repeat):
            start = time.perf_counter()
            embed([text])
            if run >= warmup:
                single.append((time.perf_counter() - start) * 1000)
    batch = []
    for run in range(warmup + repeat):
        start = time.perf_counter()
        embed(texts)
        if run >= warmup:
            batch.append((time.perf_counter() - start) * 1000)
    summary = summarize(single, batch, len(texts), n_tokens, repeat)
    if groups:
        grouped = []
        for run in range(warmup + repeat):
            start = time.perf_counter()
            for group in groups:
                embed([texts[i] for i in group])
            if run >= warmup:
                grouped.append((time.perf_counter() - start) * 1000)
        median = percentile(grouped, 50)
        summary["sorted"] = {
            "size": max(len(group) for group in groups),
            "median_ms": median,
            "tokens_per_s": n_tokens / median * 1000,
        }
    return summary


def run_tinyembed(
    bench: Path, model: Path, texts: Path, threads: int, repeat: int, warmup: int
) -> dict:
    command = [
        str(bench),
        "--threads",
        str(threads),
        "--repeat",
        str(repeat),
        "--warmup",
        str(warmup),
        "--texts",
        str(texts),
        "--json",
        str(model),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def export_onnx(path: Path) -> None:
    """Exports the model's last hidden state to ONNX with PyTorch's TorchScript exporter."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL, revision=DEFAULT_REVISION)
    model = AutoModel.from_pretrained(
        DEFAULT_MODEL, revision=DEFAULT_REVISION, attn_implementation="eager"
    ).eval()

    class LastHiddenState(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    sample = tokenizer(["query: hello", "passage: hello world"], padding=True, return_tensors="pt")
    axes = {0: "batch", 1: "tokens"}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        LastHiddenState(model),
        (sample["input_ids"], sample["attention_mask"]),
        str(path),
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_axes={"input_ids": axes, "attention_mask": axes, "last_hidden_state": axes},
        opset_version=17,
        dynamo=False,
    )


def mean_pool(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean over the masked tokens, then L2 normalization (NumPy)."""
    mask = mask[..., None].astype(hidden.dtype)
    pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
    return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench", type=Path, required=True, help="tinyembed-bench program")
    parser.add_argument("--model", type=Path, default=ROOT / "models/multilingual-e5-small.temb")
    parser.add_argument(
        "--model-int8", type=Path, default=ROOT / "models/multilingual-e5-small-q8.temb"
    )
    parser.add_argument("--onnx", type=Path, default=ROOT / "models/multilingual-e5-small.onnx")
    parser.add_argument("--texts", type=Path, default=TEXTS)
    parser.add_argument("--threads", type=int, action="append", help="repeatable; default 1")
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--sorted-batch",
        type=int,
        default=4,
        help="group size for the length-sorted batches of ONNX Runtime and PyTorch",
    )
    args = parser.parse_args(argv)

    import onnxruntime as ort
    import torch
    import transformers
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel, AutoTokenizer

    texts = load_texts(args.texts)
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL, revision=DEFAULT_REVISION)
    encode = {"truncation": True, "max_length": MAX_TOKENS}
    lengths = [len(ids) for ids in tokenizer(texts, **encode)["input_ids"]]
    n_tokens = sum(lengths)
    groups = sorted_batches(lengths, args.sorted_batch)
    if not args.onnx.exists():
        export_onnx(args.onnx)
    onnx_int8 = args.onnx.with_name(args.onnx.stem + "-int8.onnx")
    if not onnx_int8.exists():
        quantize_dynamic(str(args.onnx), str(onnx_int8), weight_type=QuantType.QInt8)
    model = AutoModel.from_pretrained(DEFAULT_MODEL, revision=DEFAULT_REVISION).eval()

    rows = []
    for threads in args.threads or [1]:
        torch.set_num_threads(threads)

        def embed_torch(batch: list[str]) -> np.ndarray:
            inputs = tokenizer(batch, padding=True, return_tensors="pt", **encode)
            with torch.no_grad():
                hidden = model(**inputs).last_hidden_state
            return mean_pool(hidden.numpy(), inputs["attention_mask"].numpy())

        for name, path in (("ONNX Runtime fp32", args.onnx), ("ONNX Runtime int8", onnx_int8)):
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

            def embed_onnx(batch: list[str], session=session) -> np.ndarray:
                inputs = tokenizer(batch, padding=True, return_tensors="np", **encode)
                feed = {k: inputs[k].astype(np.int64) for k in ("input_ids", "attention_mask")}
                (hidden,) = session.run(None, feed)
                return mean_pool(hidden, inputs["attention_mask"])

            timing = time_engine(embed_onnx, texts, n_tokens, args.repeat, args.warmup, groups)
            rows.append((name, threads, timing))
        timing = time_engine(embed_torch, texts, n_tokens, args.repeat, args.warmup, groups)
        rows.append(("PyTorch fp32", threads, timing))
        for name, path in (("tinyembed fp32", args.model), ("tinyembed int8", args.model_int8)):
            if path.exists():
                result = run_tinyembed(
                    args.bench, path, args.texts, threads, args.repeat, args.warmup
                )
                rows.append((f"{name} ({result['kernels']})", threads, result))

    print(
        f"{len(texts)} texts, {n_tokens} tokens; {platform.platform()}, "
        f"{platform.processor()}; onnxruntime {ort.__version__}, torch {torch.__version__}, "
        f"transformers {transformers.__version__}"
    )
    print(format_table(rows))
    print()
    print(format_strategy_table(rows))


if __name__ == "__main__":
    main()
