# Benchmarks

How fast tinyembed embeds text compared with ONNX Runtime and PyTorch on
the same machine, the same texts and the same thread counts. These are
measurements on one laptop, not a general claim: rerun them on your own
hardware with the commands below.

## What is measured

- **Texts:** the 16 texts of `apps/bench/texts.txt`, eight short queries and
  eight passages in Thai, English and mixed Thai-English, 576 tokens in all
  (10 to 137 tokens each).
- **End to end:** every engine goes from text to normalized embedding:
  tokenization, the model, mean pooling and L2 normalization. tinyembed does
  all of it in C; for ONNX Runtime and PyTorch, tokenization is the Hugging
  Face fast tokenizer called from Python, and pooling is NumPy or PyTorch.
- **Single text:** each text is embedded alone, 10 timed runs after 2
  untimed ones; the table gives the median (p50) and 95th percentile (p95)
  over all 160 calls, and tokens per second over their total time.
- **Batch:** all 16 texts in one call, 10 timed runs; the table gives the
  median. ONNX Runtime and PyTorch pad every text to the longest one (137
  tokens), as `tokenizer(..., padding=True)` does; tinyembed packs the texts
  without padding (`te_embed_batch`, [ADR 0008](adr/0008-contexts-and-packed-batches.md)).
- **Sorted groups:** for ONNX Runtime and PyTorch, all 16 texts again,
  sorted by length and sent in groups of four, so that each group is padded
  only to its own longest text. This is how a careful caller avoids most of
  the padding (sentence-transformers also sorts texts by length before it
  makes batches), and it is the fair comparison for tinyembed's packed
  batch.
- **Engines:**
  - ONNX Runtime fp32: the model exported to ONNX (opset 17) with PyTorch's
    TorchScript exporter, run with the CPU execution provider and all graph
    optimizations.
  - ONNX Runtime int8: the same ONNX model after
    `onnxruntime.quantization.quantize_dynamic` (int8 weights and dynamically
    quantized int8 activations, with integer matrix kernels).
  - PyTorch fp32: `AutoModel` in eval mode with `torch.no_grad()`.
  - tinyembed fp32 and int8: `tinyembed-bench` on the `.temb` exports; int8
    is `export_model.py --quantize int8` (int8 weights, float activations,
    [ADR 0011](adr/0011-int8-weights-with-group-scales.md)).

## Example results

Machine and settings: Intel Core i5-12500H laptop (4 performance cores with
Hyper-Threading and 8 efficiency cores), 16 GB of RAM, Windows 11. Every run
was pinned to the 8 logical processors of the performance cores. tinyembed
was built with MinGW-w64 GCC 11.2 at `-O3` and used its AVX2 kernels. ONNX
Runtime 1.32.0, PyTorch 2.15.0 (CPU), transformers 5.26.0, Python 3.13.
Measured on 2026-12-08 with the AVX2 GELU and softmax
([performance.md](performance.md#exp-and-gelu)).

| Engine | Threads | Single text p50 (ms) | p95 (ms) | Single tokens/s | Batch (ms) | Batch tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| ONNX Runtime fp32 | 1 | 15.3 | 58.1 | 1874 | 999 | 577 |
| ONNX Runtime int8 | 1 | 7.8 | 27.2 | 3942 | 480 | 1201 |
| PyTorch fp32 | 1 | 21.3 | 68.7 | 1433 | 1045 | 551 |
| tinyembed fp32 | 1 | 18.6 | 102.5 | 1318 | 387 | 1488 |
| tinyembed int8 | 1 | 23.9 | 113.5 | 1147 | 450 | 1280 |
| ONNX Runtime fp32 | 8 | 7.8 | 22.8 | 3708 | 351 | 1640 |
| ONNX Runtime int8 | 8 | 4.4 | 13.9 | 6722 | 169 | 3407 |
| PyTorch fp32 | 8 | 11.6 | 27.1 | 2666 | 360 | 1600 |
| tinyembed fp32 | 8 | 10.2 | 37.2 | 2707 | 134 | 4310 |
| tinyembed int8 | 8 | 10.3 | 42.2 | 2527 | 158 | 3641 |

The same 16 texts embedded three ways, in tokens per second: in one call
(padded for ONNX Runtime and PyTorch, packed for tinyembed), in
length-sorted groups of four, and one text at a time (the single-text
column above):

| Engine | Threads | One call | Sorted groups of 4 | One text at a time |
|---|---:|---:|---:|---:|
| ONNX Runtime fp32 | 1 | 577 | 1620 | 1874 |
| ONNX Runtime int8 | 1 | 1201 | 3570 | 3942 |
| PyTorch fp32 | 1 | 551 | 1451 | 1433 |
| tinyembed fp32 | 1 | 1488 | - | 1318 |
| tinyembed int8 | 1 | 1280 | - | 1147 |
| ONNX Runtime fp32 | 8 | 1640 | 4600 | 3708 |
| ONNX Runtime int8 | 8 | 3407 | 8128 | 6722 |
| PyTorch fp32 | 8 | 1600 | 3736 | 2666 |
| tinyembed fp32 | 8 | 4310 | - | 2707 |
| tinyembed int8 | 8 | 3641 | - | 2527 |

Peak memory of `tinyembed-bench` over a whole run (one thread): 102 MiB
with the fp32 file (453 MiB) and 48 MiB with the int8 file (125 MiB). The
files are memory-mapped, so only the parts that are used are read; loading
takes about 10 ms.

Before the AVX2 GELU and softmax, the same build of `tinyembed-bench` run
back to back on the same machine gave 996 single and 930 batch tokens per
second on one thread (now 1314 and 1458), and 1895 and 2795 on eight (now
2448 and 4064): about 30% more on single texts and 45 to 55% more on the
batch. The first version of this page, measured on 2026-12-05, had tinyembed
fp32 at 990 single and 1086 batch tokens per second on one thread.

## Reading the results

- **One text at a time, ONNX Runtime is faster.** Its fp32 model processes
  about 1.4 times as many tokens per second as tinyembed's on one thread and
  1.4 times on eight; its int8 model, whose matrix multiplies run on int8
  activations, about 3 times on one thread. The gap is widest on long texts (p95):
  ONNX Runtime's matrix kernels are better tuned than tinyembed's tiles.
  With eight threads, tinyembed fp32 is faster than PyTorch on single texts.
- **Packing beats one padded call, but not a caller who sorts.** One
  padded call makes ONNX Runtime and PyTorch compute 16 x 137 = 2,192
  positions for 576 real tokens, and tinyembed's packed batch is about 2.6
  times as fast as that. Sorted by length in groups of four, the padding
  mostly disappears: ONNX Runtime fp32 then runs 7 to 9% faster than
  tinyembed fp32 (1,620 against 1,488 tokens per second on one thread,
  4,600 against 4,310 on eight), which is within the 10 to 20% that runs
  vary on this laptop. ONNX Runtime int8 in sorted groups is about twice as
  fast as tinyembed. Packing saves the caller the sorting; it does not make
  the model itself faster.
- **tinyembed int8 runs at the speed of tinyembed fp32.** Its weights are
  converted to floats one cache-sized block at a time
  ([performance.md](performance.md#int8-weights)); it saves memory (a file
  3.6 times smaller, half the peak memory here), not time.
- **Threads help batches more than single texts.** A 20-token text gives
  each of eight threads very little work per step, and waking the threads
  costs microseconds per step.
- **Variation:** repeated runs on this laptop differ by 10 to 20%, more
  without pinning, because of the hybrid cores, power management and
  background work. Differences smaller than that are not meaningful. The
  Python engines also pay for tokenization and pooling in Python, about a
  tenth of a millisecond per call.

## Running the benchmarks

Build `tinyembed-bench` in Release, export both models, then run the
comparison script, which exports the ONNX model and its int8 copy to
`models/` on first use:

```bash
cmake --preset release && cmake --build --preset release
uv run --project tools tools/export_model.py --output models/multilingual-e5-small.temb
uv run --project tools tools/export_model.py --quantize int8 --output models/multilingual-e5-small-q8.temb
uv run --project tools --group bench tools/bench_onnx.py \
    --bench build/release/bin/tinyembed-bench --threads 1 --threads 8
```

`--sorted-batch N` sets the group size of the sorted groups (default 4).

`tinyembed-bench` also runs on its own, with `--threads`, `--repeat`,
`--texts FILE` and `--json`:

```bash
./build/release/bin/tinyembed-bench --threads 4 --texts apps/bench/texts.txt models/multilingual-e5-small.temb
```

On a hybrid CPU, pin the processes to one kind of core (on Windows, with
the process's processor affinity; on Linux, with `taskset`) and compare
runs made the same way.
