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
    is `export_model.py --quantize int8`: int8 weights
    ([ADR 0011](adr/0011-int8-weights-with-group-scales.md)) multiplied by
    activations quantized to int8 on the fly
    ([ADR 0014](adr/0014-int8-activations-in-the-int8-matrix-multiply.md)).

## Example results

Machine and settings: Intel Core i5-12500H laptop (4 performance cores with
Hyper-Threading and 8 efficiency cores), 16 GB of RAM, Windows 11. Every run
was pinned to the 8 logical processors of the performance cores. tinyembed
was built with MinGW-w64 GCC 11.2 at `-O3` and used its `avxvnni` kernel
set: the AVX2 kernels with the AVX-VNNI int8 matrix multiply. ONNX
Runtime 1.32.0, PyTorch 2.15.0 (CPU), transformers 5.26.0, Python 3.13.
Measured on 2026-12-08, with int8 activations.

| Engine | Threads | Single text p50 (ms) | p95 (ms) | Single tokens/s | Batch (ms) | Batch tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| ONNX Runtime fp32 | 1 | 13.5 | 59.3 | 1876 | 1003 | 574 |
| ONNX Runtime int8 | 1 | 6.6 | 26.5 | 4412 | 475 | 1212 |
| PyTorch fp32 | 1 | 21.2 | 69.3 | 1423 | 1043 | 552 |
| tinyembed fp32 | 1 | 16.2 | 98.5 | 1324 | 393 | 1466 |
| tinyembed int8 | 1 | 9.7 | 66.6 | 2171 | 249 | 2318 |
| ONNX Runtime fp32 | 8 | 7.4 | 21.6 | 3906 | 332 | 1738 |
| ONNX Runtime int8 | 8 | 4.6 | 24.1 | 4524 | 160 | 3590 |
| PyTorch fp32 | 8 | 10.9 | 27.5 | 2764 | 319 | 1806 |
| tinyembed fp32 | 8 | 9.7 | 34.4 | 3109 | 133 | 4328 |
| tinyembed int8 | 8 | 7.5 | 23.8 | 3956 | 83 | 6910 |

The same 16 texts embedded three ways, in tokens per second: in one call
(padded for ONNX Runtime and PyTorch, packed for tinyembed), in
length-sorted groups of four, and one text at a time (the single-text
column above):

| Engine | Threads | One call | Sorted groups of 4 | One text at a time |
|---|---:|---:|---:|---:|
| ONNX Runtime fp32 | 1 | 574 | 1597 | 1876 |
| ONNX Runtime int8 | 1 | 1212 | 3557 | 4412 |
| PyTorch fp32 | 1 | 552 | 1452 | 1423 |
| tinyembed fp32 | 1 | 1466 | - | 1324 |
| tinyembed int8 | 1 | 2318 | - | 2171 |
| ONNX Runtime fp32 | 8 | 1738 | 4833 | 3906 |
| ONNX Runtime int8 | 8 | 3590 | 9791 | 4524 |
| PyTorch fp32 | 8 | 1806 | 3903 | 2764 |
| tinyembed fp32 | 8 | 4328 | - | 3109 |
| tinyembed int8 | 8 | 6910 | - | 3956 |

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

Before int8 activations, when int8 weights were converted to floats for the
float kernels, tinyembed int8 ran at 1,147 single and 1,280 batch tokens per
second on one thread and 2,527 and 3,641 on eight, in a run made the same
day; it now runs at 2,171 and 2,318, and 3,956 and 6,910.

## Reading the results

- **One text at a time, ONNX Runtime is faster, but no longer by much
  at int8.** Its fp32 model processes 1.4 times as many tokens per second
  as tinyembed's fp32 on one thread and 1.3 times on eight. Its int8 model is
  twice as fast as tinyembed int8 on one thread, and 1.14 times on eight,
  with the same 95th percentile there. tinyembed int8 is faster than ONNX
  Runtime fp32 on single texts. The gap is widest on long texts (p95):
  ONNX Runtime's matrix kernels are better tuned than tinyembed's tiles.
- **Packing beats one padded call, but not a caller who sorts.** One
  padded call makes ONNX Runtime and PyTorch compute 16 x 137 = 2,192
  positions for 576 real tokens, and tinyembed's packed batch is about 2.5
  times as fast as that. Sorted by length in groups of four, the padding
  mostly disappears: ONNX Runtime fp32 then runs 9 to 12% faster than
  tinyembed fp32 (1,597 against 1,466 tokens per second on one thread,
  4,833 against 4,328 on eight), close to the 10 to 20% that runs vary on
  this laptop, and ONNX Runtime int8 1.4 to 1.5 times as fast as tinyembed
  int8 (9,791 against 6,910 on eight threads). Packing saves the caller the
  sorting; it does not make the model itself faster.
- **tinyembed int8 is about 1.6 times as fast as its fp32.** The input rows
  of each matrix multiply are quantized to int8 too, and with AVX-VNNI one
  instruction multiplies and adds four byte pairs
  ([performance.md](performance.md#int8-weights)). It also saves memory: a
  file 3.6 times smaller, half the peak memory here. On a CPU with AVX2 but
  without AVX-VNNI, the int8 matrix multiply is only about 1.15 times as
  fast as the float one.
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
