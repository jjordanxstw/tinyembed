# Architecture

Parts marked *(planned)* do not exist yet. Open decisions are tracked as
proposed ADRs in [adr/](adr/).

## Goals

1. Produce the same embeddings as the reference PyTorch model, within a
   tight tolerance.
2. Run on CPUs only, with no dependencies beyond the C standard library.
3. Be fast enough to matter: competitive with ONNX Runtime for single
   sentences on a laptop.
4. Be easy to call from other languages through a small, stable C API.

## Non-goals

- Training or fine-tuning
- GPU support (for now)
- A general-purpose tensor library. Only what encoder models need is built.

## Components

```text
  text --> tokenizer --> token IDs --> encoder forward pass --> pooling --> L2 normalize --> vector
                            ^                   ^
                            |                   |
                 vocabulary (from file)   weights (memory-mapped from file)
```

| Component | Responsibility | Source |
|---|---|---|
| Loader | Memory-maps the weight file and validates its header, tensor table, alignment and vocabulary | `src/model.c` |
| Portability layer | Read-only file mapping over POSIX `mmap` and Win32 `MapViewOfFile`, and threads, mutexes and condition variables over pthreads and Win32; the only code that calls OS APIs | `src/platform*.c` |
| Tokenizer | SentencePiece unigram tokenization that matches the Hugging Face tokenizer ([tokenizer.md](tokenizer.md)) | `src/tokenizer.c`, `src/unicode_data.c` |
| Kernels | Matrix multiply with transposed weights, layer norm, exact GELU, softmax, L2 normalization; scalar reference plus AVX2/FMA and NEON versions of the hot loops, chosen at run time | `src/kernels*.c` |
| Encoder | Contexts and their arena, embedding lookup, self-attention and feed-forward blocks, packed batches ([forward-pass.md](forward-pass.md)) | `src/encoder.c` |
| Pooling | Mean pooling over each text's tokens, then L2 normalization | `src/encoder.c` |
| Thread pool | Runs each step of the forward pass as a parallel loop over threads of the portability layer ([performance.md](performance.md)) | `src/thread_pool.c` |
| Quantization | int8 matrix weights with one scale per group of columns, multiplied by float activations ([performance.md](performance.md)) | `src/kernels*.c`, `tools/export_model.py` |

Offline tools, written in Python and never used at runtime, live in
`tools/`. The exporter (`tools/export_model.py`) converts a Hugging Face
checkpoint into a `.temb` file; see
[ADR 0004](adr/0004-python-tools-as-a-uv-project.md). Generators there
produce the Unicode table of the tokenizer and the expected outputs of the
tests, which are committed.

## Weight file

One `.temb` file holds a model's hyperparameters, weights and tokenizer
vocabulary: a 128-byte header, a table of named tensors, and the tensor data,
each tensor 64-byte aligned so it can be used straight from the memory map.
[weight-format.md](weight-format.md) specifies the layout and every check
the loader makes. A model can also be loaded from a buffer that is already
in memory (`te_model_load_from_memory`), which the tests use and which allows
embedding a model in a program.

## API design

- **Opaque handles:** `te_model` (immutable weights and vocabulary) and
  `te_context` (per-thread scratch memory for the forward pass,
  [ADR 0008](adr/0008-contexts-and-packed-batches.md)).
- **Error codes:** every fallible function returns a `te_status`; outputs go
  through pointer arguments. The codes are specific enough to tell a
  truncated file from a misaligned or overlapping tensor, and
  `te_status_string` describes each one.
- **Caller-owned output:** the caller passes the output buffer and its size.
- **Thread safety:** a loaded model is read-only and can be shared by
  threads; each thread uses its own context.
- **Symbol prefix:** every public symbol starts with `te_` or `TE_`, and
  every global symbol of the library starts with `te_`.
- **Stability:** [abi.md](abi.md) says what each release may change; the
  build checks the exported symbols against the header.
- **Other languages:** the API uses only C types, opaque handles and
  caller-owned buffers, so it binds directly with cgo and ctypes
  (`examples/go`, `examples/python`); options are setter functions rather
  than structs to fill in.

## Memory

- Weights are memory-mapped and never copied.
- Activations live in one arena per context, sized from the maximum sequence
  length when the context is created (about 15 KiB per token for
  multilingual-e5-small).
- The forward pass does not allocate. Tokenization still does.

## Verification

Python scripts in `tools/` run the Hugging Face reference on a test corpus
and save the expected outputs in `tests/data/`: token IDs
(`tools/make_tokenizer_cases.py`), and a sketch of every layer's hidden
states plus the final embeddings (`tools/make_reference.py`,
[ADR 0007](adr/0007-reference-outputs-for-the-forward-pass.md)), so a
mismatch points straight at the layer that is wrong. Tests that need the
real model are skipped without it and required in CI
([ADR 0006](adr/0006-tests-that-need-the-real-model.md)).

| Check | Tolerance |
|---|---|
| Token IDs | Exact match |
| Per-layer hidden states (fp32) | Absolute difference below 5e-5 (measured: 1.6e-6) |
| Final embeddings (fp32) | Cosine similarity above 0.999999, values within 5e-6 |
| Final embeddings (int8 weights) | Cosine similarity above 0.999 (measured: 0.99988) |

## Benchmarks

`tinyembed-bench` (`apps/bench/`) reports p50 and p95 latency for single
texts, tokens per second for single texts and a batch, load time and peak
memory; `tools/bench_onnx.py` runs ONNX Runtime and PyTorch on the same texts
and thread counts. Results and how to read them are in
[benchmarks.md](benchmarks.md).
