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
| Portability layer | Read-only file mapping over POSIX `mmap` and Win32 `MapViewOfFile`; the only code that calls OS APIs | `src/platform*.c` |
| Tokenizer | SentencePiece unigram tokenization that matches the Hugging Face tokenizer ([tokenizer.md](tokenizer.md)) | `src/tokenizer.c`, `src/unicode_data.c` |
| Kernels *(planned)* | Matrix multiply, layer norm, GELU, softmax; scalar first, then SIMD | |
| Encoder *(planned)* | Embedding lookup, self-attention and feed-forward blocks | |
| Pooling *(planned)* | Mean pooling over tokens, then L2 normalization | |
| Thread pool *(planned)* | Splits matrix multiplies across cores | |
| Quantization *(planned)* | int8 weights with per-row scales | |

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

- **Opaque handles:** `te_model` (immutable weights and vocabulary) and,
  later, `te_context` (per-thread scratch memory).
- **Error codes:** every fallible function returns a `te_status`; outputs go
  through pointer arguments. The codes are specific enough to tell a
  truncated file from a misaligned or overlapping tensor, and
  `te_status_string` describes each one.
- **Caller-owned output:** the caller passes the output buffer and its size.
- **Thread safety:** a loaded model is read-only and can be shared by
  threads; each thread uses its own context.
- **Symbol prefix:** every public symbol starts with `te_` or `TE_`.

## Memory

- Weights are memory-mapped and never copied.
- Activations live in one arena per context, sized from the maximum sequence
  length when the context is created.
- The forward pass does not allocate.

## Verification

Python scripts in `tools/` run the Hugging Face reference on a test corpus
and save the expected outputs in `tests/data/`. Token IDs are compared today
(`tools/make_tokenizer_cases.py`); the output of every layer and the final
embeddings follow in Phase 3 *(planned)*, so a mismatch points straight at
the layer that is wrong. Tests that need the real model are skipped without
it and required in CI
([ADR 0006](adr/0006-tests-that-need-the-real-model.md)).

| Check | Tolerance |
|---|---|
| Token IDs | Exact match |
| Per-layer activations (fp32) | Maximum absolute difference below 1e-4 |
| Final embeddings (fp32) | Cosine similarity above 0.999 |
| Final embeddings (int8) | Cosine similarity above 0.99 |

## Benchmarks *(planned)*

Reported for short sentences with batch size 1, compared with ONNX Runtime
and PyTorch on the same CPU: tokens per second, p50 and p95 latency, and peak
memory.
