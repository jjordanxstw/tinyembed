# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-16

### Added

- An `avxvnni` kernel set, chosen at run time on x86-64 CPUs with AVX-VNNI:
  the AVX2 kernels with an int8 matrix multiply that uses `vpdpbusd`.

### Changed

- int8 models multiply int8 weights by int8 activations: the input rows of
  each int8 matrix multiply are quantized in groups of 64, and the integer
  dot products are exact, so every kernel set gives the same results
  ([ADR 0014](docs/adr/0014-int8-activations-in-the-int8-matrix-multiply.md)).
  On the benchmark laptop int8 models run about 1.6 times as fast as float32
  ones, instead of at the same speed; the lowest cosine similarity with
  PyTorch went from 0.99988 to 0.99930, within the tolerance of 0.999.
- The ONNX Runtime comparison (`tools/bench_onnx.py`) also times ONNX
  Runtime and PyTorch on texts sorted by length in groups
  (`--sorted-batch`, default 4). The benchmarks page and the README compare
  tinyembed's packed batches with that, not only with one padded call:
  ONNX Runtime fp32 in sorted groups is as fast as tinyembed within the
  noise, and its int8 model about twice as fast.

## [0.1.0] - 2026-12-07

The first release: static and shared builds for Linux (x86-64, ARM64),
macOS (ARM64) and Windows (x64) on the GitHub release page.

### Added

- C11 library skeleton with a generated version header and export macros.
- `tinyembed-cli` with `--help` and `--version`.
- CMake build with strict warnings, sanitizer and release presets, and CTest
  tests.
- CI for formatting, builds on Linux, macOS and Windows (static and shared),
  and sanitizers, plus Dependabot.
- README, architecture overview, decision records and contributing guide.
- `te_status` error codes and `te_status_string`.
- Loader for `.temb` model files (`te_model_load`, `te_model_load_from_memory`,
  `te_model_free` and accessors for the settings and tensors). It checks
  every offset, size, alignment and count before use.
- Read-only memory mapping of files on POSIX and Windows, with UTF-8 paths on
  Windows.
- `tinyembed-cli inspect`, which prints a model's settings and tensor table.
- Specification of the `.temb` format in `docs/weight-format.md`.
- Python exporter (`tools/export_model.py`) that downloads a Hugging Face
  BERT model with an XLM-RoBERTa tokenizer, such as multilingual-e5-small, at
  a pinned revision and writes a `.temb` file, with pytest tests.
- CI job that lints and tests the Python tools, including byte-for-byte
  comparison of the Python writer with the C test fixture.
- Tokenizer (`te_tokenize`, `te_token_piece`) that reproduces the Hugging Face
  tokenizer of XLM-RoBERTa models: special tokens, per-grapheme normalization
  with the SentencePiece map, whitespace and `▁` splitting, and unigram
  Viterbi segmentation. It matches transformers' `AutoTokenizer` on a Thai and
  English corpus.
- `TE_ERR_BUFFER_TOO_SMALL` status code.
- `tinyembed-cli tokenize`, which prints the token IDs and pieces of a text.
- Generators for the tokenizer's Unicode table (`tools/gen_unicode_data.py`)
  and for the expected token IDs (`tools/make_tokenizer_cases.py`), and a
  SentencePiece normalization map builder for test fixtures
  (`tools/charsmap.py`).
- `TINYEMBED_TEST_MODEL` and `TINYEMBED_REQUIRE_TEST_MODEL` CMake options for
  tests that need the exported model.
- `docs/tokenizer.md` and decision records 0005 and 0006.
- CI job that exports the real model (with the Hugging Face download cached)
  and runs the whole test suite with sanitizers, the model tests included.
- Reference generator (`tools/make_reference.py`) that runs the PyTorch model
  on Thai and English texts and saves token IDs, a sketch of every layer's
  hidden states and the embeddings to `tests/data/forward_reference.txt`;
  decision record 0007.
- Forward pass in fp32 (`src/encoder.c`, `src/kernels.c`): embeddings,
  multi-head self-attention, feed-forward blocks with exact GELU, post-layer
  norm, mean pooling and L2 normalization. It matches PyTorch on
  multilingual-e5-small to within 2e-6 on every layer and 2e-7 on the
  embeddings.
- `te_context` (`te_context_create`, `te_context_free`,
  `te_context_max_tokens`): per-thread working memory in one arena, so the
  forward pass does not allocate.
- `te_embed` and `te_embed_batch`, which truncate text to the context's limit
  (512 tokens by default) keeping `</s>`, and pack batches without padding.
- `te_hidden_states`, which returns the output of every layer for given token
  IDs.
- Tests of the kernels, of the forward pass against a double-precision
  implementation on the fixture model, and of the real model against PyTorch.
- `docs/forward-pass.md` and decision record 0008.
- `tinyembed-cli embed`, which prints the embeddings of one or more texts,
  as plain numbers or as JSON (`--json`).
- Thread pool over pthreads and Win32 threads. `te_context_set_threads` and
  `te_context_threads` choose how many threads run the forward pass (0: one
  per CPU), with identical results for any count; `embed --threads N` in the
  CLI; `TE_ERR_THREAD`; `docs/performance.md` and decision record 0009.
- `TINYEMBED_SANITIZE_THREAD` CMake option, `tsan` preset and a CI job that
  runs the tests with ThreadSanitizer.
- AVX2/FMA kernels on x86-64, chosen at run time from CPUID, and NEON kernels
  on ARM64, for the dot products of the forward pass; `te_context_kernels`
  reports the choice, `TINYEMBED_SIMD=0` forces the scalar reference, and the
  `TINYEMBED_SIMD` CMake option leaves them out. Decision record 0010.
- `tinyembed-bench`, which reports latency percentiles, tokens per second,
  load time and peak memory for single texts and a batch (text or JSON), with
  sixteen Thai and English texts in `apps/bench/texts.txt`.
- `tools/bench_onnx.py` and the `bench` dependency group, which time ONNX
  Runtime (fp32 and dynamically quantized int8), PyTorch and tinyembed on the
  same texts; `docs/benchmarks.md` with results from one laptop.
- Matrix multiplies work on cache-sized blocks of outputs, and the AVX2 and
  NEON kernels on tiles of two rows by four outputs, so that large batches
  are no longer limited by reading the weights once per token.
- int8 weights are converted to floats one cache-sized block at a time and
  multiplied with the float kernels, so the int8 model runs as fast as the
  float one instead of a third slower.
- `exp` and GELU no longer call the C library's `expf` and `erff`, which are
  slow on some platforms (MinGW): `te_exp` uses range reduction and the
  Cephes polynomial, GELU a Chebyshev approximation of `erfc`. Decision
  record 0012.
- int8 weights: format version 2 stores the word embeddings and encoder
  matrices as int8 with one float32 scale per group of columns, written by
  `export_model.py --quantize int8 [--group-size N]` (124.7 MiB instead of
  453 MiB for multilingual-e5-small) and run with scalar, AVX2 and NEON int8
  kernels. Embeddings stay within cosine similarity 0.99988 of PyTorch's.
  `make_fixture --quantize`, the `TINYEMBED_TEST_MODEL_INT8` CMake path, a CI
  step that exports and tests the int8 model, and decision record 0011.

- Examples that call tinyembed from Go (`examples/go`, cgo with pkg-config)
  and Python (`examples/python`, ctypes), and a CI job that builds and runs
  them on Linux (Go and Python) and Windows (Python).
- CMake package: `cmake --install` writes `tinyembedConfig.cmake` with the
  imported target `tinyembed::tinyembed`, a version file and a relocatable
  `tinyembed.pc` for pkg-config; `examples/cmake` uses it, and a CI job
  installs the package on Linux (static and shared) and Windows (shared),
  builds the example with `find_package` and pkg-config, and runs the
  installed CLI.
- `TINYEMBED_MAKE_VERSION`, `TINYEMBED_VERSION_NUMBER` and
  `te_version_number()` for version checks at compile time and run time.
- `docs/abi.md`, the API and ABI policy (decision record 0013), and a test
  that a shared library exports exactly the declared functions and that every
  global symbol of a static library starts with `te_`; a CI job builds a
  shared library on Linux to run it.
- Release workflow: for a version tag, it builds static and shared archives
  for Linux (x86-64 and ARM64), macOS (ARM64) and Windows (x64), tests and
  runs each, and creates a GitHub release with the archives, their SHA-256
  sums and the changelog section ([docs/releasing.md](docs/releasing.md)).
- An installed `tinyembed-cli` finds a shared library in the `lib` directory
  next to its own, even after the installation is moved.

### Fixed

- `tinyembed-cli` on Windows reads its arguments as UTF-8, so Thai and other
  non-ASCII text and paths work.

### Changed

- Before 1.0 the shared library's soname carries the minor version
  (`libtinyembed.so.0.1`), since a minor release may break the ABI.
- With AVX2, GELU and softmax run eight values at a time, with exactly the
  scalar results; on the benchmark laptop single texts embed about 30%
  faster and batches 45 to 55% faster
  ([docs/performance.md](docs/performance.md#exp-and-gelu)).

- The Python tools need Python 3.11 or newer (transformers 5 requires it).
- The `reference` dependency group of the Python tools includes PyTorch, from
  its CPU-only package index.

[Unreleased]: https://github.com/jjordanxstw/tinyembed/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/jjordanxstw/tinyembed/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/jjordanxstw/tinyembed/releases/tag/v0.1.0
