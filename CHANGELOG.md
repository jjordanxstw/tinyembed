# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

### Changed

- The Python tools need Python 3.11 or newer (transformers 5 requires it).
- The `reference` dependency group of the Python tools includes PyTorch, from
  its CPU-only package index.
