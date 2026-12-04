# 4. Python tools as a uv project with few dependencies

- Status: Accepted
- Date: 2026-12-04

## Context

The exporter, and later the scripts that produce reference outputs, are
written in Python (ADR 0002 allows Python in `tools/` only). They must be
easy to run on a fresh machine, give the same `.temb` file every time, and
be testable in CI without downloading a 470 MB model.

## Decision

- `tools/` is a uv project (`pyproject.toml` with `package = false`, and a
  committed `uv.lock`). `uv run --project tools ...` creates the environment
  on first use. Dev tools (pytest, ruff) are in a dependency group.
- Runtime dependencies are only NumPy and `huggingface_hub` (for downloads
  and caching). safetensors files and SentencePiece `.model` files
  (protobuf) are read by small parsers in `tools/`, which avoids version
  conflicts with the `protobuf` and `sentencepiece` packages and keeps the
  format handling visible.
- The exporter downloads at a pinned Hugging Face commit by default
  (`--revision` overrides it), and checks the vocabulary it builds against
  the model's `tokenizer.json`.
- Tests use tiny synthetic models. Tests that need the C programs read their
  paths from `TINYEMBED_CLI` and `TINYEMBED_MAKE_FIXTURE`; they are skipped
  when these are unset, unless `TINYEMBED_REQUIRE_BINARIES=1`, which CI sets
  so they cannot be skipped there by mistake.

## Alternatives considered

- **PEP 723 inline metadata per script.** Simple for one script, but the
  exporter, its format module and its tests share code and dependencies, and
  pytest and ruff need a project anyway.
- **The `safetensors`, `protobuf` and `sentencepiece` packages.** Less code
  to write, but more dependencies, and generated `_pb2` modules have broken
  with new `protobuf` releases before. The parsers needed are small (only a
  few fields of each format) and are tested on hand-built inputs.
- **PyTorch and transformers for export.** Not needed to copy weights, and a
  multi-gigabyte install. They may be used later for reference outputs, in
  their own dependency group.

## Consequences

- Exports are reproducible: same revision, same bytes.
- A new checkpoint format (for example sharded safetensors) needs code in
  the exporter rather than a library upgrade.
- Contributors need uv to run the tools; the C library and its tests do not.
