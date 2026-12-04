# 3. Flat, memory-mappable weight file format

- Status: Accepted
- Date: 2026-12-04

## Context

Model weights are published on Hugging Face as safetensors files, with the
tokenizer in separate files. Reading safetensors in C needs a JSON parser for
its header, and the tokenizer files need one too. We want loading to be fast,
simple and easy to validate.

## Decision

A Python exporter in `tools/` converts a Hugging Face model into one `.temb`
file:

- A fixed-size header: magic bytes `TEMB`, format version and model
  hyperparameters (layers, hidden size, heads, vocabulary size, maximum
  sequence length).
- A tensor table: name, data type, shape and byte offset for each tensor.
- Tensor data aligned to 64 bytes, so tensors can be used straight from the
  memory map.
- The tokenizer vocabulary and scores in the same file.
- Little-endian throughout.

## Alternatives considered

- **Read safetensors directly.** No export step, but it needs a JSON parser
  in C and the tokenizer still comes from separate files.
- **GGUF.** Works with llama.cpp tooling, but the specification covers far
  more than an encoder needs. It could be added later as an import path.

## Consequences

- One self-contained file per model.
- The exporter and the loader must change together; the format version guards
  against mismatches.
- The loader must validate every offset and size before use, which makes it a
  good target for fuzzing later.

## Implementation

[docs/weight-format.md](../weight-format.md) specifies version 1. The
tokenizer data is stored as named tensors (`tokenizer.*`) in the same table
as the weights, so one set of bounds, alignment and overlap checks covers
everything in the file.
