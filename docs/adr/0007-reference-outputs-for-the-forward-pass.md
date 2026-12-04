# 7. Commit compact PyTorch reference outputs for the forward pass

- Status: Accepted
- Date: 2026-12-04

## Context

The forward pass must match PyTorch layer by layer, so the tests need the
reference model's outputs: the hidden states after the embeddings and after
each of the 12 encoder blocks, and the final embedding. Producing them needs
transformers and PyTorch. Even the CPU-only PyTorch wheel is about 200 MB to
download and install, and the default CI jobs (five builds, sanitizers,
formatting, Python tools) should stay light. The tests that need the real
model already run in one CI job
([ADR 0006](0006-tests-that-need-the-real-model.md)).

Keeping every value is too much to commit: one 12-token text has
13 x 12 x 384 = 59,904 hidden-state values, and a text at the 512-token
limit 2.5 million.

## Decision

- `tools/make_reference.py` runs the model with transformers and PyTorch
  (CPU, float32, eager attention, one thread) at the exporter's pinned
  revision. PyTorch is in the optional `reference` dependency group, from
  PyTorch's CPU-only package index. All texts run as one padded batch with an
  attention mask and truncation to 512 tokens, the way embeddings are usually
  computed; the script checks that each text alone gives the same embedding
  within 1e-5, and that position IDs start at 0.
- The script writes `tests/data/forward_reference.txt` (about 80 KB), which
  is committed. For each of eight Thai, English and mixed texts it holds the
  token IDs and the full 384-value embedding. For four of them it also holds
  a **sketch** of every hidden state: for each token, the L2 norm of its
  vector and its values at four evenly spaced dimensions. The norm depends
  on every dimension, and the sampled values fall in different attention
  heads, so a wrong layer still shows up in the sketch, and the first layer
  that differs locates the bug. One text is longer than 512 tokens and checks
  truncation.
- The C test reads this file and compares it with the real model, so CI
  needs neither Python nor PyTorch to check the forward pass. The file
  records the transformers and PyTorch versions; a pytest test checks that it
  matches the list of texts in the script.

## Alternatives considered

- **Generate the reference in the real-model CI job.** No large file in git,
  and every value could be compared. But it adds PyTorch to CI, couples the C
  tests to a Python environment, and the result can change with a PyTorch
  release without any commit showing it.
- **Commit every hidden state for one short text.** Exact layer-by-layer
  comparison, but about 240 KB in binary for a 12-token text, for one input
  only.
- **Commit only final embeddings.** Smallest, but a mismatch would not say
  which layer is wrong.

## Consequences

- The default CI stays as it is; the real-model job reads a text file.
- Changing the texts or the model revision means running the script with
  the `reference` group and committing the new file; the diff shows what
  changed.
- A sketch cannot catch an error that leaves both the norm and the sampled
  values of every token unchanged. The full embedding comparison and the
  tests on a synthetic model, which compare every value with an independent
  implementation, cover the rest.
