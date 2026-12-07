# 11. int8 weights with one scale per group, in format version 2

- Status: Accepted
- Date: 2026-12-05
- Amended by: [ADR 0014](0014-int8-activations-in-the-int8-matrix-multiply.md)
  (activations are quantized too)

## Context

The exported multilingual-e5-small is 453 MiB, 366 MiB of it the word
embedding matrix (250,037 x 384 floats). Each forward pass also reads all
21 million encoder weights, which for a short text is more memory traffic
than arithmetic. Phase 4 adds int8 quantization; it must stay close to the
float32 reference and be checked against it like the rest of the forward
pass.

## Decision

- **Weights only.** The word embeddings and the six matrices of each encoder
  block are stored as int8; biases, layer norms and the small position and
  token type embeddings stay float32, and activations stay float32. Kernels
  convert int8 weights to floats a block at a time.
- **Symmetric groups.** Each group of `G` columns of a row has one float32
  scale, `max(|w|) / 127`, and stores `round(w / scale)` with ties to even.
  The default `G` is 64: in a PyTorch simulation on twelve texts the lowest
  embedding cosine similarity was 0.9992 with one scale per row and 0.99988
  with groups of 64, close to the 0.99990 of groups of 32, for 6% of extra
  space.
- **Format version 2.** A quantized matrix keeps its name and shape with dtype
  `i8`, and an `f32` tensor `<name>.scale` (rows x groups) holds its scales.
  Files with int8 weights declare version 2, so older readers reject them as
  an unsupported version; files without them are still written as version 1,
  byte for byte as before. The loader checks the scale shapes and that every
  scale is finite and not negative.
- **Checked like float32.** The C fixture builder quantizes exactly as the
  exporter does (a pytest test compares the files byte for byte); the fixture
  forward test compares int8 models with a double-precision reference on the
  dequantized weights; the real-model job exports an int8 model and compares
  it with the float32 PyTorch outputs at looser, documented tolerances.

## Alternatives considered

- **int8 activations too (W8A8).** Integer dot products (`VPDPBUSD`,
  `SDOT`) would be faster, but every layer would need activation scales,
  usually from calibration data, and accuracy would depend on that data.
- **Asymmetric (zero-point) quantization.** Fits skewed weight
  distributions better, but needs a zero point per group and an extra term in
  every dot product; transformer weights are close to symmetric.
- **New dtypes for packed blocks (as in GGUF's Q8_0).** One tensor instead of
  two, but a format of its own to specify and validate; separate `i8` and
  `f32` tensors reuse what the loader already checks.

## Consequences

- The exported file is 124.7 MiB. Embeddings differ from PyTorch's by up to
  4e-3 per value (cosine similarity at least 0.99988 on the test texts).
- Speed is about the same as with float32 weights: the kernels convert one
  cache-sized block of weights at a time to floats and reuse the float
  multiply (`docs/benchmarks.md`).
- Another weight type (int4, float16) can follow the same pattern: a dtype
  for the values, a scale tensor, and a format version that declares it.
