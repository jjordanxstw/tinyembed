# 14. Int8 activations in the int8 matrix multiply

- Status: Accepted
- Date: 2026-12-08
- Amends: [ADR 0011](0011-int8-weights-with-group-scales.md)

## Context

[ADR 0011](0011-int8-weights-with-group-scales.md) stores the matrices as
int8 but keeps activations in float32: each block of weights is converted
to floats and multiplied with the float kernels. That saves memory, but
does no less arithmetic, so int8 models ran at the speed of float32 ones.
ONNX Runtime's dynamically quantized model, which multiplies int8
activations by int8 weights with integer instructions, embedded single texts
about three times as fast on the same laptop
([benchmarks.md](../benchmarks.md)).

Any new path must keep the properties the forward pass has: results that do
not depend on the number of threads, on how texts are batched or on how
outputs are split, and a check against the PyTorch model within the int8
tolerances.

## Decision

- **Quantize the input rows of every int8 matrix multiply.** Before the
  multiply, each input row is quantized with the weights' group size
  (64): one scale per group, its largest absolute value divided by 127, and
  values rounded to the nearest integer, halves away from zero. It is done
  once per multiply, split across threads by rows, into buffers the context
  owns.
- **Exact integer sums, then the same float steps everywhere.** For every
  output, each group's integer dot product is exact. It is converted to a
  float and scaled by the product of the two scales, and the groups are
  added in order, one operation per statement so that no compiler fuses
  them. Every kernel set computes exactly this, so the scalar, AVX2,
  AVX-VNNI and NEON versions give the same results bit for bit, and the
  kernel tests compare them with memcmp.
- **Kernels.** AVX2 multiplies 32 byte pairs at a time with `maddubs`,
  which needs one unsigned operand: |w| times x with the sign of w. AVX-VNNI
  (`vpdpbusd`, Intel since Alder Lake) has no 16-bit saturation, so it takes
  the activations as unsigned bytes, x + 128, and subtracts 128 times each
  group's weight sum, computed once per tile of four weight rows. NEON uses
  `vmull_s8` and `vpadalq_s16`. A new kernel set, `avxvnni`, is the AVX2 set
  with that multiply, chosen at run time when the CPU has AVX-VNNI.

## Alternatives considered

- **Keep float activations.** No loss of accuracy, but no gain in speed,
  which was the point of the int8 kernels.
- **One activation scale per row.** Fewer scales, but a single large value
  in a row coarsens all its other values; groups of 64 match the weights,
  so each group's scale product is one multiplication.
- **Unsigned activations with a zero point everywhere.** What AVX-VNNI uses,
  but with AVX2's `maddubs` two products of 255 x 127 overflow 16 bits.
- **Int4 weights.** Half the memory again, but a larger loss of accuracy and
  more unpacking work, for a model that already fits in 125 MiB.

## Consequences

- int8 models are faster than float32 ones: the measurements are in
  [benchmarks.md](../benchmarks.md) and
  [performance.md](../performance.md#int8-weights).
- Accuracy against PyTorch drops slightly; the int8 tolerances of the
  forward pass test did not change and still hold.
- A context of an int8 model holds the quantized input rows of the widest
  matrix: max_tokens bytes per value plus a scale per group.
- CPUs with AVX2 but without AVX-VNNI gain less: the sign trick needs two
  more instructions per 32 bytes.
