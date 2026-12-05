# 10. SIMD kernels chosen at run time, with the scalar code as reference

- Status: Accepted
- Date: 2026-12-05

## Context

Almost all of the forward pass is dot products: the matrix multiplies and
the attention scores. A scalar loop with one accumulator does about two
floating-point operations per cycle; AVX2 with FMA on x86-64 and NEON on
ARM64 can do many times that. A binary built for generic x86-64 must still
run on CPUs without AVX2, and the scalar code is what the forward pass was
checked with (ADR 0007).

SIMD code sums in a different order and fuses multiplies and adds, so its
results differ from the scalar ones by rounding. Some tests compare results
bit for bit: batched against single texts, and any thread count against one
thread.

## Decision

- The hot kernels (dot product, matrix multiply with transposed weights,
  axpy) form a table, `te_kernels`. There are three: scalar (`kernels.c`),
  AVX2 with FMA (`kernels_avx2.c`, compiled with `-mavx2 -mfma` or
  `/arch:AVX2`) and NEON (`kernels_neon.c`). Layer norm, softmax and GELU
  stay scalar: they are a small share of the work and use `erf` and `exp`.
- Each context picks a table when it is created. On x86-64 the AVX2 table is
  used if CPUID reports AVX2 and FMA and XGETBV shows that the operating
  system saves the AVX registers; on ARM64 NEON is always present. The
  environment variable `TINYEMBED_SIMD=0` forces the scalar table, and
  `te_context_kernels` reports the choice. The CMake option `TINYEMBED_SIMD`
  leaves the SIMD files out of the build.
- Within one table every dot product is summed in one fixed order, whether
  it is computed alone or as one of a block of four outputs. Splitting the
  outputs of a matrix multiply between threads therefore never changes a
  result, and the bit-for-bit tests keep holding with any table.
- The scalar table stays the reference: CTest runs the fixture and
  real-model forward tests a second time with `TINYEMBED_SIMD=0`, and the
  kernel test compares every SIMD kernel with it.

## Alternatives considered

- **Compile everything for AVX2.** Simplest and fastest, but the binary
  would crash with an illegal instruction on older x86-64 CPUs.
- **Compiler auto-vectorization.** Compilers do not reorder a floating-point
  sum without `-ffast-math`, which would also change the rest of the code.
- **Function attributes (`__attribute__((target("avx2")))`).** No per-file
  build flags, but MSVC has no equivalent, so the code would need two ways
  of being built.

## Consequences

- Results depend on the table: SIMD and scalar embeddings agree to about
  1e-7, well inside the tolerances of `docs/forward-pass.md`, but not bit for
  bit. Comparing embeddings across machines should use a tolerance.
- macOS on Apple silicon and Linux on ARM64 use NEON; the macOS CI job tests
  it. Windows on ARM64 is untested.
- int8 kernels (Phase 4) can be added to the same table.
