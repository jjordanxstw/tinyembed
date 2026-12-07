# Performance

Phase 4 makes the forward pass of [forward-pass.md](forward-pass.md)
faster, and adds int8 weights. This page describes how, and what each part
does and does not change in the results. Measured speeds, and a comparison
with ONNX Runtime and PyTorch, are in [benchmarks.md](benchmarks.md).

## Threads

`te_context_set_threads(ctx, n)` runs the forward pass of a context on `n`
threads, the caller included; `0` means one thread per logical CPU. A new
context uses one thread. `tinyembed-cli embed --threads N` sets it from the
command line.

The pool (`src/thread_pool.c`, over the portability layer in
`src/platform_*.c`) runs one parallel loop at a time. Each step of the
forward pass is such a loop over independent items:

| Step | Items |
|---|---|
| Linear layers (Q, K, V, attention output, feed-forward) | output columns |
| Attention | (head, row) pairs: one query row of one head each |
| GELU | token rows |
| Residual add and layer norm | token rows |

The items are split into one contiguous range per thread, the same way on
every call, and the calling thread takes the first range. Each item is
computed with the same operations in the same order whatever thread runs
it, so **the results are identical, bit for bit, for any thread count**.
`tests/test_forward.c` checks this for 1, 2, 3, 7 and 64 threads, and the
real-model test compares a batch on all CPUs with one thread. The design is
recorded in [ADR 0009](adr/0009-thread-pool-with-static-ranges.md).

Tokenization, the embedding lookup and pooling stay on the calling thread.
Each parallel step wakes the workers through a condition variable, which
costs a few microseconds, so very short texts gain less than long ones.

## SIMD kernels

The dot product, the matrix multiply with transposed weights, the axpy
of attention, GELU and softmax have SIMD versions, chosen per context when
it is created ([ADR 0010](adr/0010-simd-kernels-with-runtime-dispatch.md)):

| Kernels | Where | When |
|---|---|---|
| `avxvnni` | `src/kernels_avx2.c`, `src/kernels_avxvnni.c` | x86-64 with AVX2 and AVX-VNNI: the AVX2 set with an AVX-VNNI int8 matrix multiply |
| `avx2` | `src/kernels_avx2.c` | x86-64, if CPUID reports AVX2 and FMA and the OS saves AVX registers |
| `neon` | `src/kernels_neon.c` | ARM64 (always) |
| `scalar` | `src/kernels.c` | otherwise, or when `TINYEMBED_SIMD=0` is set |

`te_context_kernels(ctx)` returns the name.

Every matrix multiply, scalar or SIMD, works on blocks of outputs whose
weight rows fill about 128 KiB, and passes every input row through a block
before moving to the next, so a weight is read from memory once per block
rather than once per token. Without this, a 500-token batch reads each
1536 x 384 matrix 500 times and is limited by memory bandwidth. Inside a
block the AVX2 and NEON kernels compute tiles of two rows by four outputs
(eight independent FMA accumulators, enough to keep both FMA units of a core
busy), or one row by eight outputs for a single token. Every output, in a
tile or alone, is summed the same way as the plain dot product (one
accumulator over the blocks of 8 or 4 values in order), so splitting outputs
between threads does not change results.

SIMD sums in a different order than the scalar loop and uses fused
multiply-add, so results differ by rounding. On the real-model comparison
the AVX2 kernels are as close to PyTorch as the scalar ones (largest
difference 1.5e-6 on hidden states and 1.4e-7 on embeddings, against 1.6e-6
and 1.7e-7). The scalar kernels remain the reference: CTest runs the forward
tests a second time with `TINYEMBED_SIMD=0`.

## exp and GELU

GELU (1,536 values per token per layer) and the softmax of attention
(`T` values per query per head) need `erf` and `exp`. The C library's
versions differ a lot in speed: on the i5-12500H, `erff` takes 51 ns and
`expf` 34 ns with MinGW-w64, against 8.4 and 2.3 ns with glibc. With
MinGW, GELU alone cost about 0.9 ms per token, as much as the matrix
multiplies.

tinyembed therefore computes them itself
([ADR 0012](adr/0012-exp-and-erf-without-the-c-library.md)): `te_exp`
reduces the argument to `|r| <= ln(2)/2` and evaluates the degree-6
polynomial of Cephes' `expf` (largest relative error 7.9e-8 over its range),
and GELU evaluates `erfc` with the Chebyshev approximation of *Numerical
Recipes* through `te_exp` (error below 1.8e-7 |x|). The real-model
comparison with PyTorch is unchanged (largest difference 1.4e-6 on hidden
states, 1.4e-7 on embeddings), and on Windows a single thread runs about
twice as fast. The kernel test checks both functions against double
precision over their whole range.

With AVX2, GELU and the exponentials of softmax run eight values at a time
(`gelu` and `softmax` in `te_kernels`). Unlike the dot products, they give
exactly the scalar results: each lane performs the same multiplications,
additions and division in the same order, without fused multiply-add, and
the softmax sum is still added up in order in double precision. The kernel
test compares them with the scalar functions bit for bit, edge cases
included (underflow, overflow, signed zeros). On the i5-12500H this made
the benchmark about 30% faster on single texts and 45 to 55% faster on the
batch, with one thread or eight ([benchmarks.md](benchmarks.md)): with
MinGW, the element-wise work had taken a quarter to a third of the time.
ARM64 uses the scalar versions.

## int8 weights

`tools/export_model.py --quantize int8` stores the word embeddings and the
six matrices of every encoder block as int8, with one float32 scale per group
of 64 columns (`--group-size` changes it), in a format version 2 file
([weight-format.md](weight-format.md#quantized-weights),
[ADR 0011](adr/0011-int8-weights-with-group-scales.md)). Biases, layer norms
and the position and token type embeddings stay float32. For
multilingual-e5-small the file shrinks from 453 MiB to 124.7 MiB, most of it
the vocabulary's embedding matrix.

The matrix multiply works on integers
([ADR 0014](adr/0014-int8-activations-in-the-int8-matrix-multiply.md)).
Before each int8 matrix multiply, its input rows are quantized the same
way, in groups of 64 with one scale per group, split across threads by
rows. Each output then adds up, group by group, the exact integer dot
product times the two scales. The integer sums are exact and the float
steps run one at a time in a fixed order, so the scalar, AVX2, AVX-VNNI and
NEON kernels give the same results bit for bit, and thread counts and
batching still do not change results. A word embedding is converted back to
floats when it is looked up.

- **AVX2** has no instruction that multiplies signed bytes by signed bytes:
  `maddubs` takes one unsigned operand, so it multiplies |w| by x with the
  sign of w, then `madd` widens the pairs to 32 bits.
- **AVX-VNNI** (`vpdpbusd`, Intel since Alder Lake) multiplies four byte
  pairs and adds them to a 32-bit lane in one instruction, without 16-bit
  saturation. It takes the activations as unsigned bytes, x + 128, and
  subtracts 128 times each group's weight sum, computed once per tile of
  four weight rows. The `avxvnni` kernel set is chosen at run time on CPUs
  that have it.
- **NEON** multiplies with `vmull_s8` and adds pairs with `vpadalq_s16`.

On the laptop of [benchmarks.md](benchmarks.md), a 64 x 384 by 384 x 1536
matrix multiply takes 1.28 ms in float32 and 0.65 ms in int8 with AVX-VNNI,
quantization included (0.05 ms of it), and 1.11 ms with AVX2 alone.

Accuracy against the float32 PyTorch model, on the texts of
`tests/data/forward_reference.txt`:

| Check | float32 | int8, groups of 64 | Tolerance for int8 |
|---|---:|---:|---:|
| Hidden-state values, any layer (largest difference) | 1.5e-6 | 3.6e-2 | 0.1 |
| Token norms (largest relative difference) | 5.3e-7 | 1.7e-2 | 0.03 |
| Embedding values (largest difference) | 1.7e-7 | 7.5e-3 | 0.02 |
| Cosine similarity of embeddings (lowest) | 1 - 7e-13 | 0.99930 | 0.999 |

The int8 numbers come from the C forward pass on the exported file
(`forward_model_int8` in CTest). With float activations they were 2.0e-2,
6.3e-3, 4.1e-3 and 0.99988: quantizing the activations roughly doubles the
differences, and the lowest cosine similarity, on a text of two tokens, is
closer to the tolerance. In a PyTorch simulation on the same texts, int8
activations in groups of 64 lowered the lowest cosine similarity from
0.99975 to 0.99958. Before choosing the group size, the same
quantization was simulated in PyTorch on twelve texts: one scale per row gave
a lowest cosine similarity of 0.9992, groups of 128 of 0.99984, of 64 of
0.99988 and of 32 of 0.99990. Groups of 64 cost 6% more space than per-row
scales and are as accurate as smaller groups to within 2e-5.

int8 models save memory, a quarter of the file and of the weights that are
read, and with integer arithmetic they are also faster: about 1.6 times as
fast as float32 on this laptop ([benchmarks.md](benchmarks.md)). The first
int8 version kept float activations and converted each block of weights to
floats for the float kernels; it ran at the speed of float32.
