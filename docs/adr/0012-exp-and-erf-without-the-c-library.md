# 12. Compute exp and erf without the C library

- Status: Accepted
- Date: 2026-12-05

## Context

GELU needs `erf` for 1,536 values per token per layer, and attention's
softmax needs `exp` for every score. The forward pass called the C
library's `erff` and `expf`. Their speed depends on the platform: on an
i5-12500H, MinGW-w64's take 51 and 34 ns, glibc's 8.4 and 2.3 ns. Once the
matrix multiplies were blocked and vectorized, MinGW's GELU took as long as
all the matrix multiplies. Their results also differ in the last bit
between C libraries.

## Decision

- `te_exp` (in `src/kernels.c`) computes `exp(x)` in single precision:
  `x = n ln(2) + r` with `ln(2)` split in two parts, the degree-6 polynomial
  of Cephes' `expf` for `exp(r)`, and `2^n` built from its exponent bits.
  Largest relative error over `[-87, 88]`: 7.9e-8.
- GELU computes `Phi(x)` from `erfc` with the Chebyshev approximation of
  *Numerical Recipes* (section 6.2, relative error below 1.2e-7) through
  `te_exp`: `0.5 erfc(|x| / sqrt(2))` for negative `x` and one minus that for
  positive `x`. Largest error: 1.8e-7 |x|, and 1.7e-6 relative to the result
  for `-4 <= x < 0`.
- The kernel test checks both functions against double precision over their
  whole range; the real-model test checks the forward pass as before.

## Alternatives considered

- **Keep the C library.** Most accurate (within an ulp), but up to 15 times
  slower on some platforms, and results differ between them.
- **The tanh approximation of GELU.** Fast, but a different function: its
  error (up to about 1e-3) is far above the tolerance against PyTorch's
  exact GELU.
- **A full `erff` port (FreeBSD or musl style).** Accurate to under an ulp,
  but several branches with rational approximations each; the Chebyshev form
  is one polynomial and one `exp`, and its error is already below what the
  comparison with PyTorch can see.

## Consequences

- Speed no longer depends on the C library: single-thread speed on Windows
  (MinGW) about doubled, and the real-model comparison is unchanged.
- Results no longer depend on the C library's `erff` and `expf`; they can
  still differ in the last bit between compilers that do or do not fuse
  multiplies and adds.
- For very negative inputs (`x < -4`), where GELU's result is below 1e-4 |x|,
  the rounding of the exponent's argument limits the relative accuracy;
  the absolute error stays far below the rounding of the inputs.
