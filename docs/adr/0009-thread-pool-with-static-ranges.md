# 9. A thread pool with fixed ranges, set per context

- Status: Accepted
- Date: 2026-12-05

## Context

The forward pass is dominated by matrix multiplies: about 42 MFLOP per token
for multilingual-e5-small, plus attention, which grows with the square of
the text length. Phase 4 spreads this work over CPU cores. The library has
no dependencies (ADR 0002), so OpenMP or a task library is not an option,
and it builds with MSVC as well as GCC and Clang.

The forward pass is also checked bit for bit in places: batched and single
embeddings must be identical, and the real-model test compares with PyTorch
at tolerances near rounding level. Threads must not make results depend on
timing.

## Decision

- **Portability layer.** `src/platform.h` gains threads, mutexes, condition
  variables and a CPU count, implemented with pthreads in
  `platform_posix.c` and with `_beginthreadex`, SRW locks and condition
  variables in `platform_win32.c`. The pool in `src/thread_pool.c` uses only
  these.
- **One pool per context.** `te_context_set_threads(ctx, n)` starts `n - 1`
  workers (0 means one thread per logical CPU, at most `TE_MAX_THREADS`);
  the calling thread is the n-th. Contexts start with 1 thread, so a library
  user who does not ask for threads gets none. Each context keeps one score
  row per thread for attention.
- **Fixed ranges.** Each step of the forward pass is a loop over independent
  items: output columns of a linear layer, (head, row) pairs of attention,
  token rows of GELU and of the residual-and-layer-norm step. The pool
  splits the items into one contiguous range per thread, the same way every
  time. Every item is computed with the same operations in the same order
  whatever thread runs it, so results are identical for any thread count.
- **A setter, not an options struct.** The thread count is set with a
  function rather than a field in a creation struct, so that later options
  can be added as new functions without changing a struct's layout
  (Phase 5's ABI policy).

## Alternatives considered

- **Work stealing or an atomic work counter.** Balances uneven items
  better, but needs C11 atomics, which MSVC supports only behind an
  experimental flag, and does not improve the matrix multiplies, whose items
  all cost the same.
- **Split linear layers by rows.** Natural for large batches, but a single
  short text has few rows; splitting output columns works for one token as
  well as for 512.
- **A global pool.** Fewer threads in a process with several contexts, but
  contexts would contend for it, and the library would own threads that no
  caller asked for.

## Consequences

- Threads speed up the matrix multiplies but not tokenization or the
  serial parts (embedding lookup, pooling); `docs/performance.md` reports
  the scaling.
- Each parallel step wakes the workers with a condition variable, which
  costs microseconds; for very short texts more threads can be slower.
- ThreadSanitizer finds no data races in the fixture tests with 2 to 64
  threads.
