# Performance

Phase 4 makes the fp32 forward pass of [forward-pass.md](forward-pass.md)
faster without changing what it computes. This page describes how, and
what each part does and does not change in the results. Measured speeds
are in [benchmarks.md](benchmarks.md) once they exist.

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
