# 2. C11 with no runtime dependencies

- Status: Accepted
- Date: 2026-12-04

## Context

tinyembed should be easy to embed in other programs and to call from other
languages (Go via cgo, Python via ctypes, Rust via FFI). It is also a
project for learning how inference works at the lowest level.

## Decision

- The library is written in C11 and uses only the C standard library.
- Platform-specific features (memory mapping, threads) sit behind a small
  portability layer over POSIX and Win32.
- The build uses CMake. Tests use a minimal in-repository harness, run by
  CTest.
- Python is allowed only in `tools/` (exporting weights, generating reference
  outputs), never at runtime.

## Alternatives considered

- **C++17.** Templates would help with kernel variants, but the public API
  would still need an `extern "C"` layer for other languages, and the C++
  ABI is not stable across compilers.
- **Rust.** Memory safety would be a real benefit, but a goal of this project
  is practice with C and manual memory management; Rust is used in a separate
  project.

## Consequences

- Manual memory management, so AddressSanitizer and UndefinedBehaviorSanitizer
  run in CI from the first commit.
- C11 `<threads.h>` is not available everywhere (for example macOS), so the
  thread pool uses the portability layer instead.
- Any language with a C FFI can use the library without extra glue.
