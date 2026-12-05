# 13. API and ABI policy, checked by the build

- Status: Accepted
- Date: 2026-12-05

## Context

Phase 5 makes tinyembed callable from other languages and installable as a
package. Go (cgo) and Python (ctypes) programs bind to the C symbols and
struct layouts directly, so an accidental change breaks them at run time,
not at compile time. Callers need to know what may change in each release,
and a mistake should be caught before it ships.

## Decision

- **Policy** ([docs/abi.md](../abi.md)): Semantic Versioning for the API in
  `tinyembed.h` and the ABI of the shared library. Before 1.0 a minor
  release may break both; from 1.0, minor releases only add. Public structs
  are only read by callers (`te_model_config`, `te_tensor`), so fields may be
  appended; options are added as functions, not struct fields; enumeration
  values never change.
- **Versions in code:** `TINYEMBED_MAKE_VERSION` and
  `TINYEMBED_VERSION_NUMBER` for `#if` checks, and `te_version_number()` to
  compare with the library actually loaded.
- **Soname:** `0.MINOR` before 1.0 and `MAJOR` afterwards, so that
  incompatible shared libraries never share a soname.
- **Checks:** the `library_symbols` test fails if a shared library exports a
  symbol that the header does not declare with `TINYEMBED_EXPORT` (or the
  other way round), or if a static library defines a global symbol without
  the `te_` prefix. CI builds shared libraries on Linux to run it, and static
  ones on Linux and macOS.

## Alternatives considered

- **Version every struct with a size field.** Lets callers allocate structs
  that grow, but adds a field to fill in to every call; tinyembed has no
  struct that callers fill in.
- **A linker version script or `.def` file.** Controls exports explicitly,
  but duplicates the list in the header; `TINYEMBED_EXPORT` with hidden
  visibility plus a test against the header gives the same guarantee with
  one list.
- **An ABI checker such as abi-compliance-checker.** Compares two releases in
  depth, but needs a previous release to compare against; it can be added
  once 1.0 exists.

## Consequences

- Adding a public function means declaring it with `TINYEMBED_EXPORT`; the
  test catches a forgotten macro or a stray export.
- Before 1.0 users of the shared library must rebuild for each minor
  release; the soname makes the dynamic linker refuse a mismatch.
- Floating-point results are not part of the ABI; their tolerances are
  documented instead.
