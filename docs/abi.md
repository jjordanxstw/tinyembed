# API and ABI policy

This page says what a program that uses tinyembed can rely on from one
release to the next. It applies to the C API in
`include/tinyembed/tinyembed.h` and to the shared library built from it.
The decision behind it is [ADR 0013](adr/0013-api-and-abi-policy.md).

## What is public

- Every function declared with `TINYEMBED_EXPORT` in `tinyembed.h`, with its
  documented behaviour.
- The types, enumerations and macros of `tinyembed.h`, `tinyembed/version.h`
  and `tinyembed/export.h`.
- The numeric values of `te_status`, `te_dtype` and the other enumerations,
  and the `.temb` format versions the loader accepts
  ([weight-format.md](weight-format.md)).

Everything else is internal: the headers in `src/`, the layout of the opaque
`te_model` and `te_context`, symbol names that are not declared in
`tinyembed.h`, the kernels a context chooses, and the exact floating-point
results, which can change by rounding between releases, kernel sets and
platforms (the tolerances in [forward-pass.md](forward-pass.md) are the
promise). The command-line tools and their output are not API either.

All public names start with `te_`, `TE_` or `TINYEMBED_`. A shared library
exports exactly the declared functions, and every global symbol of a static
library starts with `te_`; the `library_symbols` test checks both on Linux
and macOS.

## Versions

Versions are `MAJOR.MINOR.PATCH` ([Semantic Versioning](https://semver.org/)).

| Release | API | ABI (shared library) |
|---|---|---|
| Patch (`x.y.Z`) | No change | No change: a program built with `x.y.0` runs with `x.y.Z` |
| Minor (`x.Y.0`), from 1.0 | Additions only | Additions only: programs built with an older `x.*` keep working |
| Major (`X.0.0`) | May change or remove anything | May change |
| Minor before 1.0 (`0.Y.0`) | May change | May change |

Additions that a minor release may make:

- new functions, enumeration values, status codes, macros and dtypes;
- new fields at the end of `te_model_config`; programs never allocate it
  (they get a pointer from `te_model_get_config`), so its size can grow;
- new format versions that the loader accepts, while still reading the old
  ones.

Not allowed outside a major release (and, before 1.0, a minor one):
removing or renaming anything public, changing a function's signature or
documented behaviour, changing an enumeration value, reordering or removing
fields of `te_model_config` or `te_tensor`, or no longer reading a format
version that was supported.

New options are added as functions (as `te_context_set_threads` was), not
as fields of structs that callers fill in, so that adding one never changes
a struct's size.

The soname of the shared library follows this: `libtinyembed.so.0.MINOR`
before 1.0, `libtinyembed.so.MAJOR` from 1.0 on (`libtinyembed.0.1.dylib`
and `libtinyembed.1.dylib` on macOS).

## Checking versions

`tinyembed/version.h` gives the version of the headers a program was
compiled with, and `te_version_number()` the version of the library it runs
with:

```c
#include <tinyembed/tinyembed.h>

#if TINYEMBED_VERSION_NUMBER < TINYEMBED_MAKE_VERSION(0, 1, 0)
#error "tinyembed 0.1 or newer is needed"
#endif

/* At run time, with a shared library: */
uint32_t lib = te_version_number();
if (lib / 100 != TINYEMBED_VERSION_NUMBER / 100) {
    /* Before 1.0, a different MAJOR.MINOR may not be compatible. */
}
```

## Deprecation

A public function that is going to be removed is first marked deprecated
in its documentation and in `CHANGELOG.md` for at least one minor release,
and removed only in the next release that may break the API.

## Thread safety

Part of the API as well: a `te_model` is immutable after loading and can be
shared by any number of threads; a `te_context` must be used by one thread
at a time; `te_tokenize`, `te_token_piece` and the model accessors are safe
to call concurrently on one model.
