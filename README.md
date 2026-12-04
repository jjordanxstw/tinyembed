# tinyembed

[![CI](https://github.com/jjordanxstw/tinyembed/actions/workflows/ci.yml/badge.svg)](https://github.com/jjordanxstw/tinyembed/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![C11](https://img.shields.io/badge/C-11-informational.svg)](CMakeLists.txt)

Text embeddings in plain C. tinyembed is a small inference engine for
multilingual sentence-embedding models, with no dependencies beyond the C
standard library. Everything between the model weights and the output
vector is written from scratch, so every step can be inspected, tested and
optimised.

> **Status:** early development; Phases 1 and 2 are done. Models can be
> exported to a `.temb` file, loaded and inspected in C, and text can be
> tokenized exactly like the Hugging Face tokenizer. Inference does not exist
> yet. The code samples below show the planned API, which may change.

## Why

Most applications get embeddings from a Python stack or a hosted API.
tinyembed goes the other way:

- **No dependencies.** C11 and the standard library. Link it into any
  program, or call it from Go, Rust or Python through its C API.
- **Built from scratch.** The tokenizer, transformer layers, pooling and
  quantization are all implemented here.
- **Checked against the reference.** Embeddings are compared with PyTorch
  (target: cosine similarity above 0.999) and speed is benchmarked against
  ONNX Runtime.

The first target model is
[multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
(MIT license): a 12-layer encoder that produces 384-dimensional embeddings
and supports Thai, English and about 100 other languages.

## Planned usage

```c
#include <tinyembed/tinyembed.h>

te_model *model = NULL;
if (te_model_load("multilingual-e5-small.temb", &model) != TE_OK) {
    /* handle the error */
}

float embedding[384];
te_embed(model, "query: how do I deploy to production?", embedding, 384);

te_model_free(model);
```

```bash
tinyembed-cli embed --model multilingual-e5-small.temb "passage: hello world"
```

## Roadmap

- [x] **Phase 0 - Foundations:** CMake build, CLI skeleton, tests,
      sanitizers, CI on Linux, macOS and Windows
- [x] **Phase 1 - Weights:** a Python exporter from Hugging Face to a flat,
      memory-mappable file, and a C loader that validates it
- [x] **Phase 2 - Tokenizer:** SentencePiece tokenization in C, checked token
      for token against the Hugging Face tokenizer on Thai and English text
- [ ] **Phase 3 - Forward pass (fp32):** embeddings, attention, feed-forward,
      layer norm and mean pooling, matching PyTorch layer by layer
- [ ] **Phase 4 - Performance:** thread pool, SIMD kernels (AVX2, ARM NEON)
      and int8 quantization, with benchmarks against ONNX Runtime
- [ ] **Phase 5 - Integration:** stable C API, CMake package, and examples
      that call tinyembed from Go (cgo) and Python (ctypes)

## Building

Requires CMake 3.21 or newer and a C11 compiler (GCC, Clang or MSVC).

```bash
cmake --preset dev            # Debug build, warnings as errors
cmake --build --preset dev
ctest --preset dev
./build/dev/bin/tinyembed-cli --version

cmake --preset asan           # AddressSanitizer and UBSan (GCC or Clang)
cmake --build --preset asan
ctest --preset asan
```

With multi-config generators such as Visual Studio, binaries are placed in a
per-configuration folder, for example `build/dev/bin/Debug/`.

| CMake option | Default | Description |
|---|---|---|
| `TINYEMBED_BUILD_TESTS` | `ON` when top-level | Build the test suite |
| `TINYEMBED_BUILD_CLI` | `ON` when top-level | Build `tinyembed-cli` |
| `TINYEMBED_WARNINGS_AS_ERRORS` | `OFF` | Treat compiler warnings as errors |
| `TINYEMBED_SANITIZE` | `OFF` | Build with AddressSanitizer and UBSan |
| `BUILD_SHARED_LIBS` | `OFF` | Build a shared library instead of a static one |
| `TINYEMBED_TEST_MODEL` | `models/multilingual-e5-small.temb` | Exported model for the tests that need real weights |
| `TINYEMBED_REQUIRE_TEST_MODEL` | `OFF` | Fail, instead of skip, those tests when the model is missing |

## Exporting a model

Weights are not stored in this repository. The exporter downloads a model
from the Hugging Face Hub (no account needed) at a pinned revision and writes
one `.temb` file ([format](docs/weight-format.md)). It needs
[uv](https://docs.astral.sh/uv/), which installs the Python dependencies.

```bash
uv run --project tools tools/export_model.py --output models/multilingual-e5-small.temb
./build/dev/bin/tinyembed-cli inspect models/multilingual-e5-small.temb
./build/dev/bin/tinyembed-cli tokenize models/multilingual-e5-small.temb "query: สวัสดีครับ"
```

For multilingual-e5-small the file is about 453 MiB: 202 tensors, including
a 250,002-token vocabulary. `models/` and `*.temb` are ignored by git.

Tests that need the real model (such as the comparison of token IDs with
Hugging Face) look for it at `models/multilingual-e5-small.temb` and are
skipped if it is missing. See [docs/tokenizer.md](docs/tokenizer.md) for how
the tokenizer works and how it is checked.

## Repository layout

```text
include/tinyembed/   Public header
src/                 Library sources
apps/cli/            tinyembed-cli
tests/               Test executables, run with CTest
cmake/               Build templates
docs/                Architecture, weight format, tokenizer and decision records
tools/               Python exporter, generators and their tests (uv); not used at runtime
```

See [docs/architecture.md](docs/architecture.md) for the design and
[CONTRIBUTING.md](CONTRIBUTING.md) for the workflow.

## License

[MIT](LICENSE). Model weights are not included in this repository; each model
is distributed by its authors under its own license.
