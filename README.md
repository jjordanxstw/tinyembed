# tinyembed

[![CI](https://github.com/jjordanxstw/tinyembed/actions/workflows/ci.yml/badge.svg)](https://github.com/jjordanxstw/tinyembed/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![C11](https://img.shields.io/badge/C-11-informational.svg)](CMakeLists.txt)

Text embeddings in plain C. tinyembed is a small inference engine for
multilingual sentence-embedding models, with no dependencies beyond the C
standard library. Everything between the model weights and the output
vector is written from scratch, so every step can be inspected, tested and
optimised.

> **Status:** Phases 1 to 5 are done: export (fp32 or int8), tokenizer,
> forward pass matching PyTorch to within 2e-7 per embedding value, threads,
> AVX2, AVX-VNNI and NEON kernels, a CMake package, and examples in Go and
> Python. [v0.2.0](https://github.com/jjordanxstw/tinyembed/releases/tag/v0.2.0)
> has prebuilt libraries for Linux, macOS and Windows. The version is still
> 0.x, so a minor release may change the API ([docs/abi.md](docs/abi.md)).

## Why

Most applications get embeddings from a Python stack or a hosted API.
tinyembed goes the other way:

- **No dependencies.** C11 and the standard library. Link it into any
  program, or call it from Go, Rust or Python through its C API.
- **Built from scratch.** The tokenizer, transformer layers, pooling and
  quantization are all implemented here.
- **Checked against the reference.** Token IDs match Hugging Face exactly,
  and every layer of the forward pass is compared with PyTorch: the
  embeddings agree to within 2e-7 (cosine similarity 1 - 1e-12).
- **Measured honestly.** On a laptop, ONNX Runtime's float32 model embeds
  single texts about 1.4 times as fast as tinyembed's, and tinyembed's int8
  model, which multiplies int8 activations with AVX-VNNI, is 1.6 times as
  fast as its float32. ONNX Runtime's int8 model is still faster: twice as
  fast on one thread, 1.14 times on eight. For batches, tinyembed packs texts
  without padding, which matches ONNX Runtime fed length-sorted groups
  within about 10% ([benchmarks](docs/benchmarks.md)).

The first target model is
[multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
(MIT license): a 12-layer encoder that produces 384-dimensional embeddings
and supports Thai, English and about 100 other languages.

Its speed in tokens per second, on one thread of an Intel Core i5-12500H
laptop (higher is faster; all numbers and the method are in
[docs/benchmarks.md](docs/benchmarks.md)):

| Engine | One text at a time | 16 texts of mixed lengths |
|---|---:|---:|
| tinyembed fp32 | 1,324 | 1,466 (one packed call) |
| tinyembed int8 | 2,171 | 2,318 (one packed call) |
| ONNX Runtime fp32 | 1,876 | 1,597 (length-sorted groups of 4) |
| ONNX Runtime int8 | 4,412 | 3,557 (length-sorted groups of 4) |
| PyTorch fp32 | 1,423 | 1,452 (length-sorted groups of 4) |

## Quick start

Embed text with a prebuilt command-line tool in three steps (Linux x86-64
shown; the [release](https://github.com/jjordanxstw/tinyembed/releases/latest)
also has ARM64 Linux, macOS and Windows archives):

```bash
# 1. The tool: unpack the release archive
curl -fLO https://github.com/jjordanxstw/tinyembed/releases/download/v0.2.0/tinyembed-0.2.0-linux-x86_64-static.tar.gz
tar xzf tinyembed-0.2.0-linux-x86_64-static.tar.gz

# 2. The model: export multilingual-e5-small from Hugging Face (needs uv;
#    downloads about 470 MB once and writes a 125 MiB int8 file)
git clone https://github.com/jjordanxstw/tinyembed
uv run --project tinyembed/tools tinyembed/tools/export_model.py --quantize int8 --output e5-small-q8.temb

# 3. Embed: one line of 384 numbers per text
./tinyembed-0.2.0-linux-x86_64-static/bin/tinyembed-cli embed e5-small-q8.temb \
    "query: how do I reset my password?" "passage: เปลี่ยนรหัสผ่านได้ที่หน้าตั้งค่า"
```

## Usage

```c
#include <stdio.h>
#include <string.h>

#include <tinyembed/tinyembed.h>

int main(void) {
    te_model *model = NULL;  /* weights and vocabulary, shared by threads */
    te_context *ctx = NULL;  /* working memory, one per thread */
    te_status status = te_model_load("models/multilingual-e5-small.temb", &model);
    if (status == TE_OK) {
        status = te_context_create(model, 0, &ctx); /* 0: the model's limit, 512 tokens */
    }

    const char *text = "query: how do I deploy to production?";
    float embedding[384];
    if (status == TE_OK) {
        status = te_embed(ctx, text, strlen(text), embedding, 384);
    }
    if (status != TE_OK) {
        fprintf(stderr, "tinyembed: %s\n", te_status_string(status));
    }

    te_context_free(ctx);
    te_model_free(model);
    return status == TE_OK ? 0 : 1;
}
```

The embedding is mean-pooled and L2-normalized, so the dot product of two
embeddings is their cosine similarity. multilingual-e5-small expects a
`query: ` or `passage: ` prefix on its input (see the model card).
`te_embed_batch` embeds many texts at once, and `te_hidden_states` returns
the token vectors of every layer. How the forward pass works, and how it is
checked, is described in [docs/forward-pass.md](docs/forward-pass.md).

From the command line:

```bash
tinyembed-cli embed models/multilingual-e5-small.temb "query: how do I deploy?" "passage: hello world"
tinyembed-cli embed --json models/multilingual-e5-small.temb "passage: hello world"
```

`embed` prints one line of 384 numbers per text, or a JSON array of arrays
with `--json`.

## Roadmap

- [x] **Phase 0 - Foundations:** CMake build, CLI skeleton, tests,
      sanitizers, CI on Linux, macOS and Windows
- [x] **Phase 1 - Weights:** a Python exporter from Hugging Face to a flat,
      memory-mappable file, and a C loader that validates it
- [x] **Phase 2 - Tokenizer:** SentencePiece tokenization in C, checked token
      for token against the Hugging Face tokenizer on Thai and English text
- [x] **Phase 3 - Forward pass (fp32):** embeddings, attention, feed-forward,
      layer norm and mean pooling, matching PyTorch layer by layer
- [x] **Phase 4 - Performance:** thread pool, SIMD kernels (AVX2, ARM NEON)
      and int8 quantization, with benchmarks against ONNX Runtime
- [x] **Phase 5 - Integration:** stable C API, CMake package, and examples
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
| `TINYEMBED_SANITIZE_THREAD` | `OFF` | Build with ThreadSanitizer (preset `tsan`) |
| `TINYEMBED_SIMD` | `ON` | Build the AVX2/FMA and AVX-VNNI (x86-64) and NEON (ARM64) kernels, chosen at run time |
| `BUILD_SHARED_LIBS` | `OFF` | Build a shared library instead of a static one |
| `TINYEMBED_TEST_MODEL` | `models/multilingual-e5-small.temb` | Exported model for the tests that need real weights |
| `TINYEMBED_TEST_MODEL_INT8` | `models/multilingual-e5-small-q8.temb` | Exported int8 model for the int8 comparison |
| `TINYEMBED_REQUIRE_TEST_MODEL` | `OFF` | Fail, instead of skip, those tests when the model is missing |

## Using tinyembed in a project

The [latest release](https://github.com/jjordanxstw/tinyembed/releases/latest)
has prebuilt archives for Linux (x86-64, ARM64), macOS (ARM64) and Windows
(x64), each as a static and a shared library. An archive is an
installation prefix with the headers, the library, `tinyembed-cli`, the
CMake package and the pkg-config file, and can be unpacked anywhere
([docs/releasing.md](docs/releasing.md)). Point `CMAKE_PREFIX_PATH` or
`PKG_CONFIG_PATH` at it as below.

To build it yourself, `cmake --install` writes the same files:

```bash
cmake --preset release && cmake --build --preset release
cmake --install build/release --prefix /opt/tinyembed
```

With CMake, find the package and link the imported target
([examples/cmake](examples/cmake)):

```cmake
find_package(tinyembed 0.2 REQUIRED)   # with -DCMAKE_PREFIX_PATH=/opt/tinyembed
target_link_libraries(my_program PRIVATE tinyembed::tinyembed)
```

Other build systems can use pkg-config:

```bash
PKG_CONFIG_PATH=/opt/tinyembed/lib/pkgconfig cc my_program.c $(pkg-config --cflags --libs tinyembed)
```

Configure with `-DBUILD_SHARED_LIBS=ON` for a shared library; what each
release may change in its interface is in [docs/abi.md](docs/abi.md).

## Calling tinyembed from other languages

The C API needs no wrapper code generator: [examples/go](examples/go) calls
it with cgo, finding an installed tinyembed through pkg-config, and
[examples/python](examples/python) with ctypes on a shared build. Both print
the cosine similarity of every pair of texts:

```bash
# Go, with a static library installed in /opt/tinyembed
cd examples/go
PKG_CONFIG_PATH=/opt/tinyembed/lib/pkgconfig go run . ../../models/multilingual-e5-small.temb \
    "query: วิธีเปลี่ยนรหัสผ่าน" "passage: To reset your password, open Settings."

# Python, with a shared build (-DBUILD_SHARED_LIBS=ON)
python examples/python/similarity.py build/lib/libtinyembed.so models/multilingual-e5-small.temb \
    "query: how much protein should a woman eat" "passage: The CDC recommends 46 grams a day."
```

CI builds and runs both on every push (Go on Linux, Python on Linux and
Windows) with the small test model.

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

`--quantize int8` stores the large matrices as int8 instead, in a 125 MiB
file that runs about 1.6 times as fast, with embeddings within cosine
similarity 0.999 of the original ([performance.md](docs/performance.md)):

```bash
uv run --project tools tools/export_model.py --quantize int8 --output models/multilingual-e5-small-q8.temb
```

Tests that need the real model (the comparison of token IDs with Hugging
Face, and of every layer with PyTorch) look for it at
`models/multilingual-e5-small.temb` and are skipped if it is missing. See
[docs/tokenizer.md](docs/tokenizer.md) and
[docs/forward-pass.md](docs/forward-pass.md) for how each part works and how
it is checked.

## Repository layout

```text
include/tinyembed/   Public header
src/                 Library sources
apps/cli/            tinyembed-cli
apps/bench/          tinyembed-bench and its texts
tests/               Test executables, run with CTest
cmake/               Build templates
docs/                Architecture, weight format, tokenizer and decision records
examples/            Programs that use an installed tinyembed
tools/               Python exporter, generators and their tests (uv); not used at runtime
```

See [docs/architecture.md](docs/architecture.md) for the design,
[docs/abi.md](docs/abi.md) for what each release may change, and
[CONTRIBUTING.md](CONTRIBUTING.md) for the workflow.

## License

[MIT](LICENSE). Model weights are not included in this repository; each model
is distributed by its authors under its own license.
