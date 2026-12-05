"""Prints the cosine similarity of every pair of texts, using tinyembed through ctypes.

    python examples/python/similarity.py LIBRARY MODEL TEXT [TEXT...]

LIBRARY is a shared build of tinyembed, such as build/lib/libtinyembed.so,
build/lib/libtinyembed.dylib or build/bin/Release/tinyembed.dll.
"""

from __future__ import annotations

import sys

from tinyembed import Tinyembed


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    library, model_path, texts = argv[1], argv[2], argv[3:]
    with Tinyembed(library, model_path) as model:
        vectors = model.embed(texts)
        print(f"tinyembed {model.version} ({model.kernels}), {model.dimensions} dimensions")
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                # The embeddings are normalized: their dot product is the cosine similarity.
                cosine = sum(a * b for a, b in zip(vectors[i], vectors[j], strict=True))
                print(f"{cosine:.4f}  {texts[i]!r} / {texts[j]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
