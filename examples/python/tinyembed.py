"""A small ctypes binding of the tinyembed C API: no compiled extension needed.

Load a shared build of tinyembed (configured with -DBUILD_SHARED_LIBS=ON):

    with Tinyembed("build/lib/libtinyembed.so", "models/multilingual-e5-small.temb") as model:
        vectors = model.embed(["query: how much protein?", "passage: 46 grams a day"])

See similarity.py for a command-line example and docs/abi.md for what each
release of the C API may change.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence

TE_OK = 0


class ModelConfig(ctypes.Structure):
    """Mirror of te_model_config in tinyembed.h (enums are C ints)."""

    _fields_ = [
        ("arch", ctypes.c_int),
        ("n_layers", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("intermediate_size", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("max_positions", ctypes.c_uint32),
        ("type_vocab_size", ctypes.c_uint32),
        ("position_offset", ctypes.c_uint32),
        ("layer_norm_eps", ctypes.c_float),
        ("activation", ctypes.c_int),
        ("pooling", ctypes.c_int),
        ("tokenizer_type", ctypes.c_int),
        ("n_tokens", ctypes.c_uint32),
        ("bos_id", ctypes.c_uint32),
        ("eos_id", ctypes.c_uint32),
        ("pad_id", ctypes.c_uint32),
        ("unk_id", ctypes.c_uint32),
        ("tokenizer_flags", ctypes.c_uint32),
    ]


class TinyembedError(RuntimeError):
    """A tinyembed function returned an error status."""


def _declare(lib: ctypes.CDLL) -> None:
    """Gives ctypes the signatures of the functions used here."""
    p = ctypes.c_void_p
    lib.te_version.restype = ctypes.c_char_p
    lib.te_version.argtypes = []
    lib.te_version_number.restype = ctypes.c_uint32
    lib.te_version_number.argtypes = []
    lib.te_status_string.restype = ctypes.c_char_p
    lib.te_status_string.argtypes = [ctypes.c_int]
    lib.te_model_load.restype = ctypes.c_int
    lib.te_model_load.argtypes = [ctypes.c_char_p, ctypes.POINTER(p)]
    lib.te_model_free.restype = None
    lib.te_model_free.argtypes = [p]
    lib.te_model_get_config.restype = ctypes.POINTER(ModelConfig)
    lib.te_model_get_config.argtypes = [p]
    lib.te_context_create.restype = ctypes.c_int
    lib.te_context_create.argtypes = [p, ctypes.c_size_t, ctypes.POINTER(p)]
    lib.te_context_free.restype = None
    lib.te_context_free.argtypes = [p]
    lib.te_context_set_threads.restype = ctypes.c_int
    lib.te_context_set_threads.argtypes = [p, ctypes.c_size_t]
    lib.te_context_kernels.restype = ctypes.c_char_p
    lib.te_context_kernels.argtypes = [p]
    lib.te_embed_batch.restype = ctypes.c_int
    lib.te_embed_batch.argtypes = [
        p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]


class Tinyembed:
    """A loaded model and a context to run it, released by close()."""

    def __init__(self, library: str, model_path: str, threads: int = 1):
        self._lib = ctypes.CDLL(library)
        _declare(self._lib)
        self._model = ctypes.c_void_p()
        self._ctx = ctypes.c_void_p()
        self._check(self._lib.te_model_load(model_path.encode(), ctypes.byref(self._model)))
        try:
            self.dimensions = self._lib.te_model_get_config(self._model).contents.hidden_size
            self._check(self._lib.te_context_create(self._model, 0, ctypes.byref(self._ctx)))
            self._check(self._lib.te_context_set_threads(self._ctx, threads))
        except TinyembedError:
            self.close()
            raise

    @property
    def version(self) -> str:
        return self._lib.te_version().decode()

    @property
    def kernels(self) -> str:
        return self._lib.te_context_kernels(self._ctx).decode()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Returns one normalized embedding per text."""
        encoded = [text.encode("utf-8") for text in texts]
        n = len(encoded)
        pointers = (ctypes.c_char_p * n)(*encoded)
        sizes = (ctypes.c_size_t * n)(*(len(e) for e in encoded))
        out = (ctypes.c_float * (n * self.dimensions))()
        self._check(self._lib.te_embed_batch(self._ctx, pointers, sizes, n, out, len(out)))
        d = self.dimensions
        return [list(out[i * d : (i + 1) * d]) for i in range(n)]

    def close(self) -> None:
        self._lib.te_context_free(self._ctx)
        self._lib.te_model_free(self._model)
        self._ctx = ctypes.c_void_p()
        self._model = ctypes.c_void_p()

    def __enter__(self) -> Tinyembed:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _check(self, status: int) -> None:
        if status != TE_OK:
            raise TinyembedError(self._lib.te_status_string(status).decode())
