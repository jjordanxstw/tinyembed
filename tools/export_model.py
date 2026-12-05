"""Exports a Hugging Face sentence-embedding model to a tinyembed .temb file.

Usage (from the repository root):

    uv run --project tools tools/export_model.py --output models/multilingual-e5-small.temb
    uv run --project tools tools/export_model.py --quantize int8 \
        --output models/multilingual-e5-small-q8.temb

The model files are downloaded from the Hugging Face Hub at a pinned revision
(public models need no token) and cached by huggingface_hub. The output
follows docs/weight-format.md. Supported today: BERT encoders (model_type
"bert") with an XLM-RoBERTa SentencePiece tokenizer, such as
intfloat/multilingual-e5-small.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

import charsmap as charsmap_format
import spm_model
import temb

DEFAULT_MODEL = "intfloat/multilingual-e5-small"
# Pinned so that exports are reproducible; pass --revision main for the latest.
DEFAULT_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"

LAYER_TENSORS = (
    # (suffix, rows, columns); "H" is hidden_size, "I" intermediate_size, None a vector.
    ("attention.self.query.weight", "H", "H"),
    ("attention.self.query.bias", "H", None),
    ("attention.self.key.weight", "H", "H"),
    ("attention.self.key.bias", "H", None),
    ("attention.self.value.weight", "H", "H"),
    ("attention.self.value.bias", "H", None),
    ("attention.output.dense.weight", "H", "H"),
    ("attention.output.dense.bias", "H", None),
    ("attention.output.LayerNorm.weight", "H", None),
    ("attention.output.LayerNorm.bias", "H", None),
    ("intermediate.dense.weight", "I", "H"),
    ("intermediate.dense.bias", "I", None),
    ("output.dense.weight", "H", "I"),
    ("output.dense.bias", "H", None),
    ("output.LayerNorm.weight", "H", None),
    ("output.LayerNorm.bias", "H", None),
)

# Prefixes that some checkpoints put before the BertModel parameter names.
NAME_PREFIXES = ("", "bert.", "model.")

# Columns that share one int8 scale, unless --group-size says otherwise.
DEFAULT_GROUP_SIZE = 64


class ExportError(Exception):
    """Raised when a model cannot be exported."""


@dataclass(frozen=True)
class SafetensorsEntry:
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int


class Safetensors:
    """A memory-mapped safetensors file, read without the safetensors package."""

    _DTYPES: ClassVar[dict[str, np.dtype]] = {
        "F32": np.dtype("<f4"),
        "F16": np.dtype("<f2"),
        "BF16": np.dtype("<u2"),
    }

    def __init__(self, path: str | Path):
        with open(path, "rb") as f:
            prefix = f.read(8)
            if len(prefix) != 8:
                raise ExportError(f"{path}: not a safetensors file")
            (header_size,) = struct.unpack("<Q", prefix)
            header_bytes = f.read(header_size)
        if len(header_bytes) != header_size:
            raise ExportError(f"{path}: truncated safetensors header")
        header = json.loads(header_bytes)
        header.pop("__metadata__", None)

        self._data = np.memmap(path, dtype=np.uint8, mode="r")
        data_size = len(self._data) - 8 - header_size
        self._start = 8 + header_size
        self.entries: dict[str, SafetensorsEntry] = {}
        for name, meta in header.items():
            begin, end = meta["data_offsets"]
            entry = SafetensorsEntry(meta["dtype"], tuple(meta["shape"]), begin, end)
            if not 0 <= begin <= end <= data_size:
                raise ExportError(f"{path}: tensor {name} is out of bounds")
            self.entries[name] = entry

    def float32(self, name: str) -> np.ndarray:
        """Returns tensor `name` as float32 (a view when it is stored as F32)."""
        entry = self.entries[name]
        if entry.dtype not in self._DTYPES:
            raise ExportError(f"tensor {name} has unsupported dtype {entry.dtype}")
        np_dtype = self._DTYPES[entry.dtype]
        count = math.prod(entry.shape)
        if entry.end - entry.begin != count * np_dtype.itemsize:
            raise ExportError(f"tensor {name}: size does not match its shape")
        raw = self._data[self._start + entry.begin : self._start + entry.end]
        array = raw.view(np_dtype).reshape(entry.shape)
        if entry.dtype == "BF16":
            # bfloat16 is the upper half of a float32.
            return (array.astype("<u4") << 16).view("<f4")
        return array.astype("<f4", copy=False)


def is_quantizable(name: str, array: np.ndarray) -> bool:
    """Whether a tensor is stored as int8 in a quantized export.

    These are the word embeddings and the matrices of the encoder blocks. The
    position and token type embeddings, biases and layer norms stay float32.
    """
    return array.ndim == 2 and (
        name == "embeddings.word_embeddings.weight" or name.startswith("encoder.layer.")
    )


def quantize(array: np.ndarray, group_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Quantizes a float32 matrix to int8 with one scale per group of columns.

    Each group of `group_size` columns in a row gets the scale max(|w|) / 127,
    and each value becomes round(w / scale), rounding ties to even, so that it
    stands for q * scale. A group of zeros gets scale 0. Returns the int8
    values (same shape) and the float32 scales (rows x columns / group_size).
    The arithmetic is float32, like the C test fixture's.
    """
    rows, cols = array.shape
    if group_size <= 0 or cols % group_size:
        raise ExportError(f"group size {group_size} does not divide {cols} columns")
    groups = np.asarray(array, dtype="<f4").reshape(rows, cols // group_size, group_size)
    scales = np.abs(groups).max(axis=2) / np.float32(127)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(scales[..., None] > 0, np.round(groups / scales[..., None]), 0)
    q = np.clip(q, -127, 127).astype(np.int8)
    return q.reshape(rows, cols), scales.astype("<f4")


def quantize_tensors(
    tensors: list[tuple[str, np.ndarray]], group_size: int
) -> list[tuple[str, np.ndarray]]:
    """Replaces each quantizable tensor by its int8 values, followed by "<name>.scale"."""
    out = []
    for name, array in tensors:
        if not is_quantizable(name, array):
            out.append((name, array))
            continue
        try:
            q, scales = quantize(array, group_size)
        except ExportError as error:
            raise ExportError(f"tensor {name}: {error}") from error
        out += [(name, q), (f"{name}.scale", scales)]
    return out


def model_config(
    config: dict, n_tokens: int, special: dict[str, int], flags: int
) -> temb.ModelConfig:
    """Maps a Hugging Face config.json to the .temb header fields."""
    expected = {"model_type": "bert", "hidden_act": "gelu", "position_embedding_type": "absolute"}
    for key, value in expected.items():
        if config.get(key, value) != value:
            raise ExportError(f"unsupported {key} {config.get(key)!r}, expected {value!r}")
    if config["hidden_size"] % config["num_attention_heads"]:
        raise ExportError("hidden_size is not a multiple of num_attention_heads")
    if n_tokens > config["vocab_size"]:
        raise ExportError(
            f"tokenizer has {n_tokens} tokens but vocab_size is {config['vocab_size']}"
        )
    return temb.ModelConfig(
        arch=temb.ARCH_BERT,
        n_layers=config["num_hidden_layers"],
        hidden_size=config["hidden_size"],
        n_heads=config["num_attention_heads"],
        intermediate_size=config["intermediate_size"],
        vocab_size=config["vocab_size"],
        max_positions=config["max_position_embeddings"],
        type_vocab_size=config["type_vocab_size"],
        position_offset=0,  # BertModel numbers positions from 0
        layer_norm_eps=config["layer_norm_eps"],
        activation=temb.ACTIVATION_GELU,
        pooling=temb.POOLING_MEAN,
        tokenizer_type=temb.TOKENIZER_SENTENCEPIECE_UNIGRAM,
        n_tokens=n_tokens,
        bos_id=special["bos"],
        eos_id=special["eos"],
        pad_id=special["pad"],
        unk_id=special["unk"],
        tokenizer_flags=flags,
    )


def bert_tensors(weights: Safetensors, config: temb.ModelConfig) -> list[tuple[str, np.ndarray]]:
    """Collects the encoder weights in file order and checks their shapes."""
    prefix = next(
        (p for p in NAME_PREFIXES if f"{p}embeddings.word_embeddings.weight" in weights.entries),
        None,
    )
    if prefix is None:
        raise ExportError("embeddings.word_embeddings.weight not found in the checkpoint")

    dims = {"H": config.hidden_size, "I": config.intermediate_size, None: None}
    wanted = [
        ("embeddings.word_embeddings.weight", (config.vocab_size, config.hidden_size)),
        ("embeddings.position_embeddings.weight", (config.max_positions, config.hidden_size)),
        ("embeddings.token_type_embeddings.weight", (config.type_vocab_size, config.hidden_size)),
        ("embeddings.LayerNorm.weight", (config.hidden_size,)),
        ("embeddings.LayerNorm.bias", (config.hidden_size,)),
    ]
    for layer in range(config.n_layers):
        for suffix, rows, cols in LAYER_TENSORS:
            shape = (dims[rows],) if cols is None else (dims[rows], dims[cols])
            wanted.append((f"encoder.layer.{layer}.{suffix}", shape))

    tensors = []
    for name, shape in wanted:
        key = prefix + name
        if key not in weights.entries:
            raise ExportError(f"tensor {key} not found in the checkpoint")
        array = weights.float32(key)
        if array.shape != shape:
            raise ExportError(f"tensor {key} has shape {array.shape}, expected {shape}")
        tensors.append((name, array))
    return tensors


@dataclass(frozen=True)
class Vocabulary:
    pieces: list[str]
    scores: np.ndarray  # float32
    types: np.ndarray  # uint8, temb.PieceType values
    special: dict[str, int]  # bos, eos, pad, unk


def xlmr_vocabulary(model: spm_model.SentencePieceModel) -> Vocabulary:
    """Builds the XLM-RoBERTa vocabulary from its SentencePiece model.

    fairseq placed <s>, <pad>, </s> and <unk> at IDs 0-3, then the
    SentencePiece pieces from ID 3 on, shifted up by one, then <mask>. See
    "XLM-RoBERTa token IDs" in docs/weight-format.md.
    """
    pieces = model.pieces
    trainer = model.trainer_spec
    if trainer.model_type != spm_model.ModelType.UNIGRAM:
        raise ExportError(f"unsupported SentencePiece model type {trainer.model_type}")
    expected = [
        ("<unk>", temb.PieceType.UNKNOWN),
        ("<s>", temb.PieceType.CONTROL),
        ("</s>", temb.PieceType.CONTROL),
    ]
    if (trainer.unk_id, trainer.bos_id, trainer.eos_id) != (0, 1, 2) or [
        (p.piece, p.type) for p in pieces[:3]
    ] != expected:
        raise ExportError("SentencePiece model does not start with <unk>, <s>, </s>")

    control, unknown = temb.PieceType.CONTROL, temb.PieceType.UNKNOWN
    head = [("<s>", control), ("<pad>", control), ("</s>", control), ("<unk>", unknown)]
    body = pieces[3:]
    texts = [text for text, _ in head] + [p.piece for p in body] + ["<mask>"]
    scores = [0.0] * len(head) + [p.score for p in body] + [0.0]
    types = [int(t) for _, t in head] + [p.type for p in body] + [int(control)]
    return Vocabulary(
        pieces=texts,
        scores=np.array(scores, dtype="<f4"),
        types=np.array(types, dtype=np.uint8),
        special={"bos": 0, "pad": 1, "eos": 2, "unk": 3},
    )


def tokenizer_flags(spec: spm_model.NormalizerSpec) -> int:
    flags = 0
    if spec.add_dummy_prefix:
        flags |= temb.TOKENIZER_ADD_DUMMY_PREFIX
    if spec.remove_extra_whitespaces:
        flags |= temb.TOKENIZER_REMOVE_EXTRA_WHITESPACES
    if spec.escape_whitespaces:
        flags |= temb.TOKENIZER_ESCAPE_WHITESPACES
    return flags


def tokenizer_tensors(vocab: Vocabulary, charsmap: bytes) -> list[tuple[str, np.ndarray]]:
    """Packs the vocabulary into the tokenizer.* tensors."""
    encoded = [piece.encode("utf-8") for piece in vocab.pieces]
    if any(not piece for piece in encoded):
        raise ExportError("the vocabulary contains an empty piece")
    offsets = np.zeros(len(encoded) + 1, dtype="<i4")
    offsets[1:] = np.cumsum([len(piece) for piece in encoded])
    tensors = []
    if charsmap:
        try:
            charsmap_format.validate(charsmap)
        except ValueError as error:
            raise ExportError(f"normalization map: {error}") from error
        tensors.append(("tokenizer.charsmap", np.frombuffer(charsmap, dtype=np.uint8)))
    tensors += [
        ("tokenizer.pieces", np.frombuffer(b"".join(encoded), dtype=np.uint8)),
        ("tokenizer.piece_offsets", offsets),
        ("tokenizer.scores", vocab.scores),
        ("tokenizer.types", vocab.types),
    ]
    return tensors


def check_tokenizer_json(path: str | Path, vocab: Vocabulary) -> None:
    """Checks the vocabulary against the Hugging Face tokenizer.json.

    tokenizer.json stores scores as float64; they must round to the float32
    scores of the SentencePiece model.
    """
    with open(path, encoding="utf-8") as f:
        hf_vocab = json.load(f)["model"]["vocab"]
    if [piece for piece, _ in hf_vocab] != vocab.pieces:
        raise ExportError("vocabulary differs from tokenizer.json")
    hf_scores = np.array([score for _, score in hf_vocab], dtype="<f4")
    if not np.array_equal(hf_scores, vocab.scores):
        raise ExportError("scores differ from tokenizer.json")


def download(repo: str, revision: str, cache_dir: str | None) -> dict[str, str]:
    from huggingface_hub import hf_hub_download

    files = {}
    for name in ("config.json", "model.safetensors", "sentencepiece.bpe.model", "tokenizer.json"):
        print(f"fetching {repo}/{name}", file=sys.stderr)
        files[name] = hf_hub_download(repo, name, revision=revision, cache_dir=cache_dir)
    return files


def export(files: dict[str, str], output: Path, group_size: int = 0) -> int:
    """Converts downloaded model files to a .temb file. Returns its size.

    With a group size, the word embeddings and encoder matrices are quantized
    to int8 (see quantize), which makes a version 2 file.
    """
    with open(files["config.json"], encoding="utf-8") as f:
        hf_config = json.load(f)
    tokenizer_class = hf_config.get("tokenizer_class", "")
    if not tokenizer_class.startswith("XLMRobertaTokenizer"):
        raise ExportError(f"unsupported tokenizer {tokenizer_class!r}")

    sp = spm_model.load_model(files["sentencepiece.bpe.model"])
    vocab = xlmr_vocabulary(sp)
    check_tokenizer_json(files["tokenizer.json"], vocab)

    config = model_config(
        hf_config, len(vocab.pieces), vocab.special, tokenizer_flags(sp.normalizer_spec)
    )
    weights = Safetensors(files["model.safetensors"])
    tensors = bert_tensors(weights, config)
    if group_size:
        tensors = quantize_tensors(tensors, group_size)
    tensors += tokenizer_tensors(vocab, sp.normalizer_spec.precompiled_charsmap)

    output.parent.mkdir(parents=True, exist_ok=True)
    size = temb.write_temb(output, config, tensors)
    temb.read_temb(output)  # check the layout of what was written
    return size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="commit, branch or tag")
    parser.add_argument(
        "--output", type=Path, required=True, help="path of the .temb file to write"
    )
    parser.add_argument("--cache-dir", help="huggingface_hub cache directory")
    parser.add_argument(
        "--quantize",
        choices=["int8"],
        help="store the word embeddings and encoder matrices as int8 (format version 2)",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=DEFAULT_GROUP_SIZE,
        help=f"columns per int8 scale (default {DEFAULT_GROUP_SIZE})",
    )
    args = parser.parse_args(argv)

    try:
        files = download(args.model, args.revision, args.cache_dir)
        size = export(files, args.output, args.group_size if args.quantize else 0)
    except (ExportError, temb.FormatError, spm_model.DecodeError) as error:
        print(f"export_model: {error}", file=sys.stderr)
        return 1
    print(f"wrote {args.output} ({size / 2**20:.1f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
