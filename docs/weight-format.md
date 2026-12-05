# The .temb weight format, versions 1 and 2

A `.temb` file holds everything tinyembed needs to run one model: the
hyperparameters, the weights and the tokenizer vocabulary. It is designed to
be memory-mapped and used in place, without parsing or copying
([ADR 0003](adr/0003-flat-memory-mappable-weight-format.md)).

The exporter in `tools/` writes these files and the loader in `src/model.c`
reads them. Both follow this document, and the tests check that they agree
byte for byte. Any change to the layout needs a new format version.

## Conventions

- All integers are unsigned and little-endian unless stated otherwise.
  `u32` is 4 bytes, `u64` is 8 bytes, `f32` is an IEEE 754 binary32 value.
- Offsets are absolute byte offsets from the start of the file.
- Multi-dimensional data is stored row-major: the last dimension is
  contiguous. Shapes are listed outermost dimension first, so a PyTorch
  `nn.Linear(in, out)` weight has shape `out x in`.

## Layout

```text
offset 0                   +--------------------------+
                           | header (128 bytes)       |
tensor_table_offset        +--------------------------+
                           | tensor table             |
                           | tensor_count x 104 bytes |
                           +--------------------------+
                           | zero padding             |
first tensor (64-aligned)  +--------------------------+
                           | tensor data              |
                           | (each tensor 64-aligned, |
                           |  zero padding between)   |
file_size                  +--------------------------+
```

The exporter writes the tensor table straight after the header and the
tensors in table order, but readers must not rely on either.

## Header

| Offset | Type | Field | Meaning |
|---:|---|---|---|
| 0 | `u8[4]` | `magic` | `TEMB` (`54 45 4D 42`) |
| 4 | `u32` | `version` | Format version, `1` or `2` (see [Versions](#versions)) |
| 8 | `u64` | `file_size` | Size of the whole file in bytes |
| 16 | `u64` | `tensor_table_offset` | Offset of the tensor table, at least 128 |
| 24 | `u32` | `tensor_count` | Number of tensor table entries, at least 1 |
| 28 | `u32` | `arch` | Model architecture, see below |
| 32 | `u32` | `n_layers` | Number of encoder blocks |
| 36 | `u32` | `hidden_size` | Width of the token vectors |
| 40 | `u32` | `n_heads` | Attention heads; must divide `hidden_size` |
| 44 | `u32` | `intermediate_size` | Width of the feed-forward layer |
| 48 | `u32` | `vocab_size` | Rows of the word embedding matrix |
| 52 | `u32` | `max_positions` | Rows of the position embedding matrix |
| 56 | `u32` | `type_vocab_size` | Rows of the token type embedding matrix |
| 60 | `u32` | `position_offset` | Position ID of the first token (0 for BERT, 2 for RoBERTa) |
| 64 | `f32` | `layer_norm_eps` | Epsilon of the layer norms; positive and finite |
| 68 | `u32` | `activation` | Feed-forward activation, see below |
| 72 | `u32` | `pooling` | Pooling of token vectors, see below |
| 76 | `u32` | `tokenizer_type` | Tokenizer algorithm, see below |
| 80 | `u32` | `n_tokens` | Tokenizer vocabulary size; at most `vocab_size` |
| 84 | `u32` | `bos_id` | Token added at the start of a sequence |
| 88 | `u32` | `eos_id` | Token added at the end of a sequence |
| 92 | `u32` | `pad_id` | Padding token |
| 96 | `u32` | `unk_id` | Token for text that is not in the vocabulary |
| 100 | `u32` | `tokenizer_flags` | SentencePiece normalizer settings, see below |
| 104 | `u8[24]` | reserved | Written as zero, ignored by readers |

All sizes and counts must be at least 1, and `position_offset` must be less
than `max_positions`.

### Enumerations

| Field | Value | Meaning |
|---|---:|---|
| `arch` | 1 | BERT-style encoder: post-layer-norm blocks, learned absolute position embeddings and token type embeddings |
| `activation` | 1 | Exact GELU, `x * Phi(x)`, computed with `erf` |
| `pooling` | 1 | Mean over the tokens of the sequence |
| `tokenizer_type` | 1 | SentencePiece unigram language model |

Other values are reserved. The loader rejects them as unsupported, so an
older library fails cleanly on a file that needs a newer one.

### Tokenizer flags

| Bit | Name | SentencePiece setting |
|---:|---|---|
| 0 | `ADD_DUMMY_PREFIX` | `add_dummy_prefix`: prepend a space to the input |
| 1 | `REMOVE_EXTRA_WHITESPACES` | `remove_extra_whitespaces`: trim and collapse whitespace |
| 2 | `ESCAPE_WHITESPACES` | `escape_whitespaces`: write spaces as U+2581 |

The other bits must be zero.

## Tensor table

Each entry is 104 bytes:

| Offset | Type | Field | Meaning |
|---:|---|---|---|
| 0 | `u8[64]` | `name` | ASCII name, NUL-terminated and NUL-padded |
| 64 | `u64` | `offset` | Offset of the data; a multiple of 64 |
| 72 | `u64` | `size` | Size of the data in bytes |
| 80 | `u32` | `dtype` | Element type, see below |
| 84 | `u32` | `n_dims` | Number of dimensions, 1 to 4 |
| 88 | `u32[4]` | `shape` | Dimensions, outermost first; entries past `n_dims` are 1 |

| `dtype` | Name | Element size |
|---:|---|---:|
| 0 | `f32` | 4 |
| 1 | `f16` | 2 |
| 2 | `i32` | 4 |
| 3 | `i8` | 1 |
| 4 | `u8` | 1 |

Names use only `A-Z`, `a-z`, `0-9`, `.`, `_` and `-`, are 1 to 63 bytes long
and are unique. Every dimension is at least 1 and `size` equals the product
of the dimensions times the element size, so there are no empty tensors.

## Versions

Version 2 adds int8 matrix weights ([Quantized weights](#quantized-weights));
everything else is the same as in version 1. The version in a file is the
lowest one that can read it: the exporter writes version 1 unless the file
holds int8 weights. A reader that only knows version 1 rejects a version 2
file as an unsupported version instead of misreading it.

## Validation

The loader checks, before it uses any of the data:

1. The file is at least 128 bytes and starts with the magic.
2. The version is 1 or 2.
3. `file_size` equals the actual size: smaller files are truncated, larger
   ones have unexpected trailing data.
4. The tensor table starts after the header and ends inside the file.
5. The enumerations and flags are known values and the hyperparameters are
   consistent.
6. Each entry is well formed (name, dtype, dimensions, size), its data lies
   inside the file without integer overflow, its offset is 64-byte aligned,
   and it starts after the tensor table.
7. No two tensors overlap and no two have the same name.
8. Every tensor the architecture needs is present with the right dtype and
   shape. Extra tensors are allowed and ignored. Int8 weights need version 2
   and a valid scale tensor.
9. The tokenizer data is consistent (see below).

The file must not change while it is loaded: the model reads it through the
memory map.

## Tensors for `arch` = 1 (BERT)

Names follow the Hugging Face `BertModel` checkpoint. All are `f32`, except
that in a version 2 file the matrices marked *q* may be int8 (see below). `H`
is `hidden_size` and `I` is `intermediate_size`.

| Name | Shape |
|---|---|
| `embeddings.word_embeddings.weight` *q* | `vocab_size x H` |
| `embeddings.position_embeddings.weight` | `max_positions x H` |
| `embeddings.token_type_embeddings.weight` | `type_vocab_size x H` |
| `embeddings.LayerNorm.weight`, `.bias` | `H` |

For each layer `L` from 0 to `n_layers - 1`, with the prefix
`encoder.layer.L.`:

| Name | Shape |
|---|---|
| `attention.self.query.weight`, `key.weight`, `value.weight` *q* | `H x H` |
| `attention.self.query.bias`, `key.bias`, `value.bias` | `H` |
| `attention.output.dense.weight` *q* | `H x H` |
| `attention.output.dense.bias` | `H` |
| `attention.output.LayerNorm.weight`, `.bias` | `H` |
| `intermediate.dense.weight` *q* | `I x H` |
| `intermediate.dense.bias` | `I` |
| `output.dense.weight` *q* | `H x I` |
| `output.dense.bias` | `H` |
| `output.LayerNorm.weight`, `.bias` | `H` |

The pooler (`pooler.dense.*`) is not used by mean pooling and is not exported.

### Quantized weights

In a version 2 file, a matrix marked *q* above, with shape `rows x cols`, may
be stored as `i8` with the same name and shape, together with an `f32` tensor
named `<name>.scale` of shape `rows x groups`, where `groups` divides `cols`.
With `G = cols / groups` columns per group, element `[r][c]` stands for

```text
w[r][c] = q[r][c] * scale[r][c / G]
```

Every scale must be finite and not negative. The exporter
(`export_model.py --quantize int8 --group-size G`, default `G = 64`) picks for
each group `scale = max(|w|) / 127` and `q = round(w / scale)`, rounding ties
to even, in float32 arithmetic, and writes the scale tensor right after its
weight. Readers must not rely on the order. Accuracy and speed are discussed
in [performance.md](performance.md).

## Tokenizer tensors

The vocabulary is stored in token ID order, so the position of a piece is its
ID in the model. `N` is `n_tokens`.

| Name | dtype | Shape | Contents |
|---|---|---|---|
| `tokenizer.pieces` | `u8` | any length | All pieces as UTF-8, concatenated without separators |
| `tokenizer.piece_offsets` | `i32` | `N + 1` | Piece `i` is bytes `[offsets[i], offsets[i+1])` of `tokenizer.pieces` |
| `tokenizer.scores` | `f32` | `N` | Unigram log probabilities; finite |
| `tokenizer.types` | `u8` | `N` | SentencePiece piece types, see below |
| `tokenizer.charsmap` | `u8` | any length | Optional: SentencePiece precompiled normalization map |

The offsets start at 0, increase strictly (every piece is non-empty) and end
at the length of `tokenizer.pieces`. The token at `unk_id` has type
`UNKNOWN`; the tokens at `bos_id`, `eos_id` and `pad_id` have type `CONTROL`.

| Type | Name | Meaning |
|---:|---|---|
| 1 | `NORMAL` | Ordinary piece |
| 2 | `UNKNOWN` | The unknown token |
| 3 | `CONTROL` | Special token that never comes from text, such as `<s>` |
| 4 | `USER_DEFINED` | Piece that is always matched as a whole |
| 5 | `UNUSED` | Piece that is never produced |
| 6 | `BYTE` | Byte fallback piece, such as `<0x41>` |

`tokenizer.charsmap` is the `precompiled_charsmap` of the SentencePiece
`NormalizerSpec`, copied unchanged: a double-array trie that maps input
strings to their normalized form. The loader checks that the trie size is a
positive multiple of 4 that fits in the tensor and that the last replacement
string ends with NUL; every lookup checks its trie indexes, so a damaged trie
cannot cause reads outside the tensor.

### XLM-RoBERTa token IDs

Models with an XLM-RoBERTa tokenizer, such as multilingual-e5-small, do not
use SentencePiece IDs directly. fairseq, which trained them, put four special
tokens first and shifted the SentencePiece vocabulary up by one:

| Model ID | Piece | SentencePiece ID |
|---:|---|---:|
| 0 | `<s>` | 1 |
| 1 | `<pad>` | none |
| 2 | `</s>` | 2 |
| 3 | `<unk>` | 0 |
| `i + 1` for `i >= 3` | SentencePiece piece `i` | `i` |
| last | `<mask>` | none |

The exporter writes the vocabulary in model ID order with this mapping
applied, and gives `<pad>` and `<mask>` the `CONTROL` type and a score of 0.
