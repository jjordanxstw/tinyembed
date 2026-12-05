# Forward pass (fp32)

`te_embed` turns text into an embedding in five steps: tokenize, embed the
tokens, run the encoder blocks, average the token vectors and normalize the
average. The code is in `src/encoder.c` and its kernels in `src/kernels.c`;
both are plain, single-threaded C in single precision. For
multilingual-e5-small the result matches PyTorch to within 2e-7 per
embedding value (see [Accuracy](#accuracy)).

The model is a BERT encoder (Devlin et al., 2019) with the XLM-RoBERTa
vocabulary (Conneau et al., 2020), trained for embeddings as described by
Wang et al. (2024). The equations below follow the Hugging Face `BertModel`
that the reference outputs come from.

## Sizes

| Symbol | Meaning | multilingual-e5-small |
|---|---|---:|
| `T` | tokens in the sequence, `<s>` and `</s>` included | 2 to 512 |
| `H` | hidden size | 384 |
| `A` | attention heads | 12 |
| `d` | head size, `H / A` | 32 |
| `I` | intermediate (feed-forward) size | 1536 |
| `L` | encoder blocks | 12 |
| `eps` | layer norm epsilon | 1e-12 |
| `p0` | position of the first token (`position_offset`) | 0 |

## Steps

### 1. Tokens

The text is tokenized like `te_tokenize` ([tokenizer.md](tokenizer.md)):
`<s>`, the pieces, `</s>`. A context runs sequences of at most `max_tokens`
tokens (by default the model's limit, `max_positions - position_offset` =
512). A longer sequence keeps its first `max_tokens - 1` IDs and ends with
`</s>`, which is what Hugging Face's `truncation=True, max_length=512` gives.

### 2. Embeddings

```text
x_t = LayerNorm((E_word[id_t] + E_type[0]) + E_pos[p0 + t])     for t = 0 .. T-1

LayerNorm(v) = (v - mean(v)) / sqrt(var(v) + eps) * gamma + beta
```

`mean` and the biased `var` are over the `H` values of one token. Every
token has token type 0, as when `BertModel` gets no `token_type_ids`. The
additions are done in Hugging Face's order.

`BertModel` numbers positions from 0 (its `position_ids` buffer is
`0, 1, 2, ...`), so the exporter writes `position_offset = 0` even though
the tokenizer comes from XLM-RoBERTa, whose own model starts at 2 (the
padding index plus one). `tools/make_reference.py` checks the buffer, and a
wrong offset shows up in layer 0 of the comparison below. A model with
an offset loses those positions from its limit.

### 3. Encoder blocks

Each block maps `X` (`T x H`) to a new `X` with post-layer-norm residuals.
`W` matrices are stored as in PyTorch's `nn.Linear`, `out x in`, so
`X W^T` multiplies each token row by each weight row, both contiguous.

```text
Q = X Wq^T + bq        K = X Wk^T + bk        V = X Wv^T + bv          (T x H each)

for each head h, with Q_h, K_h, V_h its d columns:
    S_h = Q_h K_h^T * (1 / sqrt(d))                                       (T x T)
    P_h = softmax over each row of S_h
    O_h = P_h V_h                                                          (T x d)

R  = LayerNorm(concat(O_1 .. O_A) Wo^T + bo + X)
X' = LayerNorm(GELU(R W1^T + b1) W2^T + b2 + R)

GELU(z) = z * Phi(z) = z / 2 * (1 + erf(z / sqrt(2)))
```

GELU is the exact form (Hendrycks and Gimpel, 2016), which is what
`hidden_act = "gelu"` means in Hugging Face, not the tanh approximation.
`Phi` is computed from `erfc` with a Chebyshev approximation whose relative
error is below 1.2e-7 (Press et al., *Numerical Recipes*, section 6.2), so
the result is within 2e-7 |z| of the exact GELU
([ADR 0012](adr/0012-exp-and-erf-without-the-c-library.md)).
Softmax subtracts the row maximum before `exp`, so no input can overflow.
The implementation never stores `S_h`: for each query it computes one row of
scores into a buffer of `T` floats, applies softmax and accumulates the
weighted value rows.

### 4. Pooling and normalization

```text
e = (x_0 + ... + x_{T-1}) / T          over the final token vectors
embedding = e / max(||e||, 1e-12)
```

This is the mean pooling over the attention mask from the model card,
followed by `torch.nn.functional.normalize`. `<s>` and `</s>` are included,
as they are in the mask.

## Batches

`te_embed_batch` packs the tokens of several texts one after another into a
pass of at most `max_tokens` rows, and starts a new pass when the next text
does not fit. The linear layers, GELU and layer norms run on all rows of the
pass; positions restart at `p0` for each text, attention only looks at keys
of the same text, and pooling averages each text separately. This equals a
padded batch with an attention mask: Hugging Face adds the `float32` minimum
to masked scores, so their softmax weight is exactly 0. Every row is computed
the same way whatever else is in the pass, so batched and single embeddings
are identical bit for bit. See
[ADR 0008](adr/0008-contexts-and-packed-batches.md).

## Memory

Weights are used in place from the memory-mapped file (row-major,
64-byte aligned). Activations live in one block that `te_context_create`
allocates and divides into 64-byte-aligned buffers; the forward pass
allocates nothing. With `N = max_tokens`:

| Buffer | Floats | Holds |
|---|---:|---|
| `hidden` | `N x H` | input and output of each block |
| `query`, `key`, `value` | `N x H` each | projections |
| `attention` | `N x H` | head outputs, concatenated |
| `residual` | `N x H` | `R`, the attention sub-block output |
| `intermediate` | `N x I` | feed-forward activations |
| `scores` | `N` | attention weights of one query |

plus three integer arrays of `N` entries (token IDs, sequence lengths, and
the IDs of the text being tokenized) and a table of weight pointers. That is
`4 x (6H + I + 1) + 16` bytes per token: about 15 KiB for
multilingual-e5-small, 7.5 MiB at 512 tokens. Tokenization, which runs
before the forward pass, does allocate.

## Numerics

- Dot products, and so the matrix multiplies and attention scores, are
  summed in order in single precision. PyTorch's matrix multiply sums in a
  different, blocked order, which is the main source of the differences
  below.
- Layer norm statistics, the softmax denominator, the pooled mean and the
  L2 norm are summed in double precision. These are cheap (once per token or
  per row) and keep cancellation out of the variance.
- `exp` (in softmax and GELU) and `erfc` are computed by tinyembed itself
  (`te_exp`: range reduction and the Cephes polynomial, relative error
  8e-8), not by the C library, whose speed varies by a factor of up to 15
  between platforms. Only `sqrt` comes from the C library, and it is
  correctly rounded everywhere. GCC and Clang on x86-64 give identical
  results in Debug and Release builds.

## Accuracy

`tests/test_forward_model.c` compares the real model with the PyTorch
outputs in `tests/data/forward_reference.txt`
([ADR 0007](adr/0007-reference-outputs-for-the-forward-pass.md)): eight
Thai, English, mixed and empty texts, one of them truncated from 616 to 512
tokens. For four texts it checks every hidden state, through the token norms
and four sampled dimensions; for all eight, the full embedding.

| Check | Largest difference (GCC, x86-64) | Tolerance |
|---|---:|---:|
| Hidden-state values, any of the 13 layers | 1.6e-6 | 5e-5 |
| Token norms, relative | 5.3e-7 | 1e-5 |
| Embedding values | 1.7e-7 | 5e-6 |
| Cosine similarity of embeddings | 1 - 7.3e-13 | at least 0.999999 |

Hidden-state values are up to about 8 in magnitude, so the absolute
differences are a few parts in ten million. The difference does not grow
from layer to layer: layer norms keep each layer's error at rounding level.
The tolerances are about 30 times the measured differences, which leaves room
for other compilers (for example fused multiply-add on ARM) and math
libraries but still catches real mistakes by a wide margin: with the position
offset set to 2 instead of 0, layer 0 already differs by 0.39.

`tests/test_forward.c` checks the same code on the tiny fixture model with
pseudo-random weights against an independent double-precision
implementation, to within 1e-5, and also covers truncation, packing, a
non-zero position offset and argument errors. It needs no download.

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
- Devlin et al., [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805), 2019.
- Ba, Kiros and Hinton, [Layer Normalization](https://arxiv.org/abs/1607.06450), 2016.
- Hendrycks and Gimpel, [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415), 2016.
- Conneau et al., [Unsupervised Cross-lingual Representation Learning at Scale](https://arxiv.org/abs/1911.02116), 2020.
- Wang et al., [Multilingual E5 Text Embeddings: A Technical Report](https://arxiv.org/abs/2402.05672), 2024.
- [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) model card (pooling and normalization).
