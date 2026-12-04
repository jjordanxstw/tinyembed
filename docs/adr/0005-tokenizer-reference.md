# 5. Match transformers' AutoTokenizer, not tokenizer.json alone

- Status: Accepted
- Date: 2026-12-04

## Context

The tokenizer must produce exactly the token IDs the model expects, and the
tests need a reference to compare with. For multilingual-e5-small there are
three candidates, and they disagree on some inputs:

| Input | SentencePiece + fairseq IDs | `tokenizer.json` (tokenizers 0.23) | `AutoTokenizer` (transformers 5.26) |
|---|---|---|---|
| `"trail "` | `0 141037 2` | `0 141037 6 2` | `0 141037 2` |
| `"x <mask> y"` | `<mask>` as plain text | `0 1022 6 250001 113 2` | `0 1022 250001 113 2` |
| `" "` | `0 2` | `0 6 2` | `0 2` |

transformers 5 no longer runs the model's `tokenizer.json` pipeline as is:
it builds the XLM-RoBERTa tokenizer itself, with a `Precompiled` normalizer
followed by `WhitespaceSplit` and `Metaspace`. The `tokenizer.json` in the
repository was written by an older converter and collapses spaces instead.
On ordinary text all three agree.

## Decision

The reference is `AutoTokenizer.from_pretrained` from transformers 5.x at
the pinned model revision, which is what sentence-transformers and the model
card's example use today. `tools/make_tokenizer_cases.py` records the exact
transformers and tokenizers versions in the generated file. The C tokenizer
reproduces its pipeline (docs/tokenizer.md), including special tokens written
in the input and per-grapheme normalization.

## Alternatives considered

- **`tokenizer.json` with the `tokenizers` library.** Pinned with the model,
  so it does not change with a transformers release, but it is not what
  current users of the model get, and its whitespace handling is a conversion
  artifact rather than how the model was trained.
- **SentencePiece with the fairseq offset.** The original algorithm, but no
  current Python stack uses it for this model, and it treats `<mask>` written
  in text as plain text.

## Consequences

- tinyembed's IDs match the Python stack that people use to compute
  reference embeddings, which Phase 3 needs for its comparisons.
- A future transformers release could change this tokenizer again. The
  generated file records the versions it came from, and regenerating it shows
  any difference.
- Special tokens written in the input are honoured, as in Hugging Face. An
  option to treat them as text can be added if callers need it.
