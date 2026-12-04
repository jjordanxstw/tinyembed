# 8. Contexts with one arena, and batches packed without padding

- Status: Accepted
- Date: 2026-12-04

## Context

The forward pass needs scratch memory for its activations: for
multilingual-e5-small about 15 KiB per token, so 7.5 MiB for a 512-token
text. The architecture promises that the forward pass does not allocate,
that a loaded model can be shared by threads, and a small C API that other
languages can call.

Callers also embed many texts at once. Python stacks pad a batch to its
longest text and pass an attention mask; padded positions cost compute and
memory, and in a scalar implementation batching gains nothing else yet.

Finally, the tests must compare every layer with PyTorch, and the hidden
states are internal to the forward pass. The tests link the library as
callers do, and a shared library exports only the public API.

## Decision

- **`te_context`.** `te_context_create(model, max_tokens)` computes the size
  of every buffer for `max_tokens` tokens, makes one allocation and divides
  it into 64-byte-aligned buffers. The forward pass only uses those. A
  context belongs to one thread at a time; the model stays read-only and
  shared. Tokenization still allocates (Phase 2 code), which `te_embed`
  documents.
- **`max_tokens` is also the sequence limit.** It defaults to the model's
  limit (`max_positions - position_offset`, 512 here); longer texts keep their
  first `max_tokens - 1` tokens and `</s>`, as Hugging Face's truncation does.
  A smaller context truncates earlier, like `max_seq_length` in
  sentence-transformers.
- **Packed batches.** `te_embed_batch` puts the tokens of several texts one
  after another in a pass of at most `max_tokens` tokens, and starts a new
  pass when the next text does not fit. The linear layers run on all tokens
  of the pass at once; attention, positions and pooling work per text. This
  is a block-diagonal attention mask without padding, and it gives the same
  result as Hugging Face's padded batch: there, masked keys get a score of
  `float32` minimum, whose softmax weight is exactly 0. Each row is computed
  the same way in any pass, so a text's embedding does not depend on the
  other texts, bit for bit. `te_embed` is a batch of one.
- **`te_hidden_states`.** A public function runs the encoder on given token
  IDs and returns the output of the embedding layer and of every block, like
  Hugging Face's `output_hidden_states=True`. It is what the real-model test
  uses, and it lets callers get token vectors for their own pooling.

## Alternatives considered

- **Allocate inside `te_embed`.** One call fewer for callers, but an
  allocation of megabytes per text, and no reuse between calls.
- **Padded batches with an explicit mask.** Matches the Python code line by
  line, but wastes compute and memory on padding, and the mask has to be
  built and checked.
- **An internal hook for layer outputs.** Keeps the public API smaller, but
  tests could not reach it in a shared-library build, and a callback API is
  harder to bind from other languages than a buffer.

## Consequences

- Memory use is fixed when a context is created and reported in the header
  documentation; running out of memory can only happen then.
- Phase 4 can split the linear layers of a pass across threads without
  changing the API: they already process every token of the pass together.
- A batch can contain texts of any length without padding cost; a context
  with a small `max_tokens` runs more, shorter passes.
- `te_hidden_states` is part of the API and must be kept working; it is
  documented as mainly for verification.
