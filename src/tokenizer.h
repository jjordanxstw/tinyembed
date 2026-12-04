/*
 * SentencePiece unigram tokenizer, matching the Hugging Face tokenizer of
 * XLM-RoBERTa models (see docs/tokenizer.md). Internal to the library.
 */
#ifndef TINYEMBED_TOKENIZER_H
#define TINYEMBED_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#include "tinyembed/tinyembed.h"

typedef struct te_tokenizer {
    uint32_t n_tokens;
    const unsigned char *pieces; /* concatenated UTF-8 pieces */
    const uint32_t *offsets;     /* n_tokens + 1 piece boundaries */
    const float *scores;         /* n_tokens log probabilities */
    const unsigned char *types;  /* n_tokens SentencePiece piece types */
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t unk_id;
    double unk_score; /* lowest score minus 10, as in Hugging Face tokenizers */
    size_t max_piece_size;

    uint32_t *slots; /* hash table of piece -> id + 1 (0 marks an empty slot) */
    size_t slot_mask;

    uint32_t *specials; /* pieces matched literally in the input, longest first */
    size_t n_specials;

    /* Normalization map (darts-clone double-array trie); n_units is 0 if absent. */
    const unsigned char *units;
    size_t n_units;
    const char *normalized;
    size_t normalized_size;
} te_tokenizer;

/*
 * Builds the lookup structures from the model's tokenizer tensors, which the
 * loader has already validated. `charsmap` may be NULL. Returns
 * TE_ERR_BAD_MODEL if the normalization map is malformed.
 */
te_status te_tokenizer_init(te_tokenizer *tok, const te_model_config *config,
                            const te_tensor *pieces, const te_tensor *offsets,
                            const te_tensor *scores, const te_tensor *types,
                            const te_tensor *charsmap);

/* Releases what te_tokenizer_init allocated. Accepts a zeroed tokenizer. */
void te_tokenizer_free(te_tokenizer *tok);

/* Implements te_tokenize; arguments are already checked. */
te_status te_tokenizer_encode(const te_tokenizer *tok, const unsigned char *text, size_t size,
                              int32_t *ids, size_t max_ids, size_t *n_ids);

#endif /* TINYEMBED_TOKENIZER_H */
