/*
 * tinyembed-bench: measures how fast a model embeds a set of texts, one at a
 * time (latency) and all together (throughput). See docs/benchmarks.md.
 */
#if !defined(_WIN32)
#define _XOPEN_SOURCE 700 /* clock_gettime and getrusage */
#endif
#ifdef __APPLE__
#define _DARWIN_C_SOURCE /* ru_maxrss, which macOS hides in strict POSIX mode */
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS /* fopen */
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tinyembed/tinyembed.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <psapi.h>
#else
#include <sys/resource.h>
#include <time.h>
#endif

#define PROGRAM "tinyembed-bench"
#define MAX_TEXTS 1024

/* Used when no --texts file is given. */
static const char *const default_texts[] = {
    "query: how do I reset my password?",
    "query: วิธีเปลี่ยนรหัสผ่าน",
    ("passage: To reset your password, open the settings page, choose Security and follow the "
     "link that we send to your email address."),
    "passage: ร้านกาแฟเปิดทุกวันตั้งแต่เจ็ดโมงเช้าถึงหกโมงเย็น และมีที่จอดรถสำหรับลูกค้า",
};

static void print_usage(FILE *out) {
    fprintf(out,
            "usage: " PROGRAM " [--threads N] [--repeat N] [--warmup N] [--texts FILE] [--json] "
            "MODEL\n"
            "\n"
            "Embeds each text alone (--repeat times, after --warmup untimed runs) and then all\n"
            "texts as one batch (--repeat times), and reports latency and throughput.\n"
            "  --threads N   threads of the forward pass (default 1, 0: one per CPU)\n"
            "  --repeat N    timed runs (default 10)\n"
            "  --warmup N    untimed runs first (default 2)\n"
            "  --texts FILE  UTF-8 texts, one per line (default: four built-in texts)\n"
            "  --json        print the results as one JSON object\n");
}

static double now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER count, frequency;
    QueryPerformanceCounter(&count);
    QueryPerformanceFrequency(&frequency);
    return (double)count.QuadPart * 1000.0 / (double)frequency.QuadPart;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
#endif
}

/* Peak resident memory of the process in MiB, or 0 if unknown. */
static double peak_memory_mib(void) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof counters)) {
        return (double)counters.PeakWorkingSetSize / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return 0.0;
    }
#ifdef __APPLE__
    return (double)usage.ru_maxrss / (1024.0 * 1024.0); /* bytes */
#else
    return (double)usage.ru_maxrss / 1024.0; /* KiB */
#endif
#endif
}

/* Prints `text` as a JSON string, escaping quotes, backslashes and control characters. */
static void print_json_string(const char *text) {
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)text; *p != '\0'; p++) {
        if (*p == '"' || *p == '\\') {
            printf("\\%c", *p);
        } else if (*p < 0x20) {
            printf("\\u%04x", *p);
        } else {
            putchar(*p);
        }
    }
    putchar('"');
}

static int compare_doubles(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

/* The p-th percentile (0 to 100) of n sorted values, by the nearest-rank method. */
static double percentile(const double *sorted, size_t n, double p) {
    size_t rank = (size_t)(p / 100.0 * (double)n + 0.999999);
    return sorted[rank == 0 ? 0 : rank > n ? n - 1 : rank - 1];
}

/* Reads non-empty lines of a file into texts[]. Returns the count, or -1. */
static long read_texts(const char *path, char **texts, char **buffer) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return -1;
    }
    size_t size = 0;
    size_t capacity = 0;
    char *data = NULL;
    char chunk[4096];
    size_t n;
    while ((n = fread(chunk, 1, sizeof chunk, file)) > 0) {
        if (size + n + 1 > capacity) {
            capacity = (size + n + 1) * 2;
            char *grown = realloc(data, capacity);
            if (grown == NULL) {
                free(data);
                fclose(file);
                return -1;
            }
            data = grown;
        }
        memcpy(data + size, chunk, n);
        size += n;
    }
    fclose(file);
    if (data == NULL) {
        return 0;
    }
    data[size] = '\0';
    long count = 0;
    for (char *line = data; *line != '\0' && count < MAX_TEXTS;) {
        char *end = line + strcspn(line, "\r\n");
        char *next = end + strspn(end, "\r\n");
        *end = '\0';
        if (end > line) {
            texts[count++] = line;
        }
        line = next;
    }
    *buffer = data;
    return count;
}

/* Parses a non-negative decimal count. Returns 0 on success. */
static int parse_count(const char *text, size_t *out) {
    char *end = NULL;
    if (text[0] < '0' || text[0] > '9') {
        return -1;
    }
    unsigned long value = strtoul(text, &end, 10);
    if (*end != '\0') {
        return -1;
    }
    *out = (size_t)value;
    return 0;
}

int main(int argc, char **argv) {
    size_t n_threads = 1;
    size_t repeat = 10;
    size_t warmup = 2;
    const char *texts_path = NULL;
    int json = 0;
    int i = 1;
    for (; i < argc && strncmp(argv[i], "--", 2) == 0; i++) {
        size_t *count = strcmp(argv[i], "--threads") == 0  ? &n_threads
                        : strcmp(argv[i], "--repeat") == 0 ? &repeat
                        : strcmp(argv[i], "--warmup") == 0 ? &warmup
                                                           : NULL;
        if (count != NULL && i + 1 < argc && parse_count(argv[i + 1], count) == 0) {
            i++;
        } else if (strcmp(argv[i], "--texts") == 0 && i + 1 < argc) {
            texts_path = argv[++i];
        } else if (strcmp(argv[i], "--json") == 0) {
            json = 1;
        } else {
            print_usage(stderr);
            return 2;
        }
    }
    if (i + 1 != argc || repeat == 0) {
        print_usage(stderr);
        return 2;
    }
    const char *model_path = argv[i];

    static char *texts[MAX_TEXTS];
    char *buffer = NULL;
    long n_texts = (long)(sizeof default_texts / sizeof default_texts[0]);
    if (texts_path != NULL) {
        n_texts = read_texts(texts_path, texts, &buffer);
        if (n_texts <= 0) {
            fprintf(stderr, PROGRAM ": cannot read texts from '%s'\n", texts_path);
            return 1;
        }
    } else {
        for (long t = 0; t < n_texts; t++) {
            texts[t] = (char *)default_texts[t];
        }
    }

    double start = now_ms();
    te_model *model = NULL;
    te_context *ctx = NULL;
    te_status status = te_model_load(model_path, &model);
    if (status == TE_OK) {
        status = te_context_create(model, 0, &ctx);
    }
    if (status == TE_OK) {
        status = te_context_set_threads(ctx, n_threads);
    }
    double load_ms = now_ms() - start;
    if (status != TE_OK) {
        fprintf(stderr, PROGRAM ": cannot load '%s': %s\n", model_path, te_status_string(status));
        te_context_free(ctx);
        te_model_free(model);
        free(buffer);
        return 1;
    }

    const size_t dim = te_model_get_config(model)->hidden_size;
    const size_t max_tokens = te_context_max_tokens(ctx);
    const te_tensor *probe = NULL;
    te_model_find_tensor(model, "encoder.layer.0.output.dense.weight", &probe);
    const char *weights = probe != NULL && probe->dtype == TE_DTYPE_I8 ? "int8" : "f32";

    size_t sizes[MAX_TEXTS];
    size_t n_tokens = 0;
    size_t longest = 0;
    for (long t = 0; t < n_texts; t++) {
        size_t n = 0;
        sizes[t] = strlen(texts[t]);
        te_tokenize(model, texts[t], sizes[t], NULL, 0, &n);
        n = n < max_tokens ? n : max_tokens;
        n_tokens += n;
        longest = n > longest ? n : longest;
    }

    float *embeddings = malloc((size_t)n_texts * dim * sizeof *embeddings);
    double *single = malloc((size_t)n_texts * repeat * sizeof *single);
    double *batch = malloc(repeat * sizeof *batch);
    if (embeddings == NULL || single == NULL || batch == NULL) {
        status = TE_ERR_OUT_OF_MEMORY;
    }

    /* One text at a time. */
    double single_total = 0.0;
    for (long t = 0; t < n_texts && status == TE_OK; t++) {
        for (size_t r = 0; r < warmup + repeat && status == TE_OK; r++) {
            double t0 = now_ms();
            status = te_embed(ctx, texts[t], sizes[t], embeddings, dim);
            double elapsed = now_ms() - t0;
            if (r >= warmup) {
                single[(size_t)t * repeat + (r - warmup)] = elapsed;
                single_total += elapsed;
            }
        }
    }
    /* All texts in one batch. */
    for (size_t r = 0; r < warmup + repeat && status == TE_OK; r++) {
        double t0 = now_ms();
        status = te_embed_batch(ctx, (const char *const *)texts, sizes, (size_t)n_texts, embeddings,
                                (size_t)n_texts * dim);
        if (r >= warmup) {
            batch[r - warmup] = now_ms() - t0;
        }
    }
    if (status != TE_OK) {
        fprintf(stderr, PROGRAM ": cannot embed: %s\n", te_status_string(status));
    } else {
        const size_t n_single = (size_t)n_texts * repeat;
        qsort(single, n_single, sizeof *single, compare_doubles);
        qsort(batch, repeat, sizeof *batch, compare_doubles);
        const double p50 = percentile(single, n_single, 50.0);
        const double p95 = percentile(single, n_single, 95.0);
        const double mean = single_total / (double)n_single;
        const double single_tps = (double)n_tokens * (double)repeat / single_total * 1000.0;
        const double batch_ms = percentile(batch, repeat, 50.0);
        const double texts_ps = (double)n_texts / batch_ms * 1000.0;
        const double batch_tps = (double)n_tokens / batch_ms * 1000.0;
        const double memory = peak_memory_mib();
        if (json) {
            printf("{\"model\": ");
            print_json_string(model_path);
            printf(", \"weights\": \"%s\", \"kernels\": \"%s\", \"threads\": %lu, "
                   "\"texts\": %ld, \"tokens\": %lu, \"longest\": %lu, \"repeat\": %lu, "
                   "\"load_ms\": %.3f, \"single\": {\"p50_ms\": %.4f, \"p95_ms\": %.4f, "
                   "\"mean_ms\": %.4f, \"tokens_per_s\": %.1f}, \"batch\": {\"median_ms\": %.4f, "
                   "\"texts_per_s\": %.2f, \"tokens_per_s\": %.1f}, \"peak_memory_mib\": %.1f}\n",
                   weights, te_context_kernels(ctx), (unsigned long)te_context_threads(ctx),
                   n_texts, (unsigned long)n_tokens, (unsigned long)longest, (unsigned long)repeat,
                   load_ms, p50, p95, mean, single_tps, batch_ms, texts_ps, batch_tps, memory);
        } else {
            printf("model:        %s (%s weights)\n", model_path, weights);
            printf("kernels:      %s, %lu thread(s)\n", te_context_kernels(ctx),
                   (unsigned long)te_context_threads(ctx));
            printf("texts:        %ld, %lu tokens (longest %lu), %lu timed runs\n", n_texts,
                   (unsigned long)n_tokens, (unsigned long)longest, (unsigned long)repeat);
            printf("load:         %.1f ms\n", load_ms);
            printf("single text:  p50 %.3f ms, p95 %.3f ms, mean %.3f ms, %.0f tokens/s\n", p50,
                   p95, mean, single_tps);
            printf("batch:        %.3f ms (median), %.1f texts/s, %.0f tokens/s\n", batch_ms,
                   texts_ps, batch_tps);
            printf("peak memory:  %.1f MiB\n", memory);
        }
    }

    free(batch);
    free(single);
    free(embeddings);
    te_context_free(ctx);
    te_model_free(model);
    free(buffer);
    return status == TE_OK ? 0 : 1;
}
