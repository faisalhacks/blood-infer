// Equivalent C baseline for Q8_0 and Q4_0 512x512 matvec (clang -O3).
// Mirrors blood-infer/quant.blood block layouts and inner loops.
//
// Build & run:
//   clang -O3 -o bench/bench_c bench/bench_matvec.c -lm
//   ./bench/bench_c

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define BLOCK_SIZE 32
#define ROWS 512
#define COLS 512
#define ITERS 1000

typedef struct {
    float scale;
    int8_t quants[BLOCK_SIZE];
} Q8Block;

typedef struct {
    float scale;
    uint8_t packed[BLOCK_SIZE / 2];
} Q4Block;

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline float clampf(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static void quantize_q8_row(const float *xs, size_t n, Q8Block *out) {
    size_t nb = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    for (size_t bi = 0; bi < nb; bi++) {
        size_t start = bi * BLOCK_SIZE;
        size_t count = n - start < BLOCK_SIZE ? n - start : BLOCK_SIZE;
        float amax = 0.0f;
        for (size_t i = 0; i < count; i++) {
            float a = fabsf(xs[start + i]);
            if (a > amax) amax = a;
        }
        float scale = amax / 127.0f;
        float inv_scale = scale > 0.0f ? 1.0f / scale : 0.0f;
        out[bi].scale = scale;
        for (size_t i = 0; i < BLOCK_SIZE; i++) {
            if (i < count) {
                float v = clampf(roundf(xs[start + i] * inv_scale), -127.0f, 127.0f);
                out[bi].quants[i] = (int8_t)v;
            } else {
                out[bi].quants[i] = 0;
            }
        }
    }
}

static void quantize_q4_row(const float *xs, size_t n, Q4Block *out) {
    size_t nb = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    for (size_t bi = 0; bi < nb; bi++) {
        size_t start = bi * BLOCK_SIZE;
        size_t count = n - start < BLOCK_SIZE ? n - start : BLOCK_SIZE;
        float amax = 0.0f;
        for (size_t i = 0; i < count; i++) {
            float a = fabsf(xs[start + i]);
            if (a > amax) amax = a;
        }
        float scale = amax / 7.0f;
        float inv_scale = scale > 0.0f ? 1.0f / scale : 0.0f;
        out[bi].scale = scale;
        for (size_t p = 0; p < BLOCK_SIZE / 2; p++) {
            size_t i0 = p * 2;
            size_t i1 = i0 + 1;
            uint8_t q0 = i0 < count
                ? (uint8_t)(clampf(roundf(xs[start + i0] * inv_scale), -8.0f, 7.0f) + 8.0f)
                : 8;
            uint8_t q1 = i1 < count
                ? (uint8_t)(clampf(roundf(xs[start + i1] * inv_scale), -8.0f, 7.0f) + 8.0f)
                : 8;
            out[bi].packed[p] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

static void matvec_q8(const Q8Block *m, size_t rows, size_t cols, const float *x, float *out) {
    size_t nb = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
    for (size_t r = 0; r < rows; r++) {
        const Q8Block *row = m + r * nb;
        float sum = 0.0f;
        for (size_t bi = 0; bi < nb; bi++) {
            size_t start = bi * BLOCK_SIZE;
            size_t count = cols - start < BLOCK_SIZE ? cols - start : BLOCK_SIZE;
            const Q8Block *b = &row[bi];
            float acc = 0.0f;
            for (size_t i = 0; i < count; i++) {
                acc += (float)b->quants[i] * x[start + i];
            }
            sum += b->scale * acc;
        }
        out[r] = sum;
    }
}

static void matvec_q4(const Q4Block *m, size_t rows, size_t cols, const float *x, float *out) {
    size_t nb = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
    for (size_t r = 0; r < rows; r++) {
        const Q4Block *row = m + r * nb;
        float sum = 0.0f;
        for (size_t bi = 0; bi < nb; bi++) {
            size_t start = bi * BLOCK_SIZE;
            size_t count = cols - start < BLOCK_SIZE ? cols - start : BLOCK_SIZE;
            const Q4Block *b = &row[bi];
            float acc = 0.0f;
            for (size_t i = 0; i < count; i++) {
                uint8_t byte = b->packed[i / 2];
                uint8_t nib = (i % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
                int64_t s = (int64_t)nib - 8;
                acc += (float)s * x[start + i];
            }
            sum += b->scale * acc;
        }
        out[r] = sum;
    }
}

int main(void) {
    size_t nb = (COLS + BLOCK_SIZE - 1) / BLOCK_SIZE;
    float *w = (float *)malloc(sizeof(float) * ROWS * COLS);
    float *x = (float *)malloc(sizeof(float) * COLS);
    float *out = (float *)malloc(sizeof(float) * ROWS);
    Q8Block *m8 = (Q8Block *)malloc(sizeof(Q8Block) * ROWS * nb);
    Q4Block *m4 = (Q4Block *)malloc(sizeof(Q4Block) * ROWS * nb);

    for (size_t r = 0; r < ROWS; r++) {
        for (size_t c = 0; c < COLS; c++) {
            int64_t v = (int64_t)((r * 7 + c * 3 + 11) % 31) - 15;
            w[r * COLS + c] = (float)v * 0.05f;
        }
    }
    for (size_t c = 0; c < COLS; c++) {
        int64_t v = (int64_t)((c * 5 + 3) % 19) - 9;
        x[c] = (float)v * 0.1f;
    }
    for (size_t r = 0; r < ROWS; r++) {
        quantize_q8_row(w + r * COLS, COLS, m8 + r * nb);
        quantize_q4_row(w + r * COLS, COLS, m4 + r * nb);
    }

    for (size_t i = 0; i < 10; i++) matvec_q8(m8, ROWS, COLS, x, out);
    double checksum_q8 = 0.0;
    uint64_t t0 = now_ns();
    for (size_t i = 0; i < ITERS; i++) {
        matvec_q8(m8, ROWS, COLS, x, out);
        checksum_q8 += (double)out[0] + (double)out[ROWS - 1];
    }
    uint64_t ns_q8 = now_ns() - t0;
    double ms_q8_total = (double)ns_q8 / 1e6;
    double ms_q8_op = ms_q8_total / (double)ITERS;
    double m_elems_q8 = ((double)ROWS * COLS * ITERS) / ((double)ns_q8 / 1e3);

    for (size_t i = 0; i < 10; i++) matvec_q4(m4, ROWS, COLS, x, out);
    double checksum_q4 = 0.0;
    t0 = now_ns();
    for (size_t i = 0; i < ITERS; i++) {
        matvec_q4(m4, ROWS, COLS, x, out);
        checksum_q4 += (double)out[0] + (double)out[ROWS - 1];
    }
    uint64_t ns_q4 = now_ns() - t0;
    double ms_q4_total = (double)ns_q4 / 1e6;
    double ms_q4_op = ms_q4_total / (double)ITERS;
    double m_elems_q4 = ((double)ROWS * COLS * ITERS) / ((double)ns_q4 / 1e3);

    printf("c_o3_q8_512x512 iters=%d total_ms=%.3f ms_per_op=%.6f M_elems_per_s=%.2f checksum=%.6f\n",
           ITERS, ms_q8_total, ms_q8_op, m_elems_q8, checksum_q8);
    printf("c_o3_q4_512x512 iters=%d total_ms=%.3f ms_per_op=%.6f M_elems_per_s=%.2f checksum=%.6f\n",
           ITERS, ms_q4_total, ms_q4_op, m_elems_q4, checksum_q4);

    free(w);
    free(x);
    free(out);
    free(m8);
    free(m4);
    return 0;
}
