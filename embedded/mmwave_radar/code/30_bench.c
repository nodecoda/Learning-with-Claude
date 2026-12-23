/* Ch 30 host 侧微基准：cache 访问模式、矩阵乘分块、点积向量化。
 * 由 30_bench.py 以不同 -O 级别编译并解析输出；也可手动：
 *   gcc -O2 -std=c11 -o /tmp/30_bench embedded/mmwave_radar/code/30_bench.c
 *   /tmp/30_bench
 * 数字只代表本机，不是雷达 SoC 的 cycle 数。
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define SUM_N 4096
#define MM_N 192
#define BLK 32
#define DOT_N (1 << 20)

static float mat_sum[SUM_N * SUM_N];
static float A[MM_N * MM_N], B[MM_N * MM_N], C[MM_N * MM_N];
static float vec_a[DOT_N], vec_b[DOT_N];
static volatile double sink;

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

typedef struct { double min_ns, med_ns, mean_ns, max_ns; } Stats;

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static Stats measure(void (*fn)(void), int reps) {
    fn();                                    /* warm-up */
    double *t = malloc(sizeof(double) * (size_t)reps);
    for (int i = 0; i < reps; i++) {
        double t0 = now_ns();
        fn();
        t[i] = now_ns() - t0;
    }
    qsort(t, (size_t)reps, sizeof(double), cmp_double);
    double sum = 0.0;
    for (int i = 0; i < reps; i++) sum += t[i];
    Stats s = {t[0], t[reps / 2], sum / reps, t[reps - 1]};
    free(t);
    return s;
}

static void sum_rows(void) {
    double acc = 0.0;
    for (int i = 0; i < SUM_N; i++)
        for (int j = 0; j < SUM_N; j++) acc += mat_sum[i * SUM_N + j];
    sink = acc;
}

static void sum_cols(void) {
    double acc = 0.0;
    for (int j = 0; j < SUM_N; j++)
        for (int i = 0; i < SUM_N; i++) acc += mat_sum[i * SUM_N + j];
    sink = acc;
}

static void matmul_ijk(void) {             /* i-j-k：B 列步进访问，cache 不友好 */
    for (int i = 0; i < MM_N; i++)
        for (int j = 0; j < MM_N; j++) {
            float s = 0.0f;
            for (int k = 0; k < MM_N; k++) s += A[i * MM_N + k] * B[k * MM_N + j];
            C[i * MM_N + j] = s;
        }
}
static void matmul_ikj(void) {             /* i-k-j：B、C 都连续 */
    for (int i = 0; i < MM_N * MM_N; i++) C[i] = 0.0f;
    for (int i = 0; i < MM_N; i++)
        for (int k = 0; k < MM_N; k++) {
            float a = A[i * MM_N + k];
            for (int j = 0; j < MM_N; j++) C[i * MM_N + j] += a * B[k * MM_N + j];
        }
}
static void matmul_blocked(void) {
    for (int i = 0; i < MM_N * MM_N; i++) C[i] = 0.0f;
    for (int ii = 0; ii < MM_N; ii += BLK)
        for (int kk = 0; kk < MM_N; kk += BLK)
            for (int jj = 0; jj < MM_N; jj += BLK)
                for (int i = ii; i < ii + BLK; i++)
                    for (int k = kk; k < kk + BLK; k++) {
                        float a = A[i * MM_N + k];
                        for (int j = jj; j < jj + BLK; j++)
                            C[i * MM_N + j] += a * B[k * MM_N + j];
                    }
}

static void dot_plain(void) {
    float s = 0.0f;
    for (int i = 0; i < DOT_N; i++) s += vec_a[i] * vec_b[i];
    sink = s;
}

static void dot_restrict(void) {
    float *restrict a = vec_a, *restrict b = vec_b;
    float s = 0.0f;
    for (int i = 0; i < DOT_N; i++) s += a[i] * b[i];
    sink = s;
}

static void report(const char *name, Stats s) {
    printf("%s,%.1f,%.1f,%.1f,%.1f\n", name,
           s.min_ns / 1e3, s.med_ns / 1e3, s.mean_ns / 1e3, s.max_ns / 1e3);
}

int main(void) {
    for (int i = 0; i < SUM_N * SUM_N; i++) mat_sum[i] = (float)(i % 17) * 0.25f;
    for (int i = 0; i < MM_N * MM_N; i++) {
        A[i] = (float)((i % 13) - 6) * 0.1f;
        B[i] = (float)((i % 11) - 5) * 0.1f;
    }
    for (int i = 0; i < DOT_N; i++) {
        vec_a[i] = (float)(i % 7) * 0.1f;
        vec_b[i] = (float)((i * 3) % 5) * 0.2f;
    }
    printf("kernel,min_us,median_us,mean_us,max_us\n");
    report("dot_plain", measure(dot_plain, 9));
    report("dot_restrict", measure(dot_restrict, 9));
    report("sum_rows_16M", measure(sum_rows, 7));
    report("sum_cols_16M", measure(sum_cols, 7));
    report("matmul_ijk", measure(matmul_ijk, 5));
    report("matmul_ikj", measure(matmul_ikj, 5));
    report("matmul_blocked", measure(matmul_blocked, 5));
    return 0;
}
