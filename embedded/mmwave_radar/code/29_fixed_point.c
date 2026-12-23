/* Ch 29 C 定点 FFT 与乘加 demo（Q1.15 + int32 累加 + 饱和/舍入）。
 * 编译：gcc -O2 -Wall -Wextra -std=c11 -o /tmp/29_fixed_point \
 *          embedded/mmwave_radar/code/29_fixed_point.c -lm
 * 运行：/tmp/29_fixed_point
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define PI 3.14159265358979323846
#define N 64
#define FB 15
#define Q_SCALE (1 << FB)
#define Q_MIN (-(1 << 15))
#define Q_MAX ((1 << 15) - 1)

static int32_t sat16(int32_t v) {
    if (v < Q_MIN) return Q_MIN;
    if (v > Q_MAX) return Q_MAX;
    return v;
}

static int16_t to_q15(double x) {
    long v = lround(x * Q_SCALE);
    return (int16_t)sat16((int32_t)v);
}

static double from_q15(int16_t v) { return v / (double)Q_SCALE; }

/* round-to-nearest-even，有符号右移 */
static int32_t rshift_even(int32_t v, int s) {
    if (s <= 0) return v << (-s);
    int32_t q = v >> s;                 /* 实现定义但 gcc 为算术右移 */
    int32_t r = v - (q << s);
    int32_t half = 1 << (s - 1);
    if (r > half || (r == half && (q & 1))) q++;
    return q;
}

static int64_t rshift_even64(int64_t v, int s) {
    if (s <= 0) return v << (-s);
    int64_t q = v >> s;
    int64_t r = v - (q << s);
    int64_t half = (int64_t)1 << (s - 1);
    if (r > half || (r == half && (q & 1))) q++;
    return q;
}

static int16_t qmul(int16_t a, int16_t b) {
    return (int16_t)sat16(rshift_even((int32_t)a * (int32_t)b, FB));
}

static int16_t qadd_sat(int16_t a, int16_t b) {
    return (int16_t)sat16((int32_t)a + (int32_t)b);
}

/* radix-2 DIT FFT，Q1.15 twiddle + 每级 /2；输出 = FFT/N */
static void fft_q15(int16_t *re, int16_t *im) {
    static int16_t wr[N / 2], wi[N / 2];
    static int init = 0;
    if (!init) {
        for (int k = 0; k < N / 2; k++) {
            double ang = -2.0 * PI * k / N;
            wr[k] = to_q15(cos(ang));
            wi[k] = to_q15(sin(ang));
        }
        init = 1;
    }
    /* bit reversal */
    for (int i = 1, j = 0; i < N; i++) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            int16_t tr = re[i], ti = im[i];
            re[i] = re[j]; im[i] = im[j];
            re[j] = tr;    im[j] = ti;
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        int half = len >> 1;
        int step = N / len;
        for (int i = 0; i < N; i += len) {
            for (int k = 0; k < half; k++) {
                int16_t ur = re[i + k], ui = im[i + k];
                int16_t vr = re[i + k + half], vi = im[i + k + half];
                int32_t tr = (int32_t)qmul(vr, wr[k * step]) - (int32_t)qmul(vi, wi[k * step]);
                int32_t ti = (int32_t)qmul(vr, wi[k * step]) + (int32_t)qmul(vi, wr[k * step]);
                re[i + k] = (int16_t)sat16(rshift_even((int32_t)ur + tr, 1));
                im[i + k] = (int16_t)sat16(rshift_even((int32_t)ui + ti, 1));
                re[i + k + half] = (int16_t)sat16(rshift_even((int32_t)ur - tr, 1));
                im[i + k + half] = (int16_t)sat16(rshift_even((int32_t)ui - ti, 1));
            }
        }
    }
}

static void fft_double(const double *xr, double *yr, double *yi) {
    double rr[N], ri[N];
    for (int i = 0; i < N; i++) { rr[i] = xr[i]; ri[i] = 0.0; }
    for (int i = 1, j = 0; i < N; i++) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double t = rr[i]; rr[i] = rr[j]; rr[j] = t;
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        int half = len >> 1;
        double ang = -2.0 * PI / len;
        for (int i = 0; i < N; i += len) {
            for (int k = 0; k < half; k++) {
                double cr = cos(ang * k), ci = sin(ang * k);
                double vr = rr[i + k + half] * cr - ri[i + k + half] * ci;
                double vi = rr[i + k + half] * ci + ri[i + k + half] * cr;
                double ur = rr[i + k], ui = ri[i + k];
                rr[i + k] = ur + vr; ri[i + k] = ui + vi;
                rr[i + k + half] = ur - vr; ri[i + k + half] = ui - vi;
            }
        }
    }
    for (int i = 0; i < N; i++) { yr[i] = rr[i] / N; yi[i] = ri[i] / N; }
}

int main(void) {
    int16_t re[N], im[N] = {0};
    double xr[N], ref_r[N], ref_i[N];

    for (int n = 0; n < N; n++) {
        double v = 0.5 * cos(2.0 * PI * 7 * n / N)
                 + 0.25 * cos(2.0 * PI * 19 * n / N)
                 + 0.02 * cos(2.0 * PI * 5.5 * n / N);  /* 非整数 bin，制造泄漏/量化误差 */
        xr[n] = v;
        re[n] = to_q15(v);
    }
    fft_q15(re, im);
    fft_double(xr, ref_r, ref_i);

    double sig_e = 0.0, err_e = 0.0, max_err = 0.0;
    for (int k = 0; k < N; k++) {
        double mr = hypot(ref_r[k], ref_i[k]) * N;
        double mf = hypot(from_q15(re[k]), from_q15(im[k])) * N;
        double e = mf - mr;
        sig_e += mr * mr;
        err_e += e * e;
        if (fabs(e) > max_err) max_err = fabs(e);
        if (k == 7 || k == 19 || k == N - 7 || k == N - 19)
            printf("bin %2d: float=%.4f fixed=%.4f err=%+.4f\n", k, mr, mf, e);
    }
    printf("magnitude SQNR = %.2f dB, max_abs_err = %.4f\n",
           10.0 * log10(sig_e / err_e), max_err);

    /* MAC：64 点 Q1.15 点积。int32 累加会溢出；DSP 用 40/64-bit 累加器。 */
    int64_t acc64 = 0;
    int32_t acc32 = 0;
    double acc_ref = 0.0;
    for (int i = 0; i < N; i++) {
        int16_t a = to_q15(cos(2.0 * PI * 3 * i / N));
        int16_t b = to_q15(0.5 * cos(2.0 * PI * 3 * i / N));
        acc64 += (int64_t)a * (int64_t)b;
        acc32 += (int32_t)a * (int32_t)b;
        acc_ref += from_q15(a) * from_q15(b);
    }
    printf("MAC raw accum: int64=%lld  int32=%d (int32 溢出)\n",
           (long long)acc64, (int)acc32);
    /* 输出归一化 1/N 后落到 Q1.15：除 N 就是再右移 6 位 */
    int16_t mac_q = (int16_t)sat16((int32_t)rshift_even64(acc64, FB + 6));
    int16_t mac32_q = (int16_t)sat16(rshift_even(acc32, FB + 6));
    printf("MAC dot/N: float=%.6f  int64_acc=%.6f  int32_acc=%.6f\n",
           acc_ref / N, from_q15(mac_q), from_q15(mac32_q));

    /* 饱和 vs 回绕 */
    int16_t a9 = to_q15(0.9), b9 = to_q15(0.9);
    int16_t wrap = (int16_t)(uint16_t)((uint16_t)a9 + (uint16_t)b9);
    printf("0.9+0.9: sat=%.5f wrap=%.5f\n",
           from_q15(qadd_sat(a9, b9)), from_q15(wrap));

    return 0;
}
