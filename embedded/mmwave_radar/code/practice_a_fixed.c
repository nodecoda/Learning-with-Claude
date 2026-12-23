/*
 * Practice A — FMCW 信号处理链 Q15 定点参考实现（range FFT / Doppler FFT /
 * 2D CA-CFAR / angle FFT），输入为 practice_a_radar.py 导出的 int16 Q15 帧。
 *
 * 编译：gcc -O2 -std=c11 -Wall -Wextra -o /tmp/practice_a_fixed \
 *           embedded/mmwave_radar/code/practice_a_fixed.c -lm
 * 运行：/tmp/practice_a_fixed /tmp/frame.bin [pfa]
 *       /tmp/practice_a_fixed --selftest
 *
 * 定点约定：
 *   - 采样、窗函数、range FFT 输出：Q1.15（int16）。
 *   - Doppler FFT 中间量：Q16.15（int32，15 位小数），不做逐级 /2，避免噪声
 *     下溢；乘法用 int64 累加后 round-to-nearest-even 右移 15 位。
 *   - 功率：int64，值为 |X|² 的定点平方（Q32.30 语义），CFAR 全程整数比较。
 *   - 仅最终输出端的 asin()/log10() 用 libm 做坐标/dB 标量换算。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_RX 4
#define N_CHIRP 64
#define N_RANGE 256
#define R_BINS (N_RANGE / 2 + 1)
#define N_ANGLE 256
#define Q15_ONE 32768
#define Q15_MAX 32767
#define Q15_MIN (-32768)

#define C_LIGHT 299792458.0
#define FC_HZ 77e9
#define LAMBDA_M (C_LIGHT / FC_HZ)
#define B_HZ 1e9
#define TC_S 40e-6
#define FS_HZ 10e6
#define SLOPE_HZ_S (B_HZ / TC_S)
#define GUARD_R 2
#define GUARD_D 2
#define TRAIN_R 4
#define TRAIN_D 6
#define OFF_R (GUARD_R + TRAIN_R)
#define OFF_D (GUARD_D + TRAIN_D)
#define N_TRAIN ((2 * OFF_R + 1) * (2 * OFF_D + 1) - (2 * GUARD_R + 1) * (2 * GUARD_D + 1))
#define MAX_DETS 1024

static int16_t raw_frame[N_RX][N_CHIRP][N_RANGE];
static int16_t range_re[N_RX][N_CHIRP][R_BINS];
static int16_t range_im[N_RX][N_CHIRP][R_BINS];
static int32_t rd_re[N_RX][R_BINS][N_CHIRP];
static int32_t rd_im[N_RX][R_BINS][N_CHIRP];
static int64_t power_map[R_BINS][N_CHIRP];
static int64_t cfar_noise[R_BINS][N_CHIRP];
static uint8_t cfar_mask[R_BINS][N_CHIRP];

static int16_t win_range[N_RANGE];
static int16_t win_chirp[N_CHIRP];
static int16_t tw256_re[N_RANGE / 2], tw256_im[N_RANGE / 2];
static int16_t tw64_re[N_CHIRP / 2], tw64_im[N_CHIRP / 2];

/* ------------------------------------------------------------ 定点基础算子 */
static int16_t sat16(int64_t v) {
    if (v > Q15_MAX) return Q15_MAX;
    if (v < Q15_MIN) return Q15_MIN;
    return (int16_t)v;
}

static int32_t sat32(int64_t v) {
    if (v > INT32_MAX) return INT32_MAX;
    if (v < INT32_MIN) return INT32_MIN;
    return (int32_t)v;
}

/* 有符号整数右移，round-to-nearest-even（依赖 GCC 的算术右移）。 */
static int64_t rshift_even(int64_t v, int s) {
    if (s <= 0) return v << (-s);
    int64_t q = v >> s;                 /* floor(v / 2^s) */
    int64_t r = v - (q << s);           /* 0 <= r < 2^s */
    int64_t half = 1LL << (s - 1);
    if (r > half || (r == half && (q & 1))) q++;
    return q;
}

static int16_t qmul16(int16_t a, int16_t b) {
    return sat16(rshift_even((int64_t)a * (int64_t)b, 15));
}

static int32_t qmul_wide(int32_t a, int16_t b) {
    return sat32(rshift_even((int64_t)a * (int64_t)b, 15));
}

static int64_t quad_offset_q15(int64_t ym, int64_t y0, int64_t yp) {
    int64_t den = ym - 2 * y0 + yp;
    if (den == 0) return 0;
    int64_t num = (ym - yp) * 16384;    /* 0.5 * 2^15 */
    int64_t off = num / den;
    if (off > 16384) off = 16384;
    if (off < -16384) off = -16384;
    return off;
}

/* ------------------------------------------------------------ FFT */
static void bit_reverse_i16(int16_t *re, int16_t *im, int n) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            int16_t t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
}

static void bit_reverse_i32(int32_t *re, int32_t *im, int n) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            int32_t t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
}

/* Q15 FFT，逐级 /2 防溢出（总缩放 1/N）。 */
static void fft_q15(int16_t *re, int16_t *im, int n,
                    const int16_t *twr, const int16_t *twi) {
    bit_reverse_i16(re, im, n);
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        int step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < half; k++) {
                int32_t ur = re[i + k], ui = im[i + k];
                int32_t vr = re[i + k + half], vi = im[i + k + half];
                int16_t wr = twr[k * step], wi = twi[k * step];
                int32_t tr = (int32_t)qmul16((int16_t)vr, wr) - (int32_t)qmul16((int16_t)vi, wi);
                int32_t ti = (int32_t)qmul16((int16_t)vr, wi) + (int32_t)qmul16((int16_t)vi, wr);
                re[i + k] = sat16(rshift_even((int64_t)ur + tr, 1));
                im[i + k] = sat16(rshift_even((int64_t)ui + ti, 1));
                re[i + k + half] = sat16(rshift_even((int64_t)ur - tr, 1));
                im[i + k + half] = sat16(rshift_even((int64_t)ui - ti, 1));
            }
        }
    }
}

/* Q16.15 宽 FFT，不做逐级 /2；输入/输出均在 int32，乘法用 int64。 */
static void fft_q15_wide(int32_t *re, int32_t *im, int n,
                         const int16_t *twr, const int16_t *twi) {
    bit_reverse_i32(re, im, n);
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        int step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < half; k++) {
                int32_t ur = re[i + k], ui = im[i + k];
                int32_t vr = re[i + k + half], vi = im[i + k + half];
                int16_t wr = twr[k * step], wi = twi[k * step];
                int64_t tr = (int64_t)qmul_wide(vr, wr) - (int64_t)qmul_wide(vi, wi);
                int64_t ti = (int64_t)qmul_wide(vr, wi) + (int64_t)qmul_wide(vi, wr);
                re[i + k] = sat32((int64_t)ur + tr);
                im[i + k] = sat32((int64_t)ui + ti);
                re[i + k + half] = sat32((int64_t)ur - tr);
                im[i + k + half] = sat32((int64_t)ui - ti);
            }
        }
    }
}

/* ------------------------------------------------------------ 初始化 */
static int16_t q15_from_unit(double x) {
    double s = x * 32767.0;
    if (s > 32767.0) s = 32767.0;
    if (s < -32768.0) s = -32768.0;
    return (int16_t)llround(s);
}

static void init_tables(void) {
    const double pi = 3.14159265358979323846;
    for (int n = 0; n < N_RANGE; n++) {
        double x = 2.0 * pi * n / (N_RANGE - 1);
        win_range[n] = q15_from_unit(0.42 - 0.5 * cos(x) + 0.08 * cos(2.0 * x));
    }
    for (int n = 0; n < N_CHIRP; n++) {
        double x = 2.0 * pi * n / (N_CHIRP - 1);
        win_chirp[n] = q15_from_unit(0.42 - 0.5 * cos(x) + 0.08 * cos(2.0 * x));
    }
    for (int k = 0; k < N_RANGE / 2; k++) {
        double ang = -2.0 * pi * k / N_RANGE;
        tw256_re[k] = q15_from_unit(cos(ang));
        tw256_im[k] = q15_from_unit(sin(ang));
    }
    for (int k = 0; k < N_CHIRP / 2; k++) {
        double ang = -2.0 * pi * k / N_CHIRP;
        tw64_re[k] = q15_from_unit(cos(ang));
        tw64_im[k] = q15_from_unit(sin(ang));
    }
}

/* ------------------------------------------------------------ 处理链 */
static void range_fft_all(void) {
    int16_t re[N_RANGE], im[N_RANGE];
    for (int rx = 0; rx < N_RX; rx++) {
        for (int m = 0; m < N_CHIRP; m++) {
            int64_t sum = 0;
            for (int k = 0; k < N_RANGE; k++) sum += raw_frame[rx][m][k];
            int32_t mean = (sum >= 0)
                ? (int32_t)((sum + N_RANGE / 2) / N_RANGE)
                : (int32_t)((sum - N_RANGE / 2) / N_RANGE);
            for (int k = 0; k < N_RANGE; k++) {
                int16_t x = sat16((int32_t)raw_frame[rx][m][k] - mean);
                re[k] = qmul16(x, win_range[k]);
                im[k] = 0;
            }
            fft_q15(re, im, N_RANGE, tw256_re, tw256_im);
            for (int rb = 0; rb < R_BINS; rb++) {
                range_re[rx][m][rb] = re[rb];
                range_im[rx][m][rb] = im[rb];
            }
        }
    }
}

static void doppler_fft_all(void) {
    int32_t re[N_CHIRP], im[N_CHIRP];
    for (int rx = 0; rx < N_RX; rx++) {
        for (int rb = 0; rb < R_BINS; rb++) {
            for (int m = 0; m < N_CHIRP; m++) {
                re[m] = qmul16(range_re[rx][m][rb], win_chirp[m]);
                im[m] = qmul16(range_im[rx][m][rb], win_chirp[m]);
            }
            fft_q15_wide(re, im, N_CHIRP, tw64_re, tw64_im);
            for (int d = 0; d < N_CHIRP; d++) {
                int k = (d + N_CHIRP / 2) % N_CHIRP;   /* fftshift */
                rd_re[rx][rb][d] = re[k];
                rd_im[rx][rb][d] = im[k];
            }
        }
    }
}

static void power_all(void) {
    for (int rb = 0; rb < R_BINS; rb++) {
        for (int d = 0; d < N_CHIRP; d++) {
            int64_t p = 0;
            for (int rx = 0; rx < N_RX; rx++) {
                int64_t re = rd_re[rx][rb][d];
                int64_t im = rd_im[rx][rb][d];
                p += re * re + im * im;
            }
            power_map[rb][d] = p;
        }
    }
}

static void cfar_all(int64_t alpha_q15) {
    memset(cfar_mask, 0, sizeof(cfar_mask));
    memset(cfar_noise, 0, sizeof(cfar_noise));
    for (int rb = OFF_R; rb < R_BINS - OFF_R; rb++) {
        for (int d = OFF_D; d < N_CHIRP - OFF_D; d++) {
            int64_t sum = 0;
            for (int rr = rb - OFF_R; rr <= rb + OFF_R; rr++) {
                for (int dd = d - OFF_D; dd <= d + OFF_D; dd++) {
                    if (rr >= rb - GUARD_R && rr <= rb + GUARD_R &&
                        dd >= d - GUARD_D && dd <= d + GUARD_D) {
                        continue;
                    }
                    sum += power_map[rr][dd];
                }
            }
            int64_t noise = (sum + N_TRAIN / 2) / N_TRAIN;
            cfar_noise[rb][d] = noise;
            int64_t lhs = power_map[rb][d] * Q15_ONE;
            int64_t rhs = alpha_q15 * noise;
            cfar_mask[rb][d] = (lhs > rhs) ? 1 : 0;
        }
    }
}

static int nms_keep(int rb, int d) {
    int64_t p = power_map[rb][d];
    int idx = rb * N_CHIRP + d;
    for (int rr = rb - 2; rr <= rb + 2; rr++) {
        if (rr < 0 || rr >= R_BINS) continue;
        for (int dd = d - 2; dd <= d + 2; dd++) {
            if (dd < 0 || dd >= N_CHIRP) continue;
            if ((rr == rb && dd == d) || !cfar_mask[rr][dd]) continue;
            int64_t pn = power_map[rr][dd];
            if (pn > p || (pn == p && rr * N_CHIRP + dd < idx)) return 0;
        }
    }
    return 1;
}

static double estimate_angle_deg(int rb, int d) {
    int32_t re[N_ANGLE], im[N_ANGLE];
    memset(re, 0, sizeof(re));
    memset(im, 0, sizeof(im));
    for (int rx = 0; rx < N_RX; rx++) {
        re[rx] = rd_re[rx][rb][d];
        im[rx] = rd_im[rx][rb][d];
    }
    fft_q15_wide(re, im, N_ANGLE, tw256_re, tw256_im);
    /* fftshift：把零频放到 N_ANGLE/2，使索引 j 对应 sin=(j-128)/128。 */
    int64_t pows[N_ANGLE];
    for (int j = 0; j < N_ANGLE; j++) {
        int k = (j + N_ANGLE / 2) % N_ANGLE;
        pows[j] = (int64_t)re[k] * re[k] + (int64_t)im[k] * im[k];
    }
    int best = 0;
    int64_t best_p = -1;
    for (int j = 0; j < N_ANGLE; j++) {
        if (pows[j] > best_p) {
            best_p = pows[j];
            best = j;
        }
    }
    int64_t off = (best > 0 && best < N_ANGLE - 1)
        ? quad_offset_q15(pows[best - 1], best_p, pows[best + 1]) : 0;
    int64_t k_q15 = (int64_t)best * Q15_ONE + off;
    int64_t sin_q15 = (k_q15 - (N_ANGLE / 2) * (int64_t)Q15_ONE) / (N_ANGLE / 2);
    if (sin_q15 > Q15_MAX) sin_q15 = Q15_MAX;
    if (sin_q15 < Q15_MIN) sin_q15 = Q15_MIN;
    return asin((double)sin_q15 / Q15_ONE) * 180.0 / 3.14159265358979323846;
}

typedef struct {
    int r_bin;
    int d_bin;
    int64_t range_um;
    int64_t velocity_ums;
    double angle_deg;
    double snr_db;
} detection_t;

static int build_detections(int64_t range_bin_um, int64_t v_res_ums, detection_t *dets) {
    int n = 0;
    for (int rb = OFF_R; rb < R_BINS - OFF_R && n < MAX_DETS; rb++) {
        for (int d = OFF_D; d < N_CHIRP - OFF_D && n < MAX_DETS; d++) {
            if (!cfar_mask[rb][d] || !nms_keep(rb, d)) continue;
            int64_t y0 = power_map[rb][d];
            int64_t roff = quad_offset_q15(power_map[rb - 1][d], y0, power_map[rb + 1][d]);
            int64_t doff = quad_offset_q15(power_map[rb][d - 1], y0, power_map[rb][d + 1]);
            int64_t r_q15 = (int64_t)rb * Q15_ONE + roff;
            int64_t d_q15 = (int64_t)(d - N_CHIRP / 2) * Q15_ONE + doff;
            int64_t range_um = (r_q15 * range_bin_um + Q15_ONE / 2) >> 15;
            int64_t vel_ums = (d_q15 * v_res_ums + Q15_ONE / 2) >> 15;
            int64_t noise = cfar_noise[rb][d];
            double snr = 10.0 * log10((double)y0 / (double)(noise > 0 ? noise : 1));
            dets[n].r_bin = rb;
            dets[n].d_bin = d;
            dets[n].range_um = range_um;
            dets[n].velocity_ums = vel_ums;
            dets[n].angle_deg = estimate_angle_deg(rb, d);
            dets[n].snr_db = snr;
            n++;
        }
    }
    return n;
}

/* ------------------------------------------------------------ 自检 */
static int selftest(void) {
    int ok = 1;
    int16_t sat_add = sat16((int64_t)30000 + 30000);
    int16_t sat_sub = sat16((int64_t)-30000 - 30000);
    int16_t sat_mul = qmul16(-32768, -32768);
    int32_t sat_wide = sat32(3000000000LL);
    int64_t r11 = rshift_even(1, 1);
    int64_t r31 = rshift_even(3, 1);
    int64_t rm11 = rshift_even(-1, 1);
    int64_t rm31 = rshift_even(-3, 1);
    if (sat_add != 32767) ok = 0;
    if (sat_sub != -32768) ok = 0;
    if (sat_mul != 32767) ok = 0;
    if (sat_wide != INT32_MAX) ok = 0;
    if (r11 != 0 || r31 != 2 || rm11 != 0 || rm31 != -2) ok = 0;
    printf("SELFTEST sat_add=%d sat_sub=%d sat_mul=%d sat32=%d "
           "rshift(1,1)=%lld rshift(3,1)=%lld rshift(-1,1)=%lld rshift(-3,1)=%lld %s\n",
           sat_add, sat_sub, sat_mul, sat_wide,
           (long long)r11, (long long)r31, (long long)rm11, (long long)rm31,
           ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--selftest") == 0) {
        init_tables();
        return selftest();
    }
    if (argc < 2) {
        fprintf(stderr, "usage: %s <frame_q15.bin> [pfa] | --selftest\n", argv[0]);
        return 2;
    }
    double pfa = (argc >= 3) ? atof(argv[2]) : 1e-5;
    if (!(pfa > 0.0 && pfa < 1.0)) {
        fprintf(stderr, "invalid pfa: %s\n", argv[2]);
        return 2;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) {
        fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    size_t want = sizeof(raw_frame);
    size_t got = fread(raw_frame, 1, want, fp);
    fclose(fp);
    if (got != want) {
        fprintf(stderr, "short input: got %zu bytes, expected %zu\n", got, want);
        return 2;
    }

    init_tables();
    range_fft_all();
    doppler_fft_all();
    power_all();

    double alpha = N_TRAIN * (pow(pfa, -1.0 / N_TRAIN) - 1.0);
    int64_t alpha_q15 = (int64_t)llround(alpha * Q15_ONE);
    cfar_all(alpha_q15);

    int64_t range_bin_um = (int64_t)llround(C_LIGHT * FS_HZ / (2.0 * SLOPE_HZ_S * N_RANGE) * 1e6);
    int64_t v_res_ums = (int64_t)llround(LAMBDA_M / (2.0 * N_CHIRP * TC_S) * 1e6);

    detection_t dets[MAX_DETS];
    int n = build_detections(range_bin_um, v_res_ums, dets);

    printf("FRAME mode=fixed_q15 rx=%d chirp=%d range=%d pfa=%.1e detections=%d\n",
           N_RX, N_CHIRP, N_RANGE, pfa, n);
    for (int i = 0; i < n; i++) {
        printf("DET r_bin=%d d_bin=%d range_m=%.3f velocity_mps=%.3f "
               "angle_deg=%.2f snr_db=%.2f\n",
               dets[i].r_bin, dets[i].d_bin,
               (double)dets[i].range_um / 1e6,
               (double)dets[i].velocity_ums / 1e6,
               dets[i].angle_deg, dets[i].snr_db);
    }
    return 0;
}
