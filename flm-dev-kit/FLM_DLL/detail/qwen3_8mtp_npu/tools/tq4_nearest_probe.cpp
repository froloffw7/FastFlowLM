// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Decode-row packer probe: the kernel's `nearest_code()` vs the host
// `tq4::nearest()`, and the reconstruction SNR of the old (lower_bound, rounds
// up) vs the fixed (nearest) code choice.
//
// The verify kernel (gated_attention_verify/kernels/tq4_aie.h, used by
// rope.cc's pack_row_f32 / pack_row_f32_v) quantises the decode rows on the
// NPU, so any difference from the host packer is added error on every new
// K/V row.  This probe copies the kernel code paths verbatim -- the float
// scratch packer, the kernel CB4 table and the bf16 LUT the dequantiser uses --
// and checks them against the host twin.  Build:
//   g++ -O2 -std=c++20 -I../../../include -I../../q4nx -I.. \
//       tools/tq4_nearest_probe.cpp -o /tmp/tq4_nearest_probe
#include "verify/npu/tq4.hpp"
#include "verify/npu/tq4_plane.hpp"
#include "typedef.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace {

constexpr int DIM = qwen38::tq4::DIM;

// The kernel's table (kernels/tq4_aie.h CB4), float constants.
constexpr float KCB4[16] = {
    -2.734375f, -2.0625f, -1.6171875f, -1.2578125f, -0.94140625f, -0.65625f,
    -0.388671875f, -0.1279296875f, 0.1279296875f, 0.388671875f, 0.65625f,
    0.94140625f, 1.2578125f, 1.6171875f, 2.0625f, 2.734375f,
};
// The dequantiser looks codes up in a bf16 LUT (CB4_BITS), i.e. the engine
// table rounded to bf16 -- and the kernel's float table is now the same values.
constexpr float KCB4_LUT[16] = {
    -2.734375f, -2.0625f, -1.6171875f, -1.2578125f, -0.94140625f, -0.65625f,
    -0.388671875f, -0.1279296875f, 0.1279296875f, 0.388671875f, 0.65625f,
    0.94140625f, 1.2578125f, 1.6171875f, 2.0625f, 2.734375f,
};

/// The pre-fix kernel search: lower_bound, rounds every value up.
int nearest_old(float x) {
    int lo = 0, hi = 15;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (x > KCB4[mid]) lo = mid + 1; else hi = mid;
    }
    return lo;
}

/// The fixed kernel search (kernels/tq4_aie.h), fabsf(..) on float.
int nearest_fixed(float x) {
    int lo = 0, hi = 15;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (x > KCB4[mid]) lo = mid + 1; else hi = mid;
    }
    if (lo > 0 && std::fabs(x - KCB4[lo - 1]) < std::fabs(x - KCB4[lo])) lo--;
    return lo;
}

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

void wht(float* a, int n) {
    for (int len = 1; len < n; len <<= 1)
        for (int i = 0; i < n; i += len << 1)
            for (int j = 0; j < len; ++j) {
                const float u = a[i + j], v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
}

void to_domain(float* a, int n, uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < n; ++i)
        if (lcg(s) & 0x80000000u) a[i] = -a[i];
    wht(a, n);
    for (int i = 0; i < n; ++i) a[i] *= 0.0625f;
}

void from_domain(float* a, int n, uint32_t seed) {
    wht(a, n);
    for (int i = 0; i < n; ++i) a[i] *= 0.0625f;
    uint32_t s = seed;
    for (int i = 0; i < n; ++i)
        if (lcg(s) & 0x80000000u) a[i] = -a[i];
}

/// kernels/tq4_aie.h pack_row_f32(_v), with the code choice plugged in.
template <int (*NEAREST)(float)>
void pack_row_kernel(const float* v, uint16_t* slots, float* rms_out) {
    float w[DIM];
    float ss = 0.0f;
    for (int c = 0; c < DIM; ++c) { w[c] = v[c]; ss += w[c] * w[c]; }
    const float rms = ss > 0.0f ? std::sqrt(ss * (1.0f / (float)DIM)) : 0.0f;
    const float inv = rms > 0.0f ? 1.0f / rms : 0.0f;
    for (int c = 0; c < DIM; ++c) w[c] *= inv;
    to_domain(w, DIM, 0x1234u);
    const int rq = (int)(rms / (16.0f / 4095.0f) + 0.5f);
    for (int c = 0; c < DIM; ++c) {
        const int code = NEAREST(w[c]);
        slots[c] = (uint16_t)((rq << 4) | code);
    }
    *rms_out = (float)rq * (16.0f / 4095.0f);
}

} // namespace

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int trials = 2000;

    long long n_vals = 0, diff_old = 0, diff_fixed = 0, diff_host_old = 0;
    long long diff_table = 0;
    double sn_old = 0, se_old = 0, sn_new = 0, se_new = 0;
    double max_d = 0.0;

    uint16_t s_old[DIM], s_new[DIM];
    float r_old = 0, r_new = 0;
    float v[DIM], y[DIM];

    for (int t = 0; t < trials; ++t) {
        for (int i = 0; i < DIM; ++i) v[i] = nd(rng);
        pack_row_kernel<nearest_old>(v, s_old, &r_old);
        pack_row_kernel<nearest_fixed>(v, s_new, &r_new);

        // Codes are compared in the rotated domain, which is what the kernel
        // search sees; re-pack the rotated row to get it.
        float w[DIM], ss = 0.0f;
        for (int c = 0; c < DIM; ++c) { w[c] = v[c]; ss += w[c] * w[c]; }
        const float rms = std::sqrt(ss / (float)DIM);
        for (int c = 0; c < DIM; ++c) w[c] /= rms;
        to_domain(w, DIM, 0x1234u);
        for (int c = 0; c < DIM; ++c) {
            const int host = qwen38::tq4::nearest(KCB4, 16, w[c]);
            const int of = nearest_fixed(w[c]);
            const int oo = nearest_old(w[c]);
            ++n_vals;
            if (of != host) ++diff_fixed;
            if (oo != host) ++diff_old;
            // End-to-end: the kernel packs with the float KCB4, the host and
            // the kernel's own decode LUT use the bf16 table KCB4_LUT.  What
            // is left after the search fix is this table mismatch.
            if (of != qwen38::tq4::nearest(KCB4_LUT, 16, w[c])) ++diff_table;
            const double d = std::fabs((double)KCB4[of] - (double)KCB4[host]);
            if (d > max_d) max_d = d;
        }

        // Reconstruction error through the kernel's own decode path: centroid
        // from the bf16 LUT, times the quantised rms, then the inverse domain.
        for (int i = 0; i < DIM; ++i) {
            y[i] = KCB4_LUT[s_old[i] & 0xF] * r_old;
        }
        from_domain(y, DIM, 0x1234u);
        for (int i = 0; i < DIM; ++i) {
            sn_old += (double)v[i] * v[i];
            se_old += (double)(v[i] - y[i]) * (v[i] - y[i]);
        }
        for (int i = 0; i < DIM; ++i) {
            y[i] = KCB4_LUT[s_new[i] & 0xF] * r_new;
        }
        from_domain(y, DIM, 0x1234u);
        for (int i = 0; i < DIM; ++i) {
            sn_new += (double)v[i] * v[i];
            se_new += (double)(v[i] - y[i]) * (v[i] - y[i]);
        }
    }

    const auto snr = [](double sn, double se) { return 10.0 * std::log10(sn / se); };
    std::printf("kernel nearest vs host nearest, %lld values on %d vectors:\n",
                n_vals, trials);
    std::printf("  old (lower_bound): %lld differ (%.2f%%)\n", diff_old,
                100.0 * (double)diff_old / (double)n_vals);
    std::printf("  fixed (nearest):   %lld differ (%.2f%%), max |dcb| %.7f\n",
                diff_fixed, 100.0 * (double)diff_fixed / (double)n_vals, max_d);
    std::printf("  fixed vs host on the bf16 table: %lld differ (%.3f%%)\n",
                diff_table, 100.0 * (double)diff_table / (double)n_vals);
    std::printf("reconstruction through the kernel decode path (rms + bf16 LUT):\n");
    std::printf("  old:   SNR %.2f dB, rel L2 %.5f\n", snr(sn_old, se_old),
                std::sqrt(se_old / sn_old));
    std::printf("  fixed: SNR %.2f dB, rel L2 %.5f\n", snr(sn_new, se_new),
                std::sqrt(se_new / sn_new));

    // Host pipeline as a sanity anchor (engine table, tq4_plane pack/unpack).
    double sn_h = 0, se_h = 0;
    uint8_t row[qwen38::tq4::ROW_BYTES];
    float f[DIM], rms_h;
    for (int t = 0; t < trials; ++t) {
        for (int i = 0; i < DIM; ++i) v[i] = nd(rng);
        rms_h = qwen38::tq4::pack_row(v, 0x1234u, KCB4_LUT, row);
        qwen38::tq4::unpack_row(row, KCB4_LUT, f, nullptr);
        for (int i = 0; i < DIM; ++i) y[i] = f[i] * rms_h;
        from_domain(y, DIM, 0x1234u);
        for (int i = 0; i < DIM; ++i) {
            sn_h += (double)v[i] * v[i];
            se_h += (double)(v[i] - y[i]) * (v[i] - y[i]);
        }
    }
    std::printf("host pack_row (same 256-col width): SNR %.2f dB\n", snr(sn_h, se_h));

    return diff_fixed != 0 ? 1 : 0;
}
