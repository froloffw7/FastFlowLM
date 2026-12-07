// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file tools/tq4_test.cpp
/// \brief Scalar gate for `verify/npu/tq4.hpp`: the rotated-domain packed path
///        must reproduce the reconstruction the `tq_sim.hpp` probe already
///        validated at 17k and 100k.
///
/// Build (from tools/):
///   g++ -O2 -std=c++20 -I../../../include -I../../q4nx -I.. tq4_test.cpp \
///       -o /tmp/tq4_test

#include "verify/npu/tq4.hpp"
#include "verify/npu/tq4_plane.hpp"
#include "verify/npu/tq_sim.hpp"
#include "typedef.hpp"

#include <cmath>
#include <cstdio>
#include <random>

int main() {
    constexpr int n = 256;
    const float* cb = qwen38::tq_sim::codebook(4);
    if (!cb) { std::printf("no codebook\n"); return 1; }

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    double worst_score = 0.0, worst_y = 0.0;
    for (int trial = 0; trial < 200; trial++) {
        const uint32_t seed = 0x9E3779B9u ^ (uint32_t)(trial * 2654435761u);

        float q[n], k[n], v[n], p[n];
        bf16  kref[n], vref[n];
        for (int i = 0; i < n; i++) {
            q[i] = nd(rng);
            k[i] = nd(rng);
            v[i] = nd(rng);
            p[i] = nd(rng) * 0.1f;
            kref[i] = bf16(k[i]);
            vref[i] = bf16(v[i]);
            k[i] = (float)kref[i];
            v[i] = (float)vref[i];
        }

        // ---- reference: the probe's quantise -> inverse rotate -> bf16 -----
        qwen38::tq_sim::quantize_vector(kref, n, 4, seed);
        qwen38::tq_sim::quantize_vector(vref, n, 4, seed);

        // ---- rotated path: pack, LUT dequant, q rotated once ---------------
        uint8_t krow[qwen38::tq4::ROW_BYTES], vrow[qwen38::tq4::ROW_BYTES];
        const float rms_k = qwen38::tq4::pack_row(k, seed, cb, krow);
        const float rms_v = qwen38::tq4::pack_row(v, seed, cb, vrow);

        float ck[n], cv[n], qd[n], rk_stored = 0.0f;
        qwen38::tq4::unpack_row(krow, cb, ck, &rk_stored);
        qwen38::tq4::unpack_row(vrow, cb, cv, nullptr);
        if (rk_stored != rms_k) { std::printf("rms header mismatch\n"); return 2; }
        qwen38::tq4::q_to_domain(q, n, seed, qd);

        double s_ref = 0.0, s_rot = 0.0, ny_ref = 0.0, ny_rot = 0.0;
        double nq = 0.0, nk = 0.0;
        for (int i = 0; i < n; i++) {
            s_ref += (double)q[i] * (float)kref[i];
            s_rot += (double)qd[i] * (double)ck[i];
            nq += (double)q[i] * (double)q[i];
            nk += (double)k[i] * (double)k[i];
        }
        s_rot *= (double)rms_k;
        nq = std::sqrt(nq); nk = std::sqrt(nk);

        float yrot[n];
        for (int i = 0; i < n; i++) yrot[i] = (float)((double)rms_v * (double)cv[i]);
        qwen38::tq4::y_from_domain(yrot, n, seed);
        for (int i = 0; i < n; i++) {
            ny_ref += std::fabs((double)vref[i]);
            ny_rot += std::fabs((double)vref[i] - (double)yrot[i]);
        }

        const double s_err = std::fabs(s_ref - s_rot) / (nq * nk + 1e-9);
        const double y_err = ny_rot / (ny_ref + 1e-9);
        if (s_err > worst_score) worst_score = s_err;
        if (y_err > worst_y) worst_y = y_err;
    }

    std::printf("worst relative score error vs tq_sim: %.3e\n", worst_score);
    std::printf("mean |y - vref| / mean |vref|:        %.3e\n", worst_y);
    // The score path shares the same centroids as the probe, so it must match
    // well inside 4-bit noise; the AV path is compared against the probe's
    // bf16 output, so its floor is bf16 rounding (~0.4% per element).
    return (worst_score < 1e-3 && worst_y < 5e-3) ? 0 : 1;
}
