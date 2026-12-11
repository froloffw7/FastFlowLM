// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// M0 probe: reconstruction error of a V row at 4 bits (new shared format) vs
// the old 5-bit V slot, on N(0,1) vectors, using the *same* Lloyd-Max tables
// as the engine/kernel (tq4_cb is the 4-bit one; the 5-bit table is copied
// here from the pre-M0 attn_layer.hpp).  Build:
//   g++ -O2 -std=c++20 -I../../../include -I../../q4nx -I.. \
//       tools/tq4_v4_probe.cpp -o /tmp/tq4_v4_probe
#include "verify/npu/tq4.hpp"
#include "verify/npu/tq4_plane.hpp"
#include "typedef.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace {
// The engine/K codebook (verify/npu/attn_layer.hpp tq4_cb), bf16-exact.
constexpr float CB4[16] = {
    -2.734375f, -2.0625f, -1.6171875f, -1.2578125f, -0.94140625f, -0.65625f,
    -0.388671875f, -0.1279296875f, 0.1279296875f, 0.388671875f, 0.65625f,
    0.94140625f, 1.2578125f, 1.6171875f, 2.0625f, 2.734375f,
};
constexpr float CB5[32] = {
    -3.1875f, -2.609375f, -2.21875f, -1.9296875f, -1.6875f, -1.4765625f,
    -1.2890625f, -1.1171875f, -0.9609375f, -0.8125f, -0.67578125f,
    -0.546875f, -0.41796875f, -0.296875f, -0.1767578125f, -0.05883789062f,
     0.05883789062f, 0.1767578125f, 0.296875f, 0.41796875f, 0.546875f,
     0.67578125f, 0.8125f, 0.9609375f, 1.1171875f, 1.2890625f, 1.4765625f,
     1.6875f, 1.9296875f, 2.21875f, 2.609375f, 3.1875f,
};

// The pre-M0 5-bit V packer, byte-for-byte the old tq4_plane.hpp code.
float pack_row_v5(const float* v, uint32_t seed, const float* cb5,
                  uint8_t* row) {
    float tmp[qwen38::tq4::DIM];
    float ss = 0.0f;
    for (int i = 0; i < qwen38::tq4::DIM; ++i) {
        tmp[i] = v[i];
        ss += v[i] * v[i];
    }
    const float rms = std::sqrt(ss / (float)qwen38::tq4::DIM);
    int q = (int)std::lround(rms / (16.0f / 2047.0f));
    q = q < 0 ? 0 : (q > 2047 ? 2047 : q);
    const uint16_t rq = (uint16_t)q;
    if (rms < 1e-8f) {
        for (int c = 0; c < qwen38::tq4::DIM; c++) {
            const uint16_t slot = (uint16_t)(rq << 5);
            std::memcpy(row + (size_t)c * 2, &slot, 2);
        }
        return 0.0f;
    }
    const float inv = 1.0f / rms;
    for (int i = 0; i < qwen38::tq4::DIM; ++i) tmp[i] *= inv;
    qwen38::tq4::to_domain(tmp, qwen38::tq4::DIM, seed);
    for (int c = 0; c < qwen38::tq4::DIM; c++) {
        const uint16_t code =
            (uint16_t)(qwen38::tq4::nearest(cb5, 32, tmp[c]) & 0x1F);
        const uint16_t slot = (uint16_t)((rq << 5) | code);
        std::memcpy(row + (size_t)c * 2, &slot, 2);
    }
    return rms;
}

void unpack_row_v5(const uint8_t* row, const float* cb5, float* out) {
    for (int c = 0; c < qwen38::tq4::DIM; c++) {
        uint16_t s;
        std::memcpy(&s, row + (size_t)c * 2, 2);
        out[c] = cb5[s & 0x1F];
    }
}
} // namespace

int main() {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    double se4 = 0, se5 = 0, sn = 0, dot4 = 0, dot5 = 0;
    constexpr int trials = 2000;
    uint8_t r4[qwen38::tq4::ROW_BYTES], r5[qwen38::tq4::ROW_BYTES];
    for (int t = 0; t < trials; t++) {
        const uint32_t seed = 0x1234u;
        float v[256], f4[256], f5[256], y4[256], y5[256];
        for (int i = 0; i < 256; i++) v[i] = nd(rng);
        const float i4 = qwen38::tq4::pack_row_v(v, seed, CB4, r4);
        const float i5 = pack_row_v5(v, seed, CB5, r5);
        qwen38::tq4::unpack_row_v(r4, CB4, f4, nullptr);
        unpack_row_v5(r5, CB5, f5);
        for (int i = 0; i < 256; i++) {
            y4[i] = f4[i] * i4;
            y5[i] = f5[i] * i5;
        }
        qwen38::tq4::from_domain(y4, 256, seed);
        qwen38::tq4::from_domain(y5, 256, seed);
        for (int i = 0; i < 256; i++) {
            sn += (double)v[i] * v[i];
            se4 += (double)(v[i] - y4[i]) * (v[i] - y4[i]);
            se5 += (double)(v[i] - y5[i]) * (v[i] - y5[i]);
            dot4 += (double)v[i] * y4[i];
            dot5 += (double)v[i] * y5[i];
        }
    }
    const auto snr = [&](double se) { return 10.0 * std::log10(sn / se); };
    const double cos4 = dot4 / std::sqrt(sn * (sn - se4));
    const double cos5 = dot5 / std::sqrt(sn * (sn - se5));
    std::printf("V4 (new):  SNR %.2f dB, cos %.6f, rel L2 %.4f\n", snr(se4),
                cos4, std::sqrt(se4 / sn));
    std::printf("V5 (old):  SNR %.2f dB, cos %.6f, rel L2 %.4f\n", snr(se5),
                cos5, std::sqrt(se5 / sn));
    std::printf("SNR loss of V4 vs V5: %.2f dB\n", snr(se5) - snr(se4));
    return 0;
}
