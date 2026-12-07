// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file l1_vs_l8.cpp
/// \brief Where does speculative decoding part ways with plain decoding at T=0?
///
/// Plain decode takes forward(): one verify row, its logits rounded to bf16,
/// and the sampler argmaxes *that*. Speculation takes prefill_verify(): the
/// same rows, argmaxed in fp32 inside verify_cpu. This scans real text and
/// reports every position where the two argmaxes differ, with the top-2 margin
/// that made it possible.
///
/// Not part of the library: tools/ is outside the Makefile's *.cpp glob.
///
/// Build (HRX, from tools/; see ../../hrx.mk for the package prefix):
///   g++ -O3 -mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma -fopenmp -std=c++20 \
///       -DFLM_USE_HRX -I$HRX_HOME/include/hrx -I$HRX_HOME/include \
///       -I../../../include -I../../q4nx l1_vs_l8.cpp \
///       -L<lib dir> -lqwen3_8mtp_npu -lq4_npu_eXpress -L$HRX_HOME/lib -lhrx \
///       -Wl,-rpath,<lib dir>:$HRX_HOME/lib -o l1_vs_l8
///
/// Run: ./l1_vs_l8 <model_dir> <exec_root> <ids.txt> [window] [step]
///      ids.txt is one integer per line (llama-tokenize --ids).

#include "models/qwen3_8mtp/qwen3_8mtp_npu.hpp"
#include "lm_config.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

std::vector<int> read_ids(const char* path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot read %s\n", path); std::exit(1); }
    std::vector<int> v;
    std::string tok;
    while (f >> tok) {
        char* end = nullptr;
        long x = std::strtol(tok.c_str(), &end, 10);
        if (end != tok.c_str()) v.push_back((int)x);
    }
    return v;
}

/// argmax of the fp32 row, and the top-2 margin in fp32
int argmax_f32(const float* lg, int n, float* margin) {
    int best = 0;
    float m1 = lg[0], m2 = -1e30f;
    for (int i = 1; i < n; i++) {
        const float v = lg[i];
        if (v > m1) { m2 = m1; m1 = v; best = i; }
        else if (v > m2) { m2 = v; }
    }
    if (margin) *margin = m1 - m2;
    return best;
}

/// argmax of the bf16-rounded row: what the plain path's sampler actually sees
int argmax_bf16(const bf16* lg, int n, float* margin) {
    int best = 0;
    float m1 = (float)lg[0], m2 = -1e30f;
    for (int i = 1; i < n; i++) {
        const float v = (float)lg[i];
        if (v > m1) { m2 = m1; m1 = v; best = i; }
        else if (v > m2) { m2 = v; }
    }
    if (margin) *margin = m1 - m2;
    return best;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model_dir> <exec_root> <ids.txt> [window] [step]\n", argv[0]);
        return 2;
    }
    const std::string model_dir = argv[1];
    const int window = argc > 4 ? std::atoi(argv[4]) : 512;
    const int step   = argc > 5 ? std::atoi(argv[5]) : 128;

    LM_Config config;
    config.model_path = model_dir;
    config.model_name = "Qwen3.8-27B-NPU2";
    config.exec_path  = argv[2];
    {
        std::ifstream f(model_dir + "/config.json");
        if (!f) { std::fprintf(stderr, "cannot read config.json\n"); return 1; }
        f >> config._json_config;
    }

    std::vector<int> all = read_ids(argv[3]);
    std::printf("ids: %zu tokens, window %d, step %d\n", all.size(), window, step);
    flm_rt::device      npu_dev(0);
    npu_xclbin_manager  npu_mgr(npu_device::device_npu2, &npu_dev, false);
    qwen3_8mtp_npu      engine(config, &npu_mgr, 4096);
    {
        Q4NX q4nx(model_dir);
        engine.load_weights(q4nx);
    }
    std::printf("weights loaded\n");
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    // spec mode: <ids> spec <prefix> <cycles> <k>
    if (argc > 7 && std::strcmp(argv[4], "spec") == 0) {
        const int prefix = std::atoi(argv[5]);
        const int cycles = std::atoi(argv[6]);
        const int k      = std::atoi(argv[7]);
        int eos = -1;
        if (config._json_config.contains("eos_token_id")) {
            const auto& e = config._json_config["eos_token_id"];
            if (e.is_number_integer()) eos = e.get<int>();
            else if (e.is_array() && !e.empty()) eos = e[0].get<int>();
        }

        std::vector<int> pre(all.begin(), all.begin() + prefix);
        engine.clear_context();
        buffer<bf16> lg = engine.prefill(pre, nullptr);
        int last = argmax_bf16(lg.data(), (int)lg.size(), nullptr);

        int total = 0, accepted = 0, cyc = 0, declined = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < cycles && last != eos; i++) {
            std::vector<int> ac = engine.speculate(last, k);
            if (ac.empty()) {
                buffer<bf16> y = engine.forward(last);
                last = argmax_bf16(y.data(), (int)y.size(), nullptr);
                total += 1;
                declined++;
            }
            else {
                total += (int)ac.size();
                accepted += (int)ac.size() - 1;
                cyc++;
                last = ac.back();
            }
        }
        const double s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        std::printf("spec k=%d prefix=%d: %d cycles, %.2f accepted/cycle, %d declines, "
                    "%d tokens, %.2f t/s\n",
                    k, prefix, cyc, cyc ? (double)accepted / cyc : 0.0, declined, total, total / s);
        std::printf("engine: %s\n", engine.speculation_stats().c_str());
        return 0;
    }

    int checked = 0, flips = 0, near = 0, tail_checked = 0, tail_flips = 0;
    float min_margin = 1e30f;
    std::map<int, int> margin_buckets;
    int width_checked = 0, width_flips = 0;
    int tiled_checked = 0, tiled_flips = 0;
    for (int start = 0; (size_t)start + window + 8 <= all.size(); start += step) {
        std::vector<int> pre(all.begin() + start, all.begin() + start + window);
        std::vector<int> batch(all.begin() + start + window, all.begin() + start + window + 8);

        engine.clear_context();
        engine.prefill(pre, nullptr);
        std::vector<int> drafts(batch.begin() + 1, batch.end()), got;
        engine.prefill_verify(batch, drafts, got);

        engine.clear_context();
        engine.prefill(pre, nullptr);
        std::vector<int> one(8, -1);
        std::vector<float> margin(8, 0.0f);
        for (int i = 0; i < 8; i++) {
            buffer<bf16> lg = engine.forward(batch[i]);
            one[i] = argmax_bf16(lg.data(), (int)lg.size(), &margin[i]);
        }

        for (int i = 0; i < 8; i++) {
            checked++;
            if (margin[i] < min_margin) min_margin = margin[i];
            const int b = margin[i] < 0.02f ? 0 : margin[i] < 0.05f ? 1
                        : margin[i] < 0.10f ? 2 : margin[i] < 0.25f ? 3 : 4;
            margin_buckets[b]++;
            if (margin[i] < 0.10f) near++;
            if (got[i] != one[i]) {
                flips++;
                std::printf("FLIP start %d pos %d: fp32 %d, bf16 %d, margin %.5f\n",
                            start, i, got[i], one[i], margin[i]);
            }
        }

        // arm D: same first two ids, different tail. Row 1 predicts the token
        // after batch[1] in both, so its argmax may not depend on the tail at
        // all -- if it does, the verify rows are not independent of the rest of
        // the batch, and two drafters (different tails) can disagree on the
        // same prefix.
        std::vector<int> b2 = batch;
        for (int i = 2; i < 8; i++) b2[i] = 5000 + ((batch[i] * 977 + 13) % 4000);
        engine.clear_context();
        engine.prefill(pre, nullptr);
        std::vector<int> dA(batch.begin() + 1, batch.end()), gA;
        engine.prefill_verify(batch, dA, gA);
        engine.clear_context();
        engine.prefill(pre, nullptr);
        std::vector<int> dB(b2.begin() + 1, b2.end()), gB;
        engine.prefill_verify(b2, dB, gB);
        tail_checked += 2;
        for (int i = 0; i < 2; i++) {
            if (gA[i] != gB[i]) {
                tail_flips++;
                std::printf("TAIL start %d pos %d: %d vs %d (same prefix)\n",
                            start, i, gA[i], gB[i]);
            }
        }

        // arm E: fp32 at two batch widths. Both argmaxes are taken inside
        // verify_cpu over fp32 rows, so this is the width sensitivity alone.
        engine.clear_context();
        engine.prefill(pre, nullptr);
        std::vector<int> d8(batch.begin() + 1, batch.end()), g8;
        engine.prefill_verify(batch, d8, g8);
        std::vector<int> b2v(batch.begin(), batch.begin() + 2);
        std::vector<int> d2(b2v.begin() + 1, b2v.end()), g2;
        engine.clear_context();
        engine.prefill(pre, nullptr);
        engine.prefill_verify(b2v, d2, g2);
        width_checked += 2;
        for (int i = 0; i < 2; i++) {
            if (g8[i] != g2[i]) {
                width_flips++;
                std::printf("WIDTH start %d pos %d: L=8 %d, L=2 %d (fp32 both)\n",
                            start, i, g8[i], g2[i]);
            }
        }

        // arm F: a 12-row verify (tiled 8 + 4) with a partial accept that fits
        // the first tile. The lifted state must match a clean sequential decode
        // of the same prefix -- that is the tiled commit.
        if ((size_t)start + window + 12 <= all.size()) {
            std::vector<int> b12(all.begin() + start + window,
                                 all.begin() + start + window + 12);
            engine.clear_context();
            engine.prefill(pre, nullptr);
            std::vector<int> d11(b12.begin() + 1, b12.end()), gl;
            engine.prefill_verify(b12, d11, gl);
            std::vector<int> bad12(b12.begin() + 1, b12.end());
            for (int i = 0; i < 11; i++) bad12[i] = gl[i];
            bad12[3] = (bad12[3] + 7) % 1000;

            engine.clear_context();
            engine.prefill(pre, nullptr);
            std::vector<int> g12;
            const int acc12 = engine.prefill_verify(b12, bad12, g12);
            const int commit12 = std::min(acc12 + 1, 12);
            const int next2 = all[start + window + 12];
            buffer<bf16> t1 = engine.forward(next2);
            const int a2 = argmax_bf16(t1.data(), (int)t1.size(), nullptr);

            engine.clear_context();
            engine.prefill(pre, nullptr);
            for (int i = 0; i < commit12; i++) engine.forward(b12[i]);
            buffer<bf16> t2 = engine.forward(next2);
            const int b2 = argmax_bf16(t2.data(), (int)t2.size(), nullptr);

            tiled_checked++;
            if (a2 != b2) {
                tiled_flips++;
                std::printf("TILED start %d: commit %d (accepted %d), next %d vs %d\n",
                            start, commit12, acc12, a2, b2);
            }
        }
        if ((start / step) % 10 == 0)
            std::printf("  .. start %d: %d checked, %d flips, min margin %.5f\n",
                        start, checked, flips, min_margin);
    }
    std::printf("\nchecked %d positions, %d fp32-vs-bf16 argmax flips (%d with margin < 0.10)\n",
                checked, flips, near);
    std::printf("tail-independence: %d rows, %d flips\n", tail_checked, tail_flips);
    std::printf("width L=8 vs L=2 (fp32 both): %d rows, %d flips\n", width_checked, width_flips);
    std::printf("tiled L=12 commit vs sequential: %d windows, %d flips\n", tiled_checked, tiled_flips);
    std::printf("margins: <0.02 %d, <0.05 %d, <0.10 %d, <0.25 %d, rest %d; min %.6f\n",
                margin_buckets[0], margin_buckets[1], margin_buckets[2],
                margin_buckets[3], margin_buckets[4], min_margin);
    return flips == 0 ? 0 : 1;
}
