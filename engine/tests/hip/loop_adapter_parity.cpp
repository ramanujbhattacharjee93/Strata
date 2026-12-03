// HIP parity for the loop-adapter's GPU math and state helpers.
//
// No model files and no 280 MiB checkpoint are needed: the test writes a tiny synthetic safetensors + sidecar
// (the same format loop_adapter_load consumes in the engine), then compares each public helper against an
// independent FP64 host oracle. Small n_tok exercises the shuffle-based FP32 kernels; larger n_tok exercises
// the hipBLAS Sgemm path selected by the kCublasMinTok threshold in loop_adapter.cu.
//
// The tolerances below are FP32-vs-FP64 guard bands measured on gfx1201 (2026-12-01): worst workspace-entry
// |err| was 0.000883 (shuffle path) and 0.001036 (hipBLAS Sgemm path); every other helper was < 0.0000005.
// kAtol=2e-3 leaves ~2x margin over that worst case; the epilogue bands stay at their original 1e-5.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/loop_adapter.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using strata::kernels::LoopTarget;

constexpr int kNEmb = 64;
constexpr int kHc = 2;
constexpr int kHcDim = kNEmb * kHc;
constexpr int kNLayers = 8;
constexpr int kCoreStart = 2;
constexpr int kCoreEnd = 4;
constexpr int kCodaLayers = 2;
constexpr int kQsaInterval = 4;
constexpr int kRank = 4;
constexpr int kLoraIn = kNEmb;
constexpr int kLoraOut = 32;
constexpr double kEps = 1e-6;

constexpr double kAtol = 2e-3;
constexpr double kRtol = 2e-3;
constexpr double kEpilogueAtol = 1e-5;
constexpr double kEpilogueRtol = 1e-5;

#define HIP_OK(call)                                                                                               \
    do {                                                                                                           \
        const hipError_t hip_err = (call);                                                                         \
        if (hip_err != hipSuccess) {                                                                               \
            std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(hip_err));       \
            return 2;                                                                                              \
        }                                                                                                          \
    } while (0)

struct DevBuffer {
    float* p = nullptr;

    explicit DevBuffer(size_t n) {
        if (hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(float)) != hipSuccess) p = nullptr;
    }
    ~DevBuffer() {
        if (p) (void) hipFree(p);
    }
    DevBuffer(const DevBuffer&) = delete;
    DevBuffer& operator=(const DevBuffer&) = delete;
};

struct Stream {
    hipStream_t s = nullptr;
    Stream() { (void) hipStreamCreateWithFlags(&s, hipStreamNonBlocking); }
    ~Stream() {
        if (s) (void) hipStreamDestroy(s);
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct FreeAdapter {
    ~FreeAdapter() { strata::kernels::loop_adapter_free(); }
};

struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(float));
    if (!v.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

void put(std::map<std::string, Tensor>& tensors, const std::string& name, std::vector<int64_t> shape,
         std::vector<float> data) {
    tensors.emplace(name, Tensor{std::move(shape), std::move(data)});
}

bool write_checkpoint(const std::string& path, const std::map<std::string, Tensor>& tensors) {
    std::ostringstream header;
    header << '{';
    uint64_t offset = 0;
    bool first = true;
    for (const auto& [name, tensor] : tensors) {
        if (!first) header << ',';
        first = false;
        header << '"' << name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t i = 0; i < tensor.shape.size(); ++i) {
            if (i) header << ',';
            header << tensor.shape[i];
        }
        const uint64_t end = offset + tensor.data.size() * sizeof(float);
        header << "],\"data_offsets\":[" << offset << ',' << end << "]}";
        offset = end;
    }
    header << '}';
    std::string hdr = header.str();
    while (hdr.size() % 8) hdr.push_back(' ');

    std::ofstream f(path, std::ios::binary);
    const uint64_t len = hdr.size();
    f.write(reinterpret_cast<const char*>(&len), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& [name, tensor] : tensors) {
        const auto bytes = f32_bytes(tensor.data);
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    return static_cast<bool>(f);
}

struct Fixture {
    std::vector<float> ns_w, na_w, entry_a, entry_b, gs, gm;
    std::vector<std::vector<float>> mix_norm_w, mix_a, mix_b, mix_g, mix_dk;
    std::vector<float> lora_a, lora_b, coda_a, coda_b;
};

std::vector<float> noise(std::mt19937& rng, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

Fixture make_checkpoint(const std::string& path) {
    std::mt19937 rng(20261201);
    Fixture f;
    std::map<std::string, Tensor> tensors;

    f.ns_w = noise(rng, kHcDim, 0.8f, 1.2f);
    f.na_w = noise(rng, kHcDim, 0.8f, 1.2f);
    put(tensors, "workspace_entry.norm_s.weight", {kHcDim}, f.ns_w);
    put(tensors, "workspace_entry.norm_a.weight", {kHcDim}, f.na_w);
    f.entry_a = noise(rng, kRank * 2 * kHcDim, -0.08f, 0.08f);
    f.entry_b = noise(rng, kHcDim * kRank, -0.08f, 0.08f);
    f.gs = noise(rng, kHcDim, -0.3f, 0.3f);
    f.gm = noise(rng, kHcDim, -0.3f, 0.3f);
    put(tensors, "workspace_entry.entry_a", {kRank, 2 * kHcDim}, f.entry_a);
    put(tensors, "workspace_entry.entry_b", {kHcDim, kRank}, f.entry_b);
    put(tensors, "workspace_entry.g_state_base", {kHcDim}, f.gs);
    put(tensors, "workspace_entry.g_mix_base", {kHcDim}, f.gm);

    const int core_len = kCoreEnd - kCoreStart;
    f.mix_a.resize(core_len);
    f.mix_b.resize(core_len);
    f.mix_g.resize(core_len);
    f.mix_dk.resize(core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        f.mix_norm_w.push_back(noise(rng, kHcDim, 0.8f, 1.2f));
        put(tensors, pfx + "norm.weight", {kHcDim}, f.mix_norm_w.back());
        f.mix_a[i] = noise(rng, kRank * kHcDim, -0.08f, 0.08f);
        f.mix_b[i] = noise(rng, kHcDim * kRank, -0.08f, 0.08f);
        f.mix_g[i] = noise(rng, kHcDim, -0.3f, 0.3f);
        f.mix_dk[i] = noise(rng, kHcDim, -0.05f, 0.05f);
        put(tensors, pfx + "mix_a", {kRank, kHcDim}, f.mix_a[i]);
        put(tensors, pfx + "mix_b", {kHcDim, kRank}, f.mix_b[i]);
        put(tensors, pfx + "gamma", {kHcDim}, f.mix_g[i]);
        put(tensors, pfx + "delta_kappa", {kHcDim}, f.mix_dk[i]);
    }

    // One core LoRA and one coda LoRA. alpha == rank makes b_eff == b, so the oracle can fold neither gate.
    f.lora_a = noise(rng, kRank * kLoraIn, -0.05f, 0.05f);
    f.lora_b = noise(rng, kLoraOut * kRank, -0.05f, 0.05f);
    put(tensors, "core_steps.0.layer.linear_attn.in_proj_qkv.lora_a", {kRank, kLoraIn}, f.lora_a);
    put(tensors, "core_steps.0.layer.linear_attn.in_proj_qkv.lora_b", {kLoraOut, kRank}, f.lora_b);
    f.coda_a = noise(rng, kRank * kLoraIn, -0.05f, 0.05f);
    f.coda_b = noise(rng, kLoraOut * kRank, -0.05f, 0.05f);
    put(tensors, "coda.0.mlp.gate.lora_a", {kRank, kLoraIn}, f.coda_a);
    put(tensors, "coda.0.mlp.gate.lora_b", {kLoraOut, kRank}, f.coda_b);

    if (!write_checkpoint(path, tensors)) return f;
    const std::string sidecar = path.substr(0, path.size() - std::strlen(".safetensors")) + ".json";
    std::ofstream j(sidecar);
    j << "{\"core_start\":" << kCoreStart << ",\"core_end\":" << kCoreEnd << ",\"coda_lora_layers\":"
      << kCodaLayers << ",\"t_max\":3,\"lora_alpha\":" << kRank << ",\"mode\":\"gated_workspace\","
      << "\"per_pass_conditioning\":true}";
    return f;
}

bool close(const char* what, const std::vector<float>& got, const std::vector<float>& want, double atol,
           double rtol) {
    int bad = 0;
    double worst = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double err = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
        const double tol = atol + rtol * std::fabs(static_cast<double>(want[i]));
        worst = std::max(worst, err / tol);
        if (!std::isfinite(got[i]) || err > tol) {
            if (bad++ < 3)
                std::fprintf(stderr, "%s[%zu]: got %.9g want %.9g (err %.3g tol %.3g)\n", what, i, got[i], want[i],
                             err, tol);
        }
    }
    std::printf("  %-24s %5zu values, worst err/tol %.6f%s\n", what, want.size(), worst, bad ? "  FAIL" : "");
    return bad == 0;
}

std::vector<float> host_workspace(const Fixture& f, const std::vector<float>& anchor,
                                  const std::vector<float>& m_prev, int n_tok) {
    std::vector<float> out(static_cast<size_t>(n_tok) * kHcDim);
    std::vector<double> ns(kHcDim), na(kHcDim), rms_a(kHc), tmp(kRank);
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < kHc; ++c) {
            double sa = 0, sm = 0;
            for (int j = 0; j < kNEmb; ++j) {
                const double a = anchor[static_cast<size_t>(t) * kHcDim + c * kNEmb + j];
                const double m = m_prev[static_cast<size_t>(t) * kHcDim + c * kNEmb + j];
                sa += a * a;
                sm += m * m;
            }
            const double inv_a = 1.0 / std::sqrt(sa / kNEmb + kEps);
            const double inv_m = 1.0 / std::sqrt(sm / kNEmb + kEps);
            rms_a[c] = 1.0 / inv_a;
            for (int j = 0; j < kNEmb; ++j) {
                const size_t w = static_cast<size_t>(c * kNEmb + j);
                na[w] = anchor[static_cast<size_t>(t) * kHcDim + c * kNEmb + j] * inv_a * f.na_w[w];
                ns[w] = m_prev[static_cast<size_t>(t) * kHcDim + c * kNEmb + j] * inv_m * f.ns_w[w];
            }
        }
        for (int r = 0; r < kRank; ++r) {
            double s = 0;
            for (int j = 0; j < kHcDim; ++j)
                s += ns[j] * f.entry_a[static_cast<size_t>(r) * 2 * kHcDim + j] +
                     na[j] * f.entry_a[static_cast<size_t>(r) * 2 * kHcDim + kHcDim + j];
            tmp[r] = s;
        }
        for (int j = 0; j < kHcDim; ++j) {
            double delta = 0;
            for (int r = 0; r < kRank; ++r) delta += tmp[r] * f.entry_b[static_cast<size_t>(j) * kRank + r];
            const size_t idx = static_cast<size_t>(t) * kHcDim + j;
            const double a = anchor[idx];
            const double s_hat = ns[j] * rms_a[j / kNEmb];
            out[idx] = static_cast<float>(a + std::tanh(f.gs[j]) * (s_hat - a) + std::tanh(f.gm[j]) * delta);
        }
    }
    return out;
}

std::vector<float> host_mixer(const Fixture& f, const std::vector<float>& x, const std::vector<float>& m_prev,
                              int core_step, int n_tok) {
    std::vector<float> out(static_cast<size_t>(n_tok) * kHcDim);
    std::vector<double> ns(kHcDim), tmp(kRank);
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < kHc; ++c) {
            double sm = 0;
            for (int j = 0; j < kNEmb; ++j) {
                const double m = m_prev[static_cast<size_t>(t) * kHcDim + c * kNEmb + j];
                sm += m * m;
            }
            const double inv = 1.0 / std::sqrt(sm / kNEmb + kEps);
            for (int j = 0; j < kNEmb; ++j) {
                const size_t w = static_cast<size_t>(c * kNEmb + j);
                ns[w] = m_prev[static_cast<size_t>(t) * kHcDim + c * kNEmb + j] * inv *
                        f.mix_norm_w[static_cast<size_t>(core_step)][w];
            }
        }
        for (int r = 0; r < kRank; ++r) {
            double s = 0;
            for (int j = 0; j < kHcDim; ++j) s += ns[j] * f.mix_a[core_step][static_cast<size_t>(r) * kHcDim + j];
            tmp[r] = s;
        }
        for (int j = 0; j < kHcDim; ++j) {
            double delta = 0;
            for (int r = 0; r < kRank; ++r) delta += tmp[r] * f.mix_b[core_step][static_cast<size_t>(j) * kRank + r];
            const size_t idx = static_cast<size_t>(t) * kHcDim + j;
            const double xv = x[idx];
            out[idx] = static_cast<float>(xv + f.mix_dk[core_step][j] * xv + f.mix_g[core_step][j] * delta);
        }
    }
    return out;
}

std::vector<float> host_lora(const std::vector<float>& x, int x_ld, std::vector<float> y, int y_ld,
                             const std::vector<float>& a, const std::vector<float>& b, int n_tok) {
    std::vector<double> tmp(kRank);
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < kRank; ++r) {
            double s = 0;
            for (int k = 0; k < kLoraIn; ++k)
                s += static_cast<double>(x[static_cast<size_t>(t) * x_ld + k]) *
                     a[static_cast<size_t>(r) * kLoraIn + k];
            tmp[r] = s;
        }
        for (int o = 0; o < kLoraOut; ++o) {
            double delta = 0;
            for (int r = 0; r < kRank; ++r) delta += tmp[r] * b[static_cast<size_t>(o) * kRank + r];
            y[static_cast<size_t>(t) * y_ld + o] += static_cast<float>(delta);
        }
    }
    return y;
}

std::vector<float> host_cd(const std::vector<float>& cur, const std::vector<float>& ref, float omega, int n_tok) {
    std::vector<float> out(cur.size());
    std::vector<double> b(kHcDim);
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < kHc; ++c) {
            double sc = 0, sb = 0;
            for (int j = 0; j < kNEmb; ++j) {
                const size_t idx = (static_cast<size_t>(t) * kHc + c) * kNEmb + j;
                const double cv = cur[idx];
                b[j] = cv + omega * (cv - ref[idx]);
                sc += cv * cv;
                sb += b[j] * b[j];
            }
            const double scale = std::sqrt(sc / kNEmb + kEps) / std::sqrt(sb / kNEmb + kEps);
            for (int j = 0; j < kNEmb; ++j) {
                const size_t idx = (static_cast<size_t>(t) * kHc + c) * kNEmb + j;
                out[idx] = static_cast<float>(b[j] * scale);
            }
        }
    }
    return out;
}

bool check_state_helpers(bool loaded) {
    using strata::kernels::build_loop_schedule;
    using strata::kernels::loop_extra_gdn_slots;
    using strata::kernels::loop_extra_qsa_slots;
    using strata::kernels::loop_split_cyclic;

    if (!loaded) {
        if (loop_extra_gdn_slots(0, kNLayers, kQsaInterval) != 0 ||
            loop_extra_qsa_slots(0, kNLayers, kQsaInterval) != 0 || loop_split_cyclic({0, 3}) ||
            build_loop_schedule(kNLayers, kQsaInterval, 0, kNLayers).size() != kNLayers) {
            std::fprintf(stderr, "unloaded loop state helpers are not inert\n");
            return false;
        }
        std::puts("  loop state helpers    unloaded: inert");
        return true;
    }

    if (loop_extra_gdn_slots(0, kNLayers, kQsaInterval) != 1 ||
        loop_extra_qsa_slots(0, kNLayers, kQsaInterval) != 1 || !loop_split_cyclic({0, 3}) ||
        loop_split_cyclic({0, kCoreEnd})) {
        std::fprintf(stderr, "loaded loop slot counts / cyclic split are wrong\n");
        return false;
    }
    // The T=2 schedule is the 8 base layers plus one extra visit of each of the 2 core layers.
    constexpr int kCoreLen = kCoreEnd - kCoreStart;
    constexpr int kExpectedSteps = kNLayers + kCoreLen;
    const auto steps = build_loop_schedule(kNLayers, kQsaInterval, 0, kNLayers);
    if (steps.size() != kExpectedSteps) {
        std::fprintf(stderr, "loaded schedule has %zu steps, expected %d\n", steps.size(), kExpectedSteps);
        return false;
    }
    for (int i = 0; i < kCoreEnd; ++i)
        if (steps[i].layer != i || steps[i].pass != 0) return false;
    for (int i = 0; i < kCoreLen; ++i) {
        const auto& s = steps[kCoreEnd + i];
        if (s.pass != 1 || s.core_step != i || s.layer != kCoreStart + i || !s.run_cross_pass_mixer ||
            s.run_workspace_entry != (i == 0))
            return false;
        if ((s.layer % kQsaInterval) == kQsaInterval - 1) {
            if (s.qsa_slot != kNLayers / kQsaInterval) return false;
        } else if (s.gdn_slot != kNLayers - kNLayers / kQsaInterval) {
            return false;
        }
    }
    for (int i = 0; i < kNLayers - kCoreEnd; ++i)
        if (steps[kCoreEnd + kCoreLen + i].layer != kCoreEnd + i || steps[kCoreEnd + kCoreLen + i].pass != 0)
            return false;
    std::printf("  %-24s %d steps, 1 GDN + 1 QSA extra slot\n", "loop state helpers", kExpectedSteps);
    return true;
}

bool check_case(const Fixture& f, int n_tok, hipStream_t stream) {
    std::mt19937 rng(77 + n_tok);
    const size_t n = static_cast<size_t>(n_tok) * kHcDim;
    auto anchor = noise(rng, n, -1.0f, 1.0f);
    auto m_prev = noise(rng, n, -1.0f, 1.0f);

    DevBuffer d_anchor(n), d_mprev(n), d_out(n);
    if (!d_anchor.p || !d_mprev.p || !d_out.p) return false;
    HIP_OK(hipMemcpy(d_anchor.p, anchor.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_mprev.p, m_prev.data(), n * sizeof(float), hipMemcpyHostToDevice));

    strata::kernels::loop_workspace_entry(d_anchor.p, d_mprev.p, d_out.p, 0, n_tok, stream);
    HIP_OK(hipStreamSynchronize(stream));
    std::vector<float> got(n);
    HIP_OK(hipMemcpy(got.data(), d_out.p, n * sizeof(float), hipMemcpyDeviceToHost));
    if (!close("workspace entry", got, host_workspace(f, anchor, m_prev, n_tok), kAtol, kRtol)) return false;

    auto x = noise(rng, n, -1.0f, 1.0f);
    HIP_OK(hipMemcpy(d_anchor.p, x.data(), n * sizeof(float), hipMemcpyHostToDevice));
    strata::kernels::loop_cross_pass_mixer(d_anchor.p, d_mprev.p, d_out.p, 0, 0, n_tok, stream);
    HIP_OK(hipStreamSynchronize(stream));
    HIP_OK(hipMemcpy(got.data(), d_out.p, n * sizeof(float), hipMemcpyDeviceToHost));
    if (!close("cross-pass mixer", got, host_mixer(f, x, m_prev, 0, n_tok), kAtol, kRtol)) return false;

    // Strided LoRA inputs/outputs: the padding must survive untouched.
    const int x_ld = kLoraIn + 5, y_ld = kLoraOut + 7;
    std::vector<float> hx(static_cast<size_t>(n_tok) * x_ld, 0.0f), hy(static_cast<size_t>(n_tok) * y_ld, 0.125f);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    for (int t = 0; t < n_tok; ++t)
        for (int k = 0; k < kLoraIn; ++k) hx[static_cast<size_t>(t) * x_ld + k] = unit(rng);
    DevBuffer d_x(static_cast<size_t>(n_tok) * x_ld), d_y(static_cast<size_t>(n_tok) * y_ld);
    if (!d_x.p || !d_y.p) return false;
    HIP_OK(hipMemcpy(d_x.p, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_y.p, hy.data(), hy.size() * sizeof(float), hipMemcpyHostToDevice));
    strata::kernels::loop_lora_add(d_x.p, x_ld, d_y.p, y_ld, 1, kCoreStart, LoopTarget::kGdnQkv, n_tok, stream);
    HIP_OK(hipStreamSynchronize(stream));
    std::vector<float> gy(hy.size());
    HIP_OK(hipMemcpy(gy.data(), d_y.p, gy.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (!close("core LoRA f32", gy, host_lora(hx, x_ld, hy, y_ld, f.lora_a, f.lora_b, n_tok), kAtol, kRtol))
        return false;

    std::vector<uint16_t> hx16(hx.size());
    for (size_t i = 0; i < hx.size(); ++i) hx16[i] = strata::kernels::f16_from_f32(hx[i]);
    HIP_OK(hipMemcpy(d_x.p, hx16.data(), hx16.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_y.p, hy.data(), hy.size() * sizeof(float), hipMemcpyHostToDevice));
    strata::kernels::loop_lora_add_f16(reinterpret_cast<const uint16_t*>(d_x.p), x_ld, d_y.p, y_ld, 1, kCoreStart,
                                       LoopTarget::kGdnQkv, n_tok, stream);
    HIP_OK(hipStreamSynchronize(stream));
    HIP_OK(hipMemcpy(gy.data(), d_y.p, gy.size() * sizeof(float), hipMemcpyDeviceToHost));
    std::vector<float> x16(hx.size());
    for (size_t i = 0; i < hx.size(); ++i) x16[i] = strata::kernels::f32_from_f16(hx16[i]);
    if (!close("core LoRA f16", gy, host_lora(x16, x_ld, hy, y_ld, f.lora_a, f.lora_b, n_tok), kAtol, kRtol))
        return false;

    HIP_OK(hipMemcpy(d_x.p, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_y.p, hy.data(), hy.size() * sizeof(float), hipMemcpyHostToDevice));
    strata::kernels::loop_lora_add(d_x.p, x_ld, d_y.p, y_ld, 0, kCoreEnd, LoopTarget::kMoeGate, n_tok, stream);
    HIP_OK(hipStreamSynchronize(stream));
    HIP_OK(hipMemcpy(gy.data(), d_y.p, gy.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (!close("coda LoRA f32", gy, host_lora(hx, x_ld, hy, y_ld, f.coda_a, f.coda_b, n_tok), kAtol, kRtol))
        return false;

    const int hv = 8;
    const size_t ab = static_cast<size_t>(n_tok) * hv;
    auto alpha = noise(rng, ab, -8.0f, 8.0f), beta = noise(rng, ab, -4.0f, 4.0f);
    auto dt = noise(rng, hv, -2.0f, 2.0f), ssm_a = noise(rng, hv, 0.25f, 1.0f);
    DevBuffer d_alpha(ab), d_beta(ab), d_dt(hv), d_ssm(hv), d_gate(ab), d_sigmoid(ab);
    if (!d_alpha.p || !d_beta.p || !d_dt.p || !d_ssm.p || !d_gate.p || !d_sigmoid.p) return false;
    HIP_OK(hipMemcpy(d_alpha.p, alpha.data(), ab * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_beta.p, beta.data(), ab * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_dt.p, dt.data(), hv * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_ssm.p, ssm_a.data(), hv * sizeof(float), hipMemcpyHostToDevice));
    strata::kernels::loop_gdn_ab_epilogue(d_alpha.p, d_beta.p, d_dt.p, d_ssm.p, d_gate.p, d_sigmoid.p, hv, n_tok,
                                          stream);
    HIP_OK(hipStreamSynchronize(stream));
    std::vector<float> gate(ab), sigmoid(ab);
    HIP_OK(hipMemcpy(gate.data(), d_gate.p, ab * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(sigmoid.data(), d_sigmoid.p, ab * sizeof(float), hipMemcpyDeviceToHost));
    std::vector<float> want_gate(ab), want_sigmoid(ab);
    for (size_t i = 0; i < ab; ++i) {
        const double a = alpha[i] + dt[i % hv];
        const double sp = a > 20.0 ? a : std::log1p(std::exp(a));
        want_gate[i] = static_cast<float>(sp * ssm_a[i % hv]);
        want_sigmoid[i] = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(beta[i]))));
    }
    if (!close("GDN epilogue gate", gate, want_gate, kEpilogueAtol, kEpilogueRtol) ||
        !close("GDN epilogue beta", sigmoid, want_sigmoid, kEpilogueAtol, kEpilogueRtol))
        return false;

    auto ref = noise(rng, n, -1.0f, 1.0f);
    DevBuffer d_ref(n);
    if (!d_ref.p) return false;
    HIP_OK(hipMemcpy(d_anchor.p, m_prev.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_ref.p, ref.data(), n * sizeof(float), hipMemcpyHostToDevice));
    constexpr float kOmega = 0.25f;
    strata::kernels::loop_cd_hidden(d_anchor.p, d_ref.p, d_out.p, kOmega, n_tok, stream);
    HIP_OK(hipStreamSynchronize(stream));
    HIP_OK(hipMemcpy(got.data(), d_out.p, n * sizeof(float), hipMemcpyDeviceToHost));
    return close("loop-cd hidden", got, host_cd(m_prev, ref, kOmega, n_tok), kAtol, kRtol);
}

}  // namespace

int main() {
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0) {
        std::printf("loop_adapter_parity SKIPPED: no HIP device\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) return 2;
    if (prop.warpSize != 32) {
        std::printf("loop_adapter_parity SKIPPED: wave%d, loop-adapter shuffles assume wave32\n", prop.warpSize);
        return 77;
    }

    if (!check_state_helpers(false)) return 1;

    auto stamp = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    const std::filesystem::path dir = std::filesystem::temp_directory_path() /
                                      ("strata-loop-adapter-parity-" + std::to_string(stamp));
    std::filesystem::create_directories(dir);
    const std::string ckpt = (dir / "ckpt_final.safetensors").string();
    const Fixture fixture = make_checkpoint(ckpt);

    std::string summary, err;
    if (!strata::kernels::loop_adapter_load(ckpt, 2, 0.0f, kNLayers, kNEmb, kHc, summary, err)) {
        std::fprintf(stderr, "synthetic loop adapter load failed: %s\n", err.c_str());
        std::filesystem::remove_all(dir);
        return 1;
    }
    FreeAdapter guard;
    const auto& la = strata::kernels::loop_adapter();
    if (!la.loaded() || la.num_passes != 2 || la.core_start != kCoreStart || la.core_end != kCoreEnd ||
        la.hc_dim != kHcDim || la.entry_rank != kRank || la.mixer_rank != kRank) {
        std::fprintf(stderr, "loop_adapter() metadata mismatch: %s\n", summary.c_str());
        std::filesystem::remove_all(dir);
        return 1;
    }
    if (!check_state_helpers(true)) {
        std::filesystem::remove_all(dir);
        return 1;
    }

    Stream stream;
    if (!stream.s) return 2;
    bool ok = true;
    for (int n_tok : {3, 9}) {
        std::printf("loop_adapter_parity: n_tok=%d (%s path)\n", n_tok,
                    n_tok < 8 ? "shuffle kernels" : "hipBLAS Sgemm");
        ok = check_case(fixture, n_tok, stream.s) && ok;
    }
    HIP_OK(hipStreamSynchronize(stream.s));

    std::filesystem::remove_all(dir);
    if (!ok) return 1;
    std::puts("loop_adapter_parity OK: workspace entry, cross-pass mixer, LoRA f32/f16, GDN epilogue, loop-cd");
    return 0;
}
