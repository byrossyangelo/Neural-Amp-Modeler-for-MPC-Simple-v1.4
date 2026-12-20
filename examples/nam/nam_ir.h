// Cabinet impulse responses for the NAM plugin: WAV reader, IR preparation
// (trim, resample to the host rate, cap the length, level-match) and a
// real-time FIR convolver. No dependencies.
//
// The IR is capped at kMaxTaps (2048 taps = 46 ms at 44.1 kHz, enough for a guitar
// cab) so its cost stays predictable on the unit.
#pragma once
#include "nam_resampler.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nam {

// ---- WAV reader: PCM 8/16/24/32, float 32/64, any channel count (first channel is used) ----
inline bool readWav(const unsigned char* d, size_t n, std::vector<float>& out, double& sr, std::string& err) {
    auto u16 = [&](size_t o) { return (unsigned)(d[o] | (d[o + 1] << 8)); };
    auto u32 = [&](size_t o) { return (uint32_t)d[o] | ((uint32_t)d[o + 1] << 8) | ((uint32_t)d[o + 2] << 16) | ((uint32_t)d[o + 3] << 24); };
    if (n < 44 || std::memcmp(d, "RIFF", 4) || std::memcmp(d + 8, "WAVE", 4)) { err = "not a WAV file"; return false; }
    unsigned fmt = 0, ch = 0, bits = 0; uint32_t rate = 0;
    size_t dataOff = 0, dataLen = 0; bool haveFmt = false;
    for (size_t p = 12; p + 8 <= n;) {
        const uint32_t sz = u32(p + 4); const size_t body = p + 8;
        if (!std::memcmp(d + p, "fmt ", 4) && body + 16 <= n) {
            fmt = u16(body); ch = u16(body + 2); rate = u32(body + 4); bits = u16(body + 14); haveFmt = true;
            if (fmt == 0xFFFE && sz >= 26 && body + 26 <= n) fmt = u16(body + 24);       // WAVE_FORMAT_EXTENSIBLE: sub-format
        } else if (!std::memcmp(d + p, "data", 4)) {
            dataOff = body; dataLen = std::min<size_t>(sz, n - body); break;
        }
        p = body + sz + (sz & 1);
    }
    if (!haveFmt || !dataOff) { err = "WAV has no audio"; return false; }
    if (ch < 1 || rate < 1000 || rate > 400000) { err = "bad WAV header"; return false; }
    const unsigned bytes = bits / 8; const bool isFloat = fmt == 3;
    if (!((fmt == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) || (isFloat && (bits == 32 || bits == 64)))) { err = "WAV format not supported"; return false; }
    const size_t frames = dataLen / ((size_t)bytes * ch);
    if (frames < 2) { err = "WAV is empty"; return false; }
    out.resize(frames);
    for (size_t i = 0; i < frames; ++i) {
        const unsigned char* s = d + dataOff + i * bytes * ch;
        float v;
        if (isFloat) { if (bits == 32) { float f; std::memcpy(&f, s, 4); v = f; } else { double f; std::memcpy(&f, s, 8); v = (float)f; } }
        else if (bits == 8) v = ((int)s[0] - 128) / 128.0f;
        else if (bits == 16) v = (int16_t)(s[0] | (s[1] << 8)) / 32768.0f;
        else if (bits == 24) v = (((int32_t)((uint32_t)s[0] << 8 | (uint32_t)s[1] << 16 | (uint32_t)s[2] << 24)) >> 8) / 8388608.0f;
        else v = (int32_t)((uint32_t)s[0] | (uint32_t)s[1] << 8 | (uint32_t)s[2] << 16 | (uint32_t)s[3] << 24) / 2147483648.0f;
        out[i] = std::isfinite(v) ? v : 0.0f;
    }
    sr = rate;
    return true;
}

constexpr int kMaxTaps = 2048;

// Raw IR samples at fileSr -> taps at hostSr: leading silence trimmed, resampled,
// capped with a fade-out, and scaled so the 100 Hz..5 kHz band keeps about unity gain.
inline std::vector<float> prepareIr(std::vector<float> x, double fileSr, double hostSr) {
    float peak = 0; for (float v : x) peak = std::max(peak, std::fabs(v));
    if (peak <= 0) return {};
    size_t first = 0; while (first + 1 < x.size() && std::fabs(x[first]) < 0.002f * peak) ++first;
    x.erase(x.begin(), x.begin() + (long)first);
    if (x.size() > 65536) x.resize(65536);                         // only the first 1.3 s can matter (we keep 46 ms)
    std::vector<float> h;
    if (std::fabs(fileSr - hostSr) > 0.5) {
        Resampler r; r.init(fileSr, hostSr, 512);
        const size_t want = (size_t)std::ceil((double)x.size() * hostSr / fileSr);
        const size_t skip = (size_t)std::ceil(Resampler::kHalf * hostSr / fileSr);   // its own delay
        std::vector<float> in = x; in.resize(x.size() + 4 * Resampler::kHalf, 0.0f);  // flush the tail
        std::vector<float> o(512 + 16);
        std::vector<float> all;
        for (size_t s = 0; s < in.size(); s += 512) {
            const int m = (int)std::min<size_t>(512, in.size() - s);
            const int k = r.process(in.data() + s, m, o.data(), (int)o.size());
            all.insert(all.end(), o.begin(), o.begin() + k);
        }
        if (all.size() > skip) h.assign(all.begin() + (long)skip, all.begin() + (long)std::min(all.size(), skip + want));
    } else h = x;
    if (h.empty()) return {};
    if ((int)h.size() > kMaxTaps) h.resize(kMaxTaps);
    const int fade = std::min<int>((int)h.size() / 4, 256);
    for (int i = 0; i < fade; ++i) h[h.size() - 1 - (size_t)i] *= 0.5f * (1.0f - std::cos(M_PI * (i + 0.5) / fade)) ;
    // level: mean |H(f)| over 16 log-spaced frequencies, 100 Hz .. 5 kHz
    double acc = 0;
    for (int q = 0; q < 16; ++q) {
        const double f = 100.0 * std::pow(50.0, q / 15.0), w = 2 * M_PI * f / hostSr;
        double re = 0, im = 0; for (size_t i = 0; i < h.size(); ++i) { re += h[i] * std::cos(w * (double)i); im -= h[i] * std::sin(w * (double)i); }
        acc += re * re + im * im;
    }
    const double rms = std::sqrt(acc / 16);
    if (rms > 1e-9) { const float g = (float)(1.0 / rms); for (auto& v : h) v *= g; }
    return h;
}

// ---- real-time convolver: uniform-partitioned FFT (overlap-save) ----
// Blocks of kBlock samples, FFT size 2*kBlock, one partition per kBlock taps:
// a 2048-tap IR costs about a tenth of the direct form. The price is kBlock
// samples (1.5 ms at 44.1 kHz) of latency, because a block must be complete
// before it is transformed: output(t) = (h * x)(t - kLatency).
typedef float v4i __attribute__((vector_size(16), aligned(4)));
class Fir {
public:
    static constexpr int kBlock = 64, kN = 2 * kBlock, kBins = kN / 2 + 1, kBP = 68;   // kBP: bins padded to a multiple of 4
    static constexpr int kLatency = kBlock;

    void init(const std::vector<float>& taps) {
        P_ = 0;
        if (taps.empty()) return;
        P_ = ((int)taps.size() + kBlock - 1) / kBlock;
        buildTables();
        hre_.assign((size_t)P_ * kBP, 0.0f); him_.assign((size_t)P_ * kBP, 0.0f);
        xre_.assign((size_t)P_ * kBP, 0.0f); xim_.assign((size_t)P_ * kBP, 0.0f);
        float re[kN], im[kN];
        for (int p = 0; p < P_; ++p) {
            std::fill(re, re + kN, 0.0f); std::fill(im, im + kN, 0.0f);
            for (int i = 0; i < kBlock; ++i) { const size_t k = (size_t)p * kBlock + (size_t)i; if (k < taps.size()) re[i] = taps[k]; }
            fft(re, im, false);
            for (int k = 0; k < kBins; ++k) { hre_[(size_t)p * kBP + (size_t)k] = re[k]; him_[(size_t)p * kBP + (size_t)k] = im[k]; }
        }
        head_ = 0; fill_ = 0;
        std::fill(in_, in_ + kN, 0.0f);
        q_.assign(1024, 0.0f); rd_ = 0; wr_ = kBlock; cnt_ = kBlock;      // primed with kLatency zeros
    }
    bool active() const { return P_ > 0; }

    // Any n >= 0. in may equal out.
    void process(const float* in, float* out, int n) {
        if (P_ == 0) { if (in != out) std::memcpy(out, in, sizeof(float) * (size_t)n); return; }
        for (int i = 0; i < n; ++i) {
            in_[kBlock + fill_++] = in[i];
            if (fill_ == kBlock) { block(); fill_ = 0; }
        }
        for (int i = 0; i < n; ++i) { out[i] = q_[rd_]; rd_ = (rd_ + 1) & 1023; --cnt_; }
    }

private:
    void block() {
        float re[kN], im[kN];
        for (int i = 0; i < kN; ++i) { re[i] = in_[i]; im[i] = 0.0f; }
        fft(re, im, false);
        float* sr = &xre_[(size_t)head_ * kBP]; float* si = &xim_[(size_t)head_ * kBP];
        for (int k = 0; k < kBins; ++k) { sr[k] = re[k]; si[k] = im[k]; }
        v4i yr[kBP / 4] = {}, yi[kBP / 4] = {};
        for (int p = 0; p < P_; ++p) {
            const int slot = (head_ - p + P_) % P_;
            const v4i* xr = reinterpret_cast<const v4i*>(&xre_[(size_t)slot * kBP]); const v4i* xi = reinterpret_cast<const v4i*>(&xim_[(size_t)slot * kBP]);
            const v4i* hr = reinterpret_cast<const v4i*>(&hre_[(size_t)p * kBP]);    const v4i* hi = reinterpret_cast<const v4i*>(&him_[(size_t)p * kBP]);
            for (int q = 0; q < kBP / 4; ++q) { yr[q] += xr[q] * hr[q] - xi[q] * hi[q]; yi[q] += xr[q] * hi[q] + xi[q] * hr[q]; }
        }
        const float* Yr = reinterpret_cast<const float*>(yr); const float* Yi = reinterpret_cast<const float*>(yi);
        for (int k = 0; k < kBins; ++k) { re[k] = Yr[k]; im[k] = Yi[k]; }
        for (int k = kBins; k < kN; ++k) { re[k] = Yr[kN - k]; im[k] = -Yi[kN - k]; }   // real signal: conjugate-symmetric spectrum
        fft(re, im, true);
        for (int i = 0; i < kBlock; ++i) { q_[wr_] = re[kBlock + i]; wr_ = (wr_ + 1) & 1023; ++cnt_; }
        head_ = (head_ + 1) % P_;
        std::memmove(in_, in_ + kBlock, sizeof(float) * kBlock);
    }
    // In-place radix-2 FFT of size kN (inverse is scaled by 1/kN).
    void fft(float* re, float* im, bool inverse) const {
        for (int i = 0; i < kN; ++i) { const int j = rev_[i]; if (j > i) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); } }
        for (int len = 2; len <= kN; len <<= 1) {
            const int half = len / 2, step = kN / len;
            for (int i = 0; i < kN; i += len)
                for (int j = 0; j < half; ++j) {
                    const float wr = cos_[j * step], wi = inverse ? sin_[j * step] : -sin_[j * step];
                    const int a = i + j, b = a + half;
                    const float tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
                }
        }
        if (inverse) { const float g = 1.0f / kN; for (int i = 0; i < kN; ++i) { re[i] *= g; im[i] *= g; } }
    }
    void buildTables() {
        for (int i = 0; i < kN; ++i) { int r = 0; for (int b = 0, v = i; b < 7; ++b, v >>= 1) r = (r << 1) | (v & 1); rev_[i] = r; }
        for (int i = 0; i < kN / 2; ++i) { cos_[i] = (float)std::cos(2 * M_PI * i / kN); sin_[i] = (float)std::sin(2 * M_PI * i / kN); }
    }
    static_assert(kN == 128, "bit-reversal table is built for 7 bits");
    int P_ = 0, head_ = 0, fill_ = 0;
    int rd_ = 0, wr_ = 0, cnt_ = 0;
    float in_[kN] = {};
    int rev_[kN] = {}; float cos_[kN / 2] = {}, sin_[kN / 2] = {};
    std::vector<float> hre_, him_, xre_, xim_, q_;
};

} // namespace nam
