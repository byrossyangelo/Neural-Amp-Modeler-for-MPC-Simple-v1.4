#include "../nam_ir.h"
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
static std::string slurp(const char* p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }
int main() {
    int bad = 0;
    for (const char* name : { "b_delta3_44k", "c_cab_48k_24bit", "d_cab_float_44k", "e_stereo_96k", "f_bad" }) {
        const std::string d = slurp((std::string("/tmp/pt/ir_models/") + name + ".wav").c_str());
        std::vector<float> raw; double sr = 0; std::string err;
        if (!nam::readWav((const unsigned char*)d.data(), d.size(), raw, sr, err)) { std::printf("%-18s rejected: %s\n", name, err.c_str()); if (std::string(name) != "f_bad") ++bad; continue; }
        const auto h = nam::prepareIr(raw, sr, 44100.0);
        std::printf("%-18s %6zu frames @%6.0f Hz -> %4zu taps @44.1k", name, raw.size(), sr, h.size());
        // convolver vs plain double loop, random block sizes
        nam::Fir fir; fir.init(h);
        std::mt19937 g(5); std::normal_distribution<float> nd(0, 0.3f);
        const int N = 5000; std::vector<float> x(N), y(N);
        for (auto& v : x) v = nd(g);
        for (int s = 0; s < N;) { const int m = std::min(N - s, 1 + (int)(g() % 256)); fir.process(&x[s], &y[s], m); s += m; }
        double mx = 0, pk = 0;
        for (int t = 0; t + nam::Fir::kLatency < N; ++t) { double a = 0; for (size_t k = 0; k < h.size() && (int)k <= t; ++k) a += (double)h[k] * x[t - k]; mx = std::max(mx, std::fabs(a - y[t + nam::Fir::kLatency])); pk = std::max(pk, std::fabs(a)); }
        // level check: mean |H| over 100 Hz..5 kHz should be ~1
        double acc = 0;
        for (int q = 0; q < 16; ++q) { const double f = 100.0 * std::pow(50.0, q / 15.0), w = 2 * M_PI * f / 44100.0; double re = 0, im = 0; for (size_t i = 0; i < h.size(); ++i) { re += h[i] * std::cos(w * i); im -= h[i] * std::sin(w * i); } acc += re * re + im * im; }
        std::printf("  | conv err %.1e (peak %.2f), band gain %.3f\n", mx, pk, std::sqrt(acc / 16));
        if (mx > 1e-4) ++bad;
    }
    return bad;
}
