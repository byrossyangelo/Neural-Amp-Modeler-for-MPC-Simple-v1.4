#include "../nam_plugin.cpp"
#include <cstdio>
#include <random>
using namespace mpcs::fx;
int main() {
    g_namPluginPath = "/tmp/pt/NeuralAmpModeler.clap";
    const EffectDef& d = mpcs_effect_nam();
    for (float gateDb : { -100.0f, -75.0f, -55.0f, -40.0f, -20.0f }) {
        auto dsp = d.make(); dsp->prepare(44100.0f);
        std::vector<float> p; for (auto& q : d.params) p.push_back(q.def);
        p[0] = 1; p[3] = gateDb; Ctx c; c.sr = 44100; dsp->set(p.data(), c);
        const int B = 128, N = 44100 * 3 / B * B;
        std::vector<float> x(N); std::mt19937 g(1); std::normal_distribution<float> nd(0, 1);
        for (int i = 0; i < N; ++i) {
            const float t = i / 44100.0f;
            float note = t < 1.0f ? 0.3f * std::sin(2 * M_PI * 220 * t) * std::exp(-t * 2) : 0.0f;
            x[i] = note + 0.001f * nd(g);                     // noise floor -60 dBFS rms
        }
        std::vector<float> L = x, R = x;
        for (int s = 0; s + B <= N; s += B) { std::this_thread::sleep_for(std::chrono::microseconds(300)); dsp->process(&L[s], &R[s], B, c); }
        auto rms = [&](int a, int b) { double e = 0; for (int i = a; i < b; ++i) e += (double)L[i] * L[i]; return 10 * std::log10(e / (b - a) + 1e-20); };
        std::printf("gate %6.0f dB: note-section %.1f dB, noise-only tail (2.0-3.0 s) %.1f dB\n", gateDb, rms(5000, 30000), rms(88200, N));
    }
}
