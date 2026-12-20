// Whole-plugin CPU cost at 44.1 kHz (resampling on), with and without a cab IR. CPU time, not wall time.
#include "../nam_plugin.cpp"
#include <cstdio>
#include <ctime>
using namespace mpcs::fx;
int main() {
    g_namPluginPath = "/tmp/pt3/NeuralAmpModeler.clap";
    const EffectDef& d = mpcs_effect_nam();
    for (size_t m = 0; m < d.params[0].choices.size(); ++m) for (int fastm = 0; fastm < 2; ++fastm) for (int cab = 0; cab < 2; ++cab) {
        auto dsp = d.make(); dsp->prepare(44100.0f);
        std::vector<float> p; for (auto& q : d.params) p.push_back(q.def);
        p[0] = (float)m; p[8] = (float)cab; p[9] = (float)fastm; Ctx c; c.sr = 44100; dsp->set(p.data(), c);
        const int B = 128, N = 44100 * 6 / B * B; std::vector<float> L(B), R(B);
        for (int i = 0; i < 200; ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); std::fill(L.begin(), L.end(), 0.0f); R = L; dsp->process(L.data(), R.data(), B, c); }   // wait for load
        std::clock_t t0 = std::clock();
        for (int s = 0; s < N; s += B) { for (int i = 0; i < B; ++i) L[i] = R[i] = 0.2f * std::sin(0.05f * (s + i)); dsp->process(L.data(), R.data(), B, c); }
        std::printf("%-12s rate %-8s cab %-3s : %.1f%% of a core\n", d.params[0].choices[m].c_str(), fastm ? "Fast" : "Accurate", cab ? "on" : "off", 100.0 * (double)(std::clock() - t0) / CLOCKS_PER_SEC / 6.0);
    }
}
