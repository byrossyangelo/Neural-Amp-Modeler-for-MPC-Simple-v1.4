// End-to-end test of the plugin's Dsp (loader thread, 44.1k <-> 48k path, model swap), no CLAP host needed.
#include "../nam_plugin.cpp"
#include <cstdio>
using namespace mpcs::fx;
int main() {
    g_namPluginPath = "/tmp/pt/NeuralAmpModeler.clap";
    const EffectDef& d = mpcs_effect_nam();
    std::printf("params: %zu, models listed: %zu (", d.params.size(), d.params[0].choices.size());
    for (auto& c : d.params[0].choices) std::printf("%s ", c.c_str());
    std::printf(")\n");
    auto dsp = d.make(); dsp->prepare(44100.0f);
    std::vector<float> p; for (auto& q : d.params) p.push_back(q.def);
    p[0] = 1;                                           // b_identity (sorted after a_lstm)
    Ctx c; c.sr = 44100;
    dsp->set(p.data(), c);
    const int B = 128, N = (44100 * 2 / B) * B;
    std::vector<float> L(N), R(N), x(N);
    for (int i = 0; i < N; ++i) x[i] = 0.4f * std::sin(2 * M_PI * 1000.0 * i / 44100.0);
    L = x; R = x;
    // let the loader finish while feeding audio (dry until the model is ready)
    int firstWet = -1;
    for (int s = 0; s < N; s += B) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        dsp->process(&L[s], &R[s], B, c);
        if (firstWet < 0 && std::fabs(L[s + B - 1] - x[s + B - 1]) > 1e-4f) firstWet = s;
    }
    // measure delay + gain over the last second
    int bestLag = 0; double best = -1e9;
    for (int lag = 0; lag < 200; ++lag) { double a = 0; for (int i = N - 44100; i < N; ++i) a += (double)L[i] * x[i - lag]; if (a > best) { best = a; bestLag = lag; } }
    double e = 0, ex = 0; for (int i = N - 44100; i < N; ++i) { const double r = L[i] - x[i - bestLag]; e += r * r; ex += (double)x[i] * x[i]; }
    std::printf("model went live at sample %d; identity model: delay %d samples (%.2f ms), error vs delayed input %.1f dB, L==R: %s\n",
                firstWet, bestLag, 1000.0 * bestLag / 44100, 10 * std::log10(e / ex + 1e-20), L == R ? "yes" : "NO");
    // cabinet IRs: choices are Off + files sorted by name
    std::printf("CAB choices: "); for (auto& c : d.params[8].choices) std::printf("%s | ", c.c_str()); std::printf("\n");
    auto runSecond = [&](int irIdx, std::vector<float>& outv) {
        p[0] = 1; p[8] = (float)irIdx; dsp->set(p.data(), c);
        outv.assign(x.begin(), x.end());
        for (int s = 0; s + B <= (int)outv.size(); s += B) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); std::vector<float> r(outv.begin() + s, outv.begin() + s + B); dsp->process(&outv[s], r.data(), B, c); }
    };
    std::vector<float> o;
    runSecond(1, o);   // delta IR (unity): must still be the delayed identity
    { double e2 = 0, ex2 = 0; for (int i = N - 20000; i < N - 1000; ++i) { const double r = o[i] - x[i - bestLag - nam::Fir::kLatency]; e2 += r * r; ex2 += (double)x[i] * x[i]; }
      std::printf("delta IR: error vs delayed input %.1f dB\n", 10 * std::log10(e2 / ex2 + 1e-20)); }
    runSecond(2, o);   // 48k 24-bit cab
    { double e3 = 0, ex3 = 0; bool fin = true; for (int i = N - 20000; i < N - 1000; ++i) { if (!std::isfinite(o[i])) fin = false; e3 += (double)o[i] * o[i]; ex3 += (double)x[i] * x[i]; }
      std::printf("48k cab IR: finite=%d, output level %.1f dB vs input (cab filters the tone, should be near 0 +-6)\n", fin, 10 * std::log10(e3 / ex3)); }
    runSecond(5, o);   // broken file: must keep the previous IR running, not crash or go silent
    { double e4 = 0; for (int i = N - 20000; i < N - 1000; ++i) e4 += (double)o[i] * o[i]; std::printf("broken IR file: still sounding=%d\n", e4 > 1e-3); }
    p[8] = 0; dsp->set(p.data(), c);
    // RATE = Fast: the 48k identity model runs straight at 44.1k: no resampling delay, output == input
    { p[0] = 1; p[8] = 0; p[9] = 1; dsp->set(p.data(), c);
      std::vector<float> o2 = x; for (int s = 0; s + B <= (int)o2.size(); s += B) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); std::vector<float> r(o2.begin() + s, o2.begin() + s + B); dsp->process(&o2[s], r.data(), B, c); }
      double e5 = 0, ex5 = 0; for (int i = N - 20000; i < N - 1000; ++i) { const double r = o2[i] - x[i]; e5 += r * r; ex5 += (double)x[i] * x[i]; }
      std::printf("RATE Fast: identity model error vs undelayed input %.1f dB (0 samples of delay)\n", 10 * std::log10(e5 / ex5 + 1e-20));
      p[9] = 0; dsp->set(p.data(), c); std::this_thread::sleep_for(std::chrono::milliseconds(300)); }
    // swap to the LSTM live
    p[0] = 0; dsp->set(p.data(), c);
    bool finite = true; float mx = 0;
    for (int s = 0; s + B <= 44100; s += B) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::vector<float> a(x.begin() + s, x.begin() + s + B), b = a; dsp->process(a.data(), b.data(), B, c);
        for (float v : a) { if (!std::isfinite(v)) finite = false; mx = std::max(mx, std::fabs(v)); }
    }
    std::printf("swap to LSTM: output finite=%d, peak %.3f\n", finite, mx);
    // gate / EQ / bypass paths run
    p[3] = -50; p[4] = 6; p[5] = -4; p[6] = 3; p[7] = 1; dsp->set(p.data(), c);
    std::vector<float> a(x.begin(), x.begin() + B), b = a; dsp->process(a.data(), b.data(), B, c);
    std::printf("gate+EQ+normalize ran, first out %.4f\n", a[B - 1]);
    return 0;
}
