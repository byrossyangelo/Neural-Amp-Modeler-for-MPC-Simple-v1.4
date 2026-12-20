// Neural Amp Modeler for MPC Simple.
//
// Signal path (mono inside, dual-mono out):
//   (L+R)/2 -> INPUT -> noise GATE -> resample to the model's rate -> .nam model
//   -> resample back -> CAB (impulse response) -> OUTPUT (+ optional loudness LEVEL)
//   -> BASS / MID / TREBLE
// RATE = Fast skips both resamplers and runs the model at the host rate (cheaper, tone shifts slightly).
//
// Amp heads live in a `nam_models` folder beside the .clap
// (MPC-Simple/Plugins/nam_models/*.nam), cabinet impulse responses in `ir_models`
// (MPC-Simple/Plugins/ir_models/*.wav). MODEL and CAB pick from the files found
// at startup, sorted by name (CAB also has Off). Loading and parsing happen on a
// worker thread; the audio thread only swaps in a finished model. Until a
// model is ready (or if there is none) the effect passes audio through.
#include "dsp.h"
#include "nam_core.h"
#include "nam_ir.h"
#include "nam_resampler.h"
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

extern std::string g_namPluginPath;         // set by nam_entry.cpp from clap_entry.init()

namespace mpcs::fx {
namespace {

namespace fs = std::filesystem;

struct ModelFile { std::string path, label; };

std::string lower(std::string s) { for (auto& c : s) c = (char)std::tolower((unsigned char)c); return s; }

std::vector<ModelFile> scanFiles(const char* folder, const char* homeFolder, const char* ext) {
    std::vector<fs::path> dirs;
    std::error_code ec;
    if (!g_namPluginPath.empty()) {
        const fs::path base = fs::path(g_namPluginPath).parent_path();
        dirs.push_back(base / folder);
    }
    if (const char* home = std::getenv("HOME")) dirs.push_back(fs::path(home) / homeFolder);
    std::vector<ModelFile> out;
    for (const auto& d : dirs) {
        if (!fs::is_directory(d, ec)) continue;
        for (fs::recursive_directory_iterator it(d, fs::directory_options::skip_permission_denied, ec), end; it != end && !ec; it.increment(ec)) {
            const std::string leaf = it->path().filename().string();
            if (!leaf.empty() && leaf[0] == '.') {          // hidden: ._copy.nam (macOS), .Trashes, .Spotlight-V100 ...
                if (it->is_directory(ec)) it.disable_recursion_pending();
                continue;
            }
            if (!it->is_regular_file(ec)) continue;
            if (lower(it->path().extension().string()) != ext) continue;
            out.push_back({ it->path().string(), it->path().stem().string() });
            if (out.size() >= 256) break;
        }
        if (!out.empty()) break;            // the first folder that has models wins
    }
    std::sort(out.begin(), out.end(), [](const ModelFile& a, const ModelFile& b) { return lower(a.label) < lower(b.label); });
    return out;
}
const std::vector<ModelFile>& models() { static const std::vector<ModelFile> v = scanFiles("nam_models", "NAM", ".nam"); return v; }
const std::vector<ModelFile>& irs() { static const std::vector<ModelFile> v = scanFiles("ir_models", "IR", ".wav"); return v; }

std::string clip(const std::string& s, size_t n) { return s.size() <= n ? s : s.substr(0, n - 1) + "~"; }

// Everything the audio thread needs for one model, built whole on the worker thread.
struct Bundle {
    std::unique_ptr<nam::Net> net;
    nam::Resampler up, down;
    bool resample = false;
    float loudnessDb = NAN;
    std::vector<float> upBuf, mdlBuf, dnBuf, fifo;
    size_t fRd = 0, fWr = 0, fCnt = 0;
    static constexpr int kChunk = 256;      // host frames per inner step

    void fpush(const float* x, int n) {
        for (int i = 0; i < n; ++i) { if (fCnt == fifo.size()) break; fifo[fWr] = x[i]; fWr = (fWr + 1) % fifo.size(); ++fCnt; }
    }
    float fpop() { if (!fCnt) return 0.0f; const float v = fifo[fRd]; fRd = (fRd + 1) % fifo.size(); --fCnt; return v; }
};

struct IrBundle { nam::Fir fir; };            // fir.active() == false means "Off"

} // namespace

class NamAmp : public Dsp {
public:
    ~NamAmp() override {
        quit = true;
        if (th.joinable()) th.join();
        delete ready.exchange(nullptr);
        delete trash.exchange(nullptr);
        delete pendingOld;
        delete cur;
        delete readyIr.exchange(nullptr);
        delete trashIr.exchange(nullptr);
        delete pendingOldIr;
        delete curIr;
    }
    void prepare(float sr) override {
        hostSr = sr;
        serial.fetch_add(1);                // sample rate may have changed: rebuild the resamplers
        if (!th.joinable()) th = std::thread([this] { loaderMain(); });
        eqBass.reset(); eqMid.reset(); eqTreble.reset();
        gatePow = 0; gateG = 0; gateOpen = false; gateHold = 0; fade = 0;
    }
    double tail() const override { return 0.3; }

    void set(const float* p, const Ctx& c) override {
        const int idx = (int)std::lround(p[0]);
        if (idx != lastIdx) { lastIdx = idx; want.store(idx); }
        inG = dbToLin(p[1]); outG = dbToLin(p[2]);
        gateOn = p[3] > -99.5f;
        gateThr = dbToLin(p[3]); gateThr2 = gateThr * gateThr;
        normOn = p[7] >= 0.5f;
        fast.store(p[9] >= 0.5f);
        const int ir = (int)std::lround(p[8]);
        if (ir != lastIr) { lastIr = ir; wantIr.store(ir); }
        const float sr = c.sr;
        gAtk = onePoleCoef(1.5f, sr); gRel = onePoleCoef(50.0f, sr);
        gPow = onePoleCoef(8.0f, sr); holdN = (int)(0.04f * sr);
        eqOn[0] = std::fabs(p[4]) > 0.05f; eqOn[1] = std::fabs(p[5]) > 0.05f; eqOn[2] = std::fabs(p[6]) > 0.05f;
        eqBass.set(Biquad::LowShelf, 150.0f, 0.707f, p[4], sr);
        eqMid.set(Biquad::Peak, 500.0f, 0.7f, p[5], sr);
        eqTreble.set(Biquad::HighShelf, 2500.0f, 0.707f, p[6], sr);
    }

    void process(float* L, float* R, int n, const Ctx&) override {
        const auto t0 = std::chrono::steady_clock::now();
        adopt();
        adoptIr();
        if (!cur) return;                   // no model yet: audio passes through untouched
        for (int done = 0; done < n;) {
            const int m = std::min(n - done, Bundle::kChunk);
            chunk(L + done, R + done, m);
            done += m;
        }
        const float dt = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count();
        const float frac = dt / (std::max(n, 1) / hostSr);
        loadSmooth = 0.9f * loadSmooth + 0.1f * frac;
        cpu = loadSmooth;
    }

    bool hasView() const override { return true; }
    void draw(View& v) override {
        // Rows are laid out in the same order the jog wheel walks them (see `cursor` below).
        std::string st, irs_; { std::lock_guard<std::mutex> g(mu); st = status; irs_ = irStatus; }
        char b[40]; std::snprintf(b, sizeof b, "CPU %d%%", (int)std::lround(std::min(1.0f, (float)cpu) * 100));
        std::string right = st == "Ready" ? (irs_.empty() ? std::string(b) : irs_) : st;
        v.title("Neural Amp Modeler", clip(right, 30));
        v.row(0, 27, 320, 26, 0);                      // MODEL
        v.row(0, 53, 320, 26, 8);                      // CAB
        static const int order[6] = { 1, 2, 3, 4, 5, 6 };   // INPUT OUTPUT GATE / BASS MID TREBLE
        for (int i = 0; i < 6; ++i) v.row((i % 3) * 107.0f, 79.0f + (i / 3) * 26.0f, 106, 26, order[i]);
        v.row(0, 131, 160, 26, 7);                     // LEVEL
        v.row(160, 131, 160, 26, 9);                   // RATE
    }

private:
    // ---- worker thread ----
    void setStatus(const std::string& s) { std::lock_guard<std::mutex> g(mu); status = s; }

    void loaderMain() {
        int lastI = -1, lastSer = -1, lastIr_ = -1, lastIrSer = -1; bool lastFast = false;
        while (!quit.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            delete trash.exchange(nullptr);
            delete trashIr.exchange(nullptr);
            const int s = serial.load();
            const int i = want.load();
            const bool f = fast.load();
            if (i >= 0 && !(i == lastI && s == lastSer && f == lastFast)) { lastI = i; lastSer = s; lastFast = f; loadOne(i); }
            const int r = wantIr.load();
            if (r >= 0 && !(r == lastIr_ && s == lastIrSer)) { lastIr_ = r; lastIrSer = s; loadIr(r); }
        }
    }
    void loadOne(int idx) {
        const auto& list = models();
        if (list.empty()) { setStatus("No models in nam_models"); return; }
        if (idx < 0 || idx >= (int)list.size()) { setStatus("Model missing"); return; }
        setStatus("Loading...");
        std::ifstream f(list[(size_t)idx].path, std::ios::binary | std::ios::ate);
        if (!f) { setStatus("Can't open file"); return; }
        const std::streamoff sz = f.tellg();
        if (sz <= 0 || sz > (64 << 20)) { setStatus("Bad file size"); return; }
        std::string data((size_t)sz, '\0');
        f.seekg(0); f.read(data.data(), sz);
        std::string err;
        auto net = nam::loadModel(data.data(), data.size(), err);
        if (quit.load()) return;
        if (!net) { setStatus(err); return; }

        auto b = std::make_unique<Bundle>();
        const double host = hostSr.load();
        b->loudnessDb = net->loudness;
        // Fast: run the model at the host rate as is (no resampling, no added delay; the tone shifts a little).
        b->resample = !fast.load() && std::fabs(net->sampleRate - host) > 0.5;
        int upCap = Bundle::kChunk, dnCap = Bundle::kChunk + 8;
        if (b->resample) {
            b->up.init(host, net->sampleRate, Bundle::kChunk);
            upCap = b->up.maxOutFor(Bundle::kChunk);
            b->down.init(net->sampleRate, host, upCap);
            dnCap = b->down.maxOutFor(upCap);
            const double d = nam::Resampler::kHalf + nam::Resampler::kHalf * host / net->sampleRate;   // latency in host samples
            b->fifo.assign(4096, 0.0f);
            const int prime = (int)std::ceil(d) + 4;                    // zeros that cover the resamplers' delay, so the FIFO never runs dry
            b->fWr = (size_t)prime; b->fCnt = (size_t)prime; b->fRd = 0;
        }
        b->upBuf.assign((size_t)upCap + 8, 0.0f);
        b->mdlBuf.assign((size_t)upCap + 8, 0.0f);
        b->dnBuf.assign((size_t)dnCap + 8, 0.0f);
        b->net = std::move(net);
        delete ready.exchange(b.release());
        setStatus("Ready");
    }

    void setIrStatus(const std::string& t) { std::lock_guard<std::mutex> g(mu); irStatus = t; }
    void loadIr(int idx) {                           // idx 0 = Off, i + 1 = irs()[i]
        auto b = std::make_unique<IrBundle>();
        const auto& list = irs();
        if (idx > 0) {
            if ((size_t)idx > list.size()) { setIrStatus("IR missing"); return; }
            std::ifstream f(list[(size_t)idx - 1].path, std::ios::binary | std::ios::ate);
            if (!f) { setIrStatus("IR: can't open file"); return; }
            const std::streamoff sz = f.tellg();
            if (sz <= 0 || sz > (64 << 20)) { setIrStatus("IR: bad file size"); return; }
            std::vector<unsigned char> data((size_t)sz); f.seekg(0); f.read((char*)data.data(), sz);
            std::vector<float> raw; double sr = 0; std::string err;
            if (!nam::readWav(data.data(), data.size(), raw, sr, err)) { setIrStatus("IR: " + err); return; }
            const auto taps = nam::prepareIr(std::move(raw), sr, hostSr.load());
            if (taps.empty()) { setIrStatus("IR: silent file"); return; }
            b->fir.init(taps);
        }
        if (quit.load()) return;
        delete readyIr.exchange(b.release());
        setIrStatus("");
    }

    // ---- audio thread ----
    void adoptIr() {
        if (pendingOldIr && !trashIr.load()) { IrBundle* e = nullptr; if (trashIr.compare_exchange_strong(e, pendingOldIr)) pendingOldIr = nullptr; }
        if (pendingOldIr) return;
        IrBundle* n = readyIr.exchange(nullptr);
        if (!n) return;
        pendingOldIr = curIr; curIr = n;
        if (pendingOldIr) { IrBundle* e = nullptr; if (trashIr.compare_exchange_strong(e, pendingOldIr)) pendingOldIr = nullptr; }
    }
    void adopt() {
        if (pendingOld && !trash.load()) {          // hand a retired model back for deletion
            Bundle* e = nullptr;
            if (trash.compare_exchange_strong(e, pendingOld)) pendingOld = nullptr;
        }
        if (pendingOld) return;                     // (worker still busy: pick up the next one later)
        Bundle* n = ready.exchange(nullptr);
        if (!n) return;
        pendingOld = cur; cur = n; fade = 0;
        if (pendingOld) { Bundle* e = nullptr; if (trash.compare_exchange_strong(e, pendingOld)) pendingOld = nullptr; }
    }

    void chunk(float* L, float* R, int m) {
        Bundle& b = *cur;
        float* x = mono;
        for (int i = 0; i < m; ++i) {
            float s = 0.5f * (L[i] + R[i]) * inG;
            if (gateOn) {
                // Level = RMS over ~8 ms, so ordinary noise peaks don't hold the gate open;
                // a sample 12 dB over the threshold also opens it at once (note onsets).
                const float a = std::fabs(s);
                gatePow = gPow * gatePow + (1.0f - gPow) * s * s;
                const bool above = gatePow > gateThr2 || a > 4.0f * gateThr;
                if (!gateOpen) { if (above) { gateOpen = true; gateHold = holdN; } }
                else if (gatePow < 0.5f * gateThr2) { if (gateHold > 0) --gateHold; else gateOpen = false; }   // 3 dB hysteresis
                else gateHold = holdN;
                const float target = gateOpen ? 1.0f : 0.0f;
                gateG += (target - gateG) * (target > gateG ? 1.0f - gAtk : 1.0f - gRel);
                s *= gateG;
            }
            x[i] = s;
        }
        float* y = mono;                            // the model's answer, at host rate, lands here
        if (!b.resample) {
            b.net->process(x, outTmp, m);
            y = outTmp;
        } else {
            const int k = b.up.process(x, m, b.upBuf.data(), (int)b.upBuf.size());
            b.net->process(b.upBuf.data(), b.mdlBuf.data(), k);
            const int j = b.down.process(b.mdlBuf.data(), k, b.dnBuf.data(), (int)b.dnBuf.size());
            b.fpush(b.dnBuf.data(), j);
            for (int i = 0; i < m; ++i) outTmp[i] = b.fpop();
            y = outTmp;
        }
        if (curIr && curIr->fir.active()) curIr->fir.process(y, outTmp, m), y = outTmp;
        const float norm = normOn && std::isfinite(b.loudnessDb) ? dbToLin(-18.0f - b.loudnessDb) : 1.0f;
        const float g = outG * norm;
        const int fadeLen = (int)(0.005f * hostSr);
        for (int i = 0; i < m; ++i) {
            float s = y[i] * g;
            if (fade < fadeLen) s *= (float)fade++ / (float)fadeLen;
            if (eqOn[0]) s = eqBass.run(0, s);
            if (eqOn[1]) s = eqMid.run(0, s);
            if (eqOn[2]) s = eqTreble.run(0, s);
            if ((std::bit_cast<uint32_t>(s) & 0x7F800000u) == 0x7F800000u) s = 0.0f;   // NaN / Inf never reaches the output
            L[i] = R[i] = s;
        }
    }

    // worker <-> audio handoff
    std::thread th;
    std::atomic<bool> quit{false};
    std::atomic<int> want{-1}, serial{0};
    std::atomic<double> hostSr{44100.0};
    std::atomic<Bundle*> ready{nullptr}, trash{nullptr};
    std::atomic<int> wantIr{-1};
    std::atomic<bool> fast{false};
    std::atomic<IrBundle*> readyIr{nullptr}, trashIr{nullptr};
    std::mutex mu; std::string status = "No model", irStatus;     // (worker writes, page reads; never the audio thread)

    // audio-thread state
    Bundle* cur = nullptr; Bundle* pendingOld = nullptr;
    IrBundle* curIr = nullptr; IrBundle* pendingOldIr = nullptr;
    int lastIdx = -1, lastIr = -1;
    float inG = 1, outG = 1;
    bool normOn = false;
    bool gateOn = false, gateOpen = false;
    float gateThr = 0, gateThr2 = 0, gatePow = 0, gateG = 0, gAtk = 0, gRel = 0, gPow = 0;
    int gateHold = 0, holdN = 0, fade = 1 << 30;
    bool eqOn[3]{};
    Biquad eqBass, eqMid, eqTreble;
    float mono[Bundle::kChunk + 8]{}, outTmp[Bundle::kChunk + 8]{};
    float loadSmooth = 0;
    Live<float> cpu;
};

} // namespace mpcs::fx

MPCS_EFFECT(nam) {
    using namespace mpcs::fx;
    static const EffectDef d = [] {
        std::vector<std::string> names;
        for (const auto& m : models()) names.push_back(clip(m.label, 24));
        if (names.empty()) names.push_back("(no models)");
        std::vector<std::string> cabs = { "Off" };
        for (const auto& m : irs()) cabs.push_back(clip(m.label, 24));
        EffectDef e{ "nam.neuralampmodeler.mpc", "Neural Amp Modeler", "distortion", 100,
            { choice("MODEL", names, 0),
              db("INPUT", -24, 24, 0),
              db("OUTPUT", -24, 24, 0),
              withText(db("GATE", -100, -20, -100), [](float v) { if (v <= -99.5f) return std::string("OFF"); char b[24]; std::snprintf(b, sizeof b, "%d dB", (int)std::lround(v)); return std::string(b); }),
              db("BASS", -12, 12, 0),
              db("MID", -12, 12, 0),
              db("TREBLE", -12, 12, 0),
              choice("LEVEL", { "Off", "Normalize" }, 0),
              choice("CAB", cabs, 0),
              choice("RATE", { "Accurate", "Fast" }, 0) },
            dsp<NamAmp>() };
        // Knob pages: Q1-Q3 are the first three entries, SHIFT + Q1-Q3 the next three (-1 = empty slot).
        e.pages = { { "Amp & Cab", { 0, 8, 1, 3, -1, 2 } },    // Q1 MODEL, Q2 CAB, Q3 INPUT | SHIFT: Q1 GATE, Q3 OUTPUT
                    { "EQ", { 4, 5, 6 } },                      // Q1 BASS, Q2 MID, Q3 TREBLE
                    { "Normalize", { 7, 9 } } };                // Q1 LEVEL, Q2 RATE
        e.cursor = { 0, 8, 1, 2, 3, 4, 5, 6, 7, 9 };     // jog wheel order = top to bottom, left to right on the page
        return e;
    }();
    return d;
}
