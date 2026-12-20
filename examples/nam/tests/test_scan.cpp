#include "../nam_plugin.cpp"
#include <cstdio>
int main() { g_namPluginPath = "/tmp/pt2/NeuralAmpModeler.clap"; const auto& d = mpcs_effect_nam();
  std::printf("MODEL: "); for (auto& c : d.params[0].choices) std::printf("[%s] ", c.c_str());
  std::printf("\nCAB:   "); for (auto& c : d.params[8].choices) std::printf("[%s] ", c.c_str()); std::printf("\n"); }
