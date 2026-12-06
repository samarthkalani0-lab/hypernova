#include "nnue.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>

namespace sn::nnue {

const Network* net = nullptr;

namespace {

Network loaded;

#ifdef SN_NET
// Embeds the network file named by SN_NET (set from CMake) into the executable.
#ifdef _WIN32
#define SN_RODATA ".section .rdata,\"dr\"\n"
#else
#define SN_RODATA ".section .rodata\n"
#endif
asm(SN_RODATA
    ".balign 64\n"
    ".global snEmbeddedNet\n"
    "snEmbeddedNet:\n"
    ".incbin \"" SN_NET "\"\n"
    ".global snEmbeddedNetEnd\n"
    "snEmbeddedNetEnd:\n"
    ".byte 0\n"
    ".text\n");
extern "C" const unsigned char snEmbeddedNet[], snEmbeddedNetEnd[];

struct LoadEmbedded {
  LoadEmbedded() { loadBuffer(snEmbeddedNet, size_t(snEmbeddedNetEnd - snEmbeddedNet)); }
};
const LoadEmbedded loadEmbedded;
#endif

template <typename T>
T readLE(const unsigned char*& p) {
  T v;
  std::memcpy(&v, p, sizeof v);
  p += sizeof v;
  return v;
}

}  // namespace

bool hasEmbedded() {
#ifdef SN_NET
  return true;
#else
  return false;
#endif
}

std::string loadBuffer(const unsigned char* data, size_t size) {
  if (size < 12 || std::memcmp(data, "SNNU", 4) != 0) return "not a Supernova network file";
  const unsigned char* p = data + 4;
  const unsigned char* end = data + size;
  const int version = readLE<int32_t>(p), n = readLE<int32_t>(p);
  if (version != 1 && version != 2) return "unsupported network version " + std::to_string(version);
  if (n <= 0 || n > MAX_HIDDEN || n % 16) return "unsupported hidden size " + std::to_string(n);
  Network nw;
  nw.hidden = n;
  if (version == 2) {
    if (end - p < 8 + 64 + 8) return "network file is truncated";
    nw.buckets = readLE<int32_t>(p);
    nw.mirror = readLE<int32_t>(p) != 0;
    std::memcpy(nw.bucket, p, 64);
    p += 64;
    nw.l2 = readLE<int32_t>(p);
    nw.l3 = readLE<int32_t>(p);
    if (nw.buckets < 1 || nw.buckets > 64) return "unsupported bucket count " + std::to_string(nw.buckets);
    for (int b : nw.bucket)
      if (b >= nw.buckets) return "bucket index out of range";
    if (nw.l2 < 0 || nw.l2 > 256 || nw.l3 < 0 || nw.l3 > 256 || (nw.l3 && !nw.l2)) return "unsupported layer sizes";
  }
  const int l2 = nw.l2, l3 = nw.l3, outIn = l3 ? l3 : l2;
  size_t expected = size_t(p - data) + (size_t(nw.buckets) * 768 * n + n) * 2;
  expected += l2 ? size_t(l2) * 2 * n * 2 + size_t(l2) * 4 + (size_t(l3) * l2 + l3) * 4 + size_t(outIn + 1) * 4
                 : size_t(2 * n) * 2 + 4;
  if (size < expected) return "network file is truncated";
  nw.ftWeights.resize(size_t(nw.buckets) * 768 * n);
  nw.ftBias.resize(n);
  for (auto& w : nw.ftWeights) w = readLE<int16_t>(p);
  for (auto& w : nw.ftBias) w = readLE<int16_t>(p);
  if (!l2) {
    nw.outWeights.resize(2 * size_t(n));
    for (auto& w : nw.outWeights) w = readLE<int16_t>(p);
    nw.outBias = readLE<int32_t>(p);
  } else {
    nw.l1Weights.resize(size_t(l2) * 2 * n);
    nw.l1Bias.resize(l2);
    nw.l2Weights.resize(size_t(l3) * l2);
    nw.l2Bias.resize(l3);
    nw.fOutWeights.resize(outIn);
    for (auto& w : nw.l1Weights) w = readLE<int16_t>(p);
    for (auto* v : {&nw.l1Bias, &nw.l2Weights, &nw.l2Bias, &nw.fOutWeights})
      for (auto& w : *v) w = readLE<float>(p);
    nw.fOutBias = readLE<float>(p);
  }
  loaded = std::move(nw);
  net = &loaded;
  return "";
}

std::string loadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return "cannot open " + path;
  const std::vector<unsigned char> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return loadBuffer(data.data(), data.size());
}

void refreshSide(Accumulator& acc, int perspective, const int8_t* board88, int king64) {
  const int n = net->hidden;
  int16_t* a = acc.v[perspective];
  std::copy(net->ftBias.begin(), net->ftBias.end(), a);
  for (int sq = 0; sq < 64; sq++) {
    const int piece = board88[(sq >> 3) * 16 + (sq & 7)];
    if (!piece) continue;
    const int16_t* w = net->ftWeights.data() + size_t(featureIndex(perspective, piece, sq, king64)) * n;
    for (int i = 0; i < n; i++) a[i] = int16_t(a[i] + w[i]);
  }
}

void refresh(Accumulator& acc, const int8_t* board88, const int* kings64) {
  for (int p = 0; p < 2; p++) refreshSide(acc, p, board88, kings64[p]);
}

void copy(Accumulator& dst, const Accumulator& src) {
  const size_t bytes = size_t(net->hidden) * sizeof(int16_t);
  std::memcpy(dst.v[0], src.v[0], bytes);
  std::memcpy(dst.v[1], src.v[1], bytes);
}

void update(Accumulator& acc, int piece, int sq64, int sign, const int* kings64) {
  const int n = net->hidden;
  for (int p = 0; p < 2; p++) {
    const int16_t* w = net->ftWeights.data() + size_t(featureIndex(p, piece, sq64, kings64[p])) * n;
    int16_t* a = acc.v[p];
    if (sign > 0)
      for (int i = 0; i < n; i++) a[i] = int16_t(a[i] + w[i]);
    else
      for (int i = 0; i < n; i++) a[i] = int16_t(a[i] - w[i]);
  }
}

int evaluate(const Accumulator& acc, bool whiteToMove) {
  const int n = net->hidden;
  const int16_t* us = acc.v[whiteToMove ? 0 : 1];
  const int16_t* them = acc.v[whiteToMove ? 1 : 0];
  if (!net->l2) {
    const int16_t* w = net->outWeights.data();
    int32_t sum = 0;
    for (int i = 0; i < n; i++) sum += std::clamp<int32_t>(us[i], 0, QA) * w[i];
    for (int i = 0; i < n; i++) sum += std::clamp<int32_t>(them[i], 0, QA) * w[n + i];
    return int((int64_t(sum) + net->outBias) * SCALE / (QA * QB));
  }
  // Hidden layers: the first in integers (like the output above), the small ones after it in float.
  float h1[256], h2[256];
  for (int j = 0; j < net->l2; j++) {
    const int16_t* w = net->l1Weights.data() + size_t(j) * 2 * n;
    int32_t sum = 0;
    for (int i = 0; i < n; i++) sum += std::clamp<int32_t>(us[i], 0, QA) * w[i];
    for (int i = 0; i < n; i++) sum += std::clamp<int32_t>(them[i], 0, QA) * w[n + i];
    h1[j] = std::clamp(float(sum) / (QA * QB) + net->l1Bias[j], 0.0f, 1.0f);
  }
  const float* in = h1;
  int inSize = net->l2;
  if (net->l3) {
    for (int j = 0; j < net->l3; j++) {
      float s = net->l2Bias[j];
      for (int i = 0; i < net->l2; i++) s += net->l2Weights[size_t(j) * net->l2 + i] * h1[i];
      h2[j] = std::clamp(s, 0.0f, 1.0f);
    }
    in = h2;
    inSize = net->l3;
  }
  float out = net->fOutBias;
  for (int i = 0; i < inSize; i++) out += net->fOutWeights[i] * in[i];
  return int(out * SCALE);
}

}  // namespace sn::nnue
