#pragma once
#include <cstdint>
#include <string>
#include <vector>

// NNUE evaluation, the formats written by train/train.py (little-endian):
//   version 1 (768 -> N x 2 -> 1):
//     char[4] "SNNU", int32 1, int32 N
//     int16 ft_weights[768][N] (x255), int16 ft_bias[N] (x255), int16 out_weights[2N] (x64), int32 out_bias (x255*64)
//   version 2 (king buckets, optional hidden layers: B*768 -> N x 2 [-> L2 [-> L3]] -> 1):
//     char[4] "SNNU", int32 2, int32 N, int32 B, int32 mirror, uint8 bucket[64], int32 L2, int32 L3
//     int16 ft_weights[B*768][N] (x255), int16 ft_bias[N] (x255), then
//     L2 == 0: int16 out_weights[2N] (x64), int32 out_bias (x255*64)     (as version 1)
//     L2 > 0:  int16 l1_weights[L2][2N] (x64), float l1_bias[L2],
//              L3 > 0: float l2_weights[L3][L2], float l2_bias[L3],
//              float out_weights[L3 or L2], float out_bias;   hidden layers use clipped ReLU [0, 1]
// Feature index from a perspective: bucket(own king) * 768 + own/enemy (0/1) * 384 + piece type (0-5) * 64 + square,
// squares flipped vertically (sq ^ 56) for Black's perspective, and horizontally (sq ^ 7) when mirror is set and
// that perspective's king is on files e-h. bucket[] is indexed by the king square after the vertical flip.
namespace sn::nnue {

constexpr int QA = 255, QB = 64, SCALE = 400, MAX_HIDDEN = 1024;

struct Network {
  int hidden = 0, buckets = 1, l2 = 0, l3 = 0;
  bool mirror = false;
  uint8_t bucket[64] = {};
  std::vector<int16_t> ftWeights, ftBias, outWeights, l1Weights;
  int32_t outBias = 0;
  std::vector<float> l1Bias, l2Weights, l2Bias, fOutWeights;
  float fOutBias = 0;
};

// The active network, or nullptr to use the handcrafted evaluation.
extern const Network* net;

// Loads a network from a file or a memory buffer; returns an error message, or "" on success.
std::string loadFile(const std::string& path);
std::string loadBuffer(const unsigned char* data, size_t size);
// True when built with SN_NET: that network is compiled into the executable and loaded at startup.
bool hasEmbedded();

struct Accumulator {
  alignas(64) int16_t v[2][MAX_HIDDEN];  // [white perspective, black perspective]
};

// Bucket and mirroring for a perspective's king square: features change only when this changes.
inline int kingKey(int perspective, int king64) {
  const int k = perspective ? king64 ^ 56 : king64;
  return net->bucket[k] * 2 + (net->mirror && (k & 7) >= 4);
}

inline int featureIndex(int perspective, int piece, int sq64, int king64) {  // piece: +-1..6, perspective: 0 white, 1 black
  const int own = (piece > 0) == (perspective == 0) ? 0 : 1;
  const int type = (piece > 0 ? piece : -piece) - 1;
  const int key = kingKey(perspective, king64);
  const int s = (perspective ? sq64 ^ 56 : sq64) ^ (key & 1 ? 7 : 0);
  return (key >> 1) * 768 + own * 384 + type * 64 + s;
}

// kings64: {white king, black king} as 0-63 squares.
void refresh(Accumulator& acc, const int8_t* board88, const int* kings64);
void refreshSide(Accumulator& acc, int perspective, const int8_t* board88, int king64);
void copy(Accumulator& dst, const Accumulator& src);  // only the network's hidden size
void update(Accumulator& acc, int piece, int sq64, int sign, const int* kings64);
int evaluate(const Accumulator& acc, bool whiteToMove);  // centipawns, side to move's view

}  // namespace sn::nnue
