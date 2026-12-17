// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>

namespace tvm {
namespace tl {

// For a given order, direct each pair of interfering tiles from earlier to
// later. A tile can start at the largest end address of all its predecessors.
// This is the minimum span respecting that order, and the longest weighted
// path in the resulting DAG. Noninterfering tiles need not be ordered in UB.
class AscendUBPathSearch {
public:
  static constexpr int kMaxTiles = 64;
  using Values = std::array<int, kMaxTiles>;

  // Each size is a 32-byte multiple bounded by the UB budget. Even the
  // longest possible chain of 64 such sizes fits in a signed 32-bit integer.
  // The caller excludes fixed addresses. Return zero on budget exhaustion.
  template <typename Intervals>
  int Run(const Intervals &tiles, int limit, int steps, Values *offsets) {
    if (tiles.size() < 2 || tiles.size() > kMaxTiles)
      return 0;
    const int n = static_cast<int>(tiles.size());
    for (int i = 0; i < n; ++i) {
      bytes_[i] = static_cast<int>(tiles[i].size);
      neighbors_[i] = 0;
      for (int j = 0; j < n; ++j)
        if (tiles[i].Intersects(tiles[j]))
          neighbors_[i] |= uint64_t{1} << j;
    }

    // Fixed seed and raw engine values make the choices independent of the
    // standard library's shuffle implementation and the process RNG.
    std::mt19937 random(3101);
    Values order{}, past{}, future{}, choices{};
    std::iota(order.begin(), order.end(), 0);
    int previous = -1;
    for (int step = 0; step < steps; ++step) {
      if (step % 1024 == 0)
        for (int i = 1; i < n; ++i)
          std::swap(order[i], order[random() % (i + 1)]);
      int height = LongestPaths(order, n, &past, &future);
      if (height <= limit) {
        for (int i = 0; i < n; ++i)
          (*offsets)[i] = past[i] - bytes_[i];
        return step + 1;
      }

      // Usually pick a critical vertex. Occasionally try a different vertex
      // or accept a worsening move to escape a locally optimal order.
      int count = 0;
      for (int i = 0; i < n; ++i) {
        int x = order[i];
        if (x != previous && past[x] + future[x] - bytes_[x] == height)
          choices[count++] = i;
      }
      int old = count && random() % 8 ? choices[random() % count] : random() % n;
      int x = order[old];
      previous = x;
      std::move(order.begin() + old + 1, order.begin() + n, order.begin() + old);

      // Removing x leaves paths of length at most 'base'. A new path through
      // x consists of a prefix, x and a suffix. Two linear scans evaluate
      // every possible insertion slot after a single quadratic recomputation.
      int base = LongestPaths(order, n - 1, &past, &future);
      Values left{}, right{};
      for (int i = 0; i < n - 1; ++i) {
        int j = n - 2 - i;
        left[i + 1] = std::max(left[i], NeighborValue(x, order[i], past));
        right[j] = std::max(right[j + 1], NeighborValue(x, order[j], future));
      }
      int best = std::numeric_limits<int>::max();
      count = 0;
      for (int i = 0; i < n; ++i) {
        if (i == old)
          continue;
        int cost = std::max(base, left[i] + bytes_[x] + right[i]);
        if (cost < best) {
          best = cost;
          count = 0;
        }
        if (cost == best)
          choices[count++] = i;
      }
      int pos = best <= height || random() % 30 == 0 ? choices[random() % count] : old;
      std::move_backward(order.begin() + pos, order.begin() + n - 1, order.begin() + n);
      order[pos] = x;
    }
    return 0;
  }

private:
  int NeighborValue(int x, int y, const Values &values) const {
    return static_cast<int>((neighbors_[x] >> y) & 1) * values[y];
  }

  int LongestPaths(const Values &order, int n, Values *past, Values *future) const {
    int height = 0;
    for (int i = 0; i < n; ++i) {
      int x = order[i], y = order[n - 1 - i];
      int left = 0, right = 0;
      for (int j = 0; j < i; ++j) {
        left = std::max(left, NeighborValue(x, order[j], *past));
        right = std::max(right, NeighborValue(y, order[n - 1 - j], *future));
      }
      (*past)[x] = left + bytes_[x];
      (*future)[y] = right + bytes_[y];
      height = std::max(height, (*past)[x]);
    }
    return height;
  }

  Values bytes_{};
  std::array<uint64_t, kMaxTiles> neighbors_{};
};

} // namespace tl
} // namespace tvm
