// Optional offline witness finder for check_ub_misses.py. No compiler dependencies.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>

namespace {
constexpr int kMaxTiles = 64;
using Indices = std::array<int, kMaxTiles>;

struct Tile {
  int first;
  int last;
  int bytes;
  uint64_t neighbors = 0;
  int pressure = 0;
};

struct Slot {
  int begin;
  int end;
  int index;
};

using Tiles = std::array<Tile, kMaxTiles>;

// Return the position of the first tile that failed, or count on success.
int Place(const Tiles &tiles, int count, int limit, const Indices &order, Indices &offsets) {
  std::array<Slot, kMaxTiles> slots;
  for (int k = 0; k < count; ++k) {
    const int i = order[k];
    const Tile &tile = tiles[i];
    int pos = 0;
    for (int j = 0; j < k; ++j) {
      const auto &slot = slots[j];
      if (pos + tile.bytes <= slot.begin) break;
      if ((tile.neighbors >> slot.index) & 1u) pos = std::max(pos, slot.end);
    }
    if (pos + tile.bytes > limit) return k;
    int j = k;
    for (; j > 0 && slots[j - 1].begin > pos; --j) slots[j] = slots[j - 1];
    slots[j] = {pos, pos + tile.bytes, i};
    offsets[i] = pos;
  }
  return count;
}
}  // namespace

int main() {
  int count, limit, attempts;
  uint32_t seed;
  if (!(std::cin >> count >> limit >> attempts >> seed) || count < 1 || count > kMaxTiles ||
      limit <= 0 || limit > 196352 || attempts < 1 || attempts > (1 << 24))
    return 1;

  Tiles tiles{};
  for (int i = 0; i < count; ++i) {
    auto &t = tiles[i];
    if (!(std::cin >> t.first >> t.last >> t.bytes) || t.first > t.last ||
        t.bytes > limit || t.bytes <= 0 || t.bytes % 32)
      return 1;
  }
  for (int i = 0; i < count; ++i) {
    for (int j = 0; j < count; ++j) {
      if (tiles[j].first <= tiles[i].last && tiles[j].last >= tiles[i].first) {
        tiles[i].neighbors |= uint64_t{1} << j;
        tiles[i].pressure += tiles[j].bytes;
      }
    }
  }

  Indices order{}, offsets{};
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.begin() + count,
                   [&](int a, int b) { return tiles[a].pressure > tiles[b].pressure; });
  std::mt19937 rng(seed);
  for (int step = 0; step < attempts; ++step) {
    // Use the generator's raw integers for reproducibility across C++ implementations.
    if (step && step % 256 == 0) {
      for (int i = count - 1; i > 0; --i) std::swap(order[i], order[rng() % (i + 1)]);
    }
    int k = Place(tiles, count, limit, order, offsets);
    if (k == count) {
      std::cout << step + 1;
      for (int i = 0; i < count; ++i) std::cout << ' ' << offsets[i];
      std::cout << '\n';
      return 0;
    }
    // Every tile individually fits, so at least one tile precedes the failed one.
    int j = rng() % k;
    if (rng() & 1u) {
      std::swap(order[j], order[k]);
    } else {
      std::rotate(order.begin() + j, order.begin() + k, order.begin() + k + 1);
    }
  }
  std::cout << attempts << '\n';
}
