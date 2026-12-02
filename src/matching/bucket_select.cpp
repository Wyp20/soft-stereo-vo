#include "soft/matching/bucket_select.hpp"

#include <algorithm>
#include <vector>

namespace soft::matching {
namespace {

bool PreferMatch(const QuadMatch& a, const QuadMatch& b, int age_cap) {
  // Track age lives on the t0 end (propagate increments it); left_t1 is a fresh detection.
  const int aa = std::min(a.left_t0.age, age_cap);
  const int ab = std::min(b.left_t0.age, age_cap);
  if (aa == ab) return a.left_t1.strength > b.left_t1.strength;
  return aa > ab;
}

void SortCell(std::vector<size_t>& idxs, const std::vector<QuadMatch>& matches, int age_cap) {
  std::stable_sort(idxs.begin(), idxs.end(), [&](size_t i, size_t j) {
    return PreferMatch(matches[i], matches[j], age_cap);
  });
}

}  // namespace

std::vector<QuadMatch> BucketSelectMatches(const std::vector<QuadMatch>& matches, int img_w,
                                           int img_h, const BucketParams& params) {
  if (matches.empty() || img_w <= 0 || img_h <= 0 || params.bucket_size <= 0 ||
      params.max_per_bucket <= 0) {
    return matches;
  }

  const int bs = params.bucket_size;
  const int nx = std::max(1, img_w / bs);
  const int ny = std::max(1, img_h / bs);
  const int start_x = (img_w % bs) / 2;
  const int start_y = (img_h % bs) / 2;

  using Grid = std::vector<std::vector<std::vector<size_t>>>;
  Grid grids(4, std::vector<std::vector<size_t>>(static_cast<size_t>(nx * ny)));

  for (size_t i = 0; i < matches.size(); ++i) {
    const SoftPoint& p = matches[i].left_t1;
    if (p.x < start_x || p.y < start_y || p.x >= start_x + nx * bs || p.y >= start_y + ny * bs) {
      continue;
    }
    const int bx = (static_cast<int>(p.x) - start_x) / bs;
    const int by = (static_cast<int>(p.y) - start_y) / bs;
    if (bx < 0 || by < 0 || bx >= nx || by >= ny) continue;
    const size_t cls = static_cast<size_t>(p.cls);
    if (cls >= 4) continue;
    grids[cls][static_cast<size_t>(by * nx + bx)].push_back(i);
  }

  for (int c = 0; c < 4; ++c) {
    for (auto& cell : grids[static_cast<size_t>(c)]) SortCell(cell, matches, params.age_cap);
  }

  std::vector<QuadMatch> out;
  out.reserve(static_cast<size_t>(nx * ny * params.max_per_bucket));
  for (int by = 0; by < ny; ++by) {
    for (int bx = 0; bx < nx; ++bx) {
      const size_t cell = static_cast<size_t>(by * nx + bx);
      int taken = 0;
      for (size_t round = 0; taken < params.max_per_bucket; ++round) {
        bool any = false;
        for (int c = 0; c < 4 && taken < params.max_per_bucket; ++c) {
          const auto& idxs = grids[static_cast<size_t>(c)][cell];
          if (round < idxs.size()) {
            out.push_back(matches[idxs[round]]);
            ++taken;
            any = true;
          }
        }
        if (!any) break;
      }
    }
  }
  return out;
}

}  // namespace soft::matching
