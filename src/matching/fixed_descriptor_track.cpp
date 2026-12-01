#include "soft/matching/fixed_descriptor_track.hpp"

#include <algorithm>
#include <cmath>

namespace soft::matching {
namespace {

void SuppressNear(SoftPointSet& pts, double x, double y, double r) {
  const double r2 = r * r;
  SoftPointSet kept;
  kept.reserve(pts.size());
  for (const SoftPoint& p : pts) {
    const double dx = p.x - x;
    const double dy = p.y - y;
    if (dx * dx + dy * dy > r2) kept.push_back(p);
  }
  pts.swap(kept);
}

void InjectTracked(SoftPointBank& bank, SoftPoint pt, double replace_r) {
  const size_t cls = static_cast<size_t>(pt.cls);
  if (cls >= bank.size()) return;
  SuppressNear(bank[cls], pt.x, pt.y, replace_r);
  bank[cls].push_back(std::move(pt));
}

}  // namespace

void PropagateFixedDescriptorTracks(const std::vector<QuadMatch>& matches,
                                    SoftPointBank& bank_left_t1,
                                    SoftPointBank& bank_right_t1,
                                    double replace_radius_px /*=3.0*/,
                                    bool track_right /*=false*/) {
  for (const QuadMatch& m : matches) {
    SoftPoint left = m.left_t1;
    // Keep the descriptor from the older occurrence (track start / prior hop).
    left.pattern = m.left_t0.pattern;
    left.age = m.left_t0.age + 1;
    left.cls = m.left_t0.cls;
    InjectTracked(bank_left_t1, std::move(left), replace_radius_px);

    if (!track_right) continue;
    SoftPoint right = m.right_t1;
    right.pattern = m.right_t0.pattern;
    right.age = m.right_t0.age + 1;
    right.cls = m.right_t0.cls;
    InjectTracked(bank_right_t1, std::move(right), replace_radius_px);
  }
}

void PreferOlderTracks(SoftPointBank& bank) {
  for (SoftPointSet& pts : bank) {
    std::stable_sort(pts.begin(), pts.end(), [](const SoftPoint& a, const SoftPoint& b) {
      if (a.age != b.age) return a.age > b.age;
      return a.strength > b.strength;
    });
  }
}

}  // namespace soft::matching
