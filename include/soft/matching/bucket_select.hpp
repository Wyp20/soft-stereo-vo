#pragma once

#include "soft/matching/circular_match.hpp"
#include <vector>

namespace soft::matching {

struct BucketParams {
  int bucket_size{50};
  int max_per_bucket{1};
  int age_cap{10};  // tracks older than this tie on age, then fall back to strength
};

/// Soft ECMR §III-B: class-interleaved bucket select with age preference.
std::vector<QuadMatch> BucketSelectMatches(const std::vector<QuadMatch>& matches, int img_w,
                                           int img_h, const BucketParams& params = {});

}  // namespace soft::matching
