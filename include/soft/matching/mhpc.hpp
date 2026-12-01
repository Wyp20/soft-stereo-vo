#pragma once

#include "soft/matching/circular_match.hpp"
#include <opencv2/core.hpp>
#include <vector>

namespace soft::matching {

struct MhpcParams {
  double ground_y_frac{0.65};  ///< Apply only when feature y > frac * height.
  int patch{9};
  double ncc_tol{0.88};
  /// Simple ground foreshortening: scale patch rows by this toward the horizon.
  double y_compress{0.75};
};

/// Lightweight Soft2-inspired ground MHPC: re-check lower-image matches with a
/// vertically compressed patch (perspective proxy). Drops matches that fail warped NCC
/// on the L0–R0 link. Not full paper MHPC (no SOFT prior motion / multi-hypothesis plane).
void FilterGroundMatchesMhpc(std::vector<QuadMatch>& matches, const cv::Mat& img_left_t0,
                             const cv::Mat& img_right_t0, const MhpcParams& params = {});

}  // namespace soft::matching
