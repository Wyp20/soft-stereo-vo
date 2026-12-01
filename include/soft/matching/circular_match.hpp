#pragma once

#include "soft/common/types.hpp"
#include <opencv2/core.hpp>
#include <vector>

namespace soft::matching {

struct MatchParams {
  int bin_size{50};
  int radius_px{50};
  double stereo_y_tol{2.0};
  double pattern_l1_tol{5000.0};
  int ncc_window{25};
  double ncc_tol{0.90};
};

/// One circular match: Left_t0, Right_t0, Right_t1, Left_t1.
struct QuadMatch {
  SoftPoint left_t0;
  SoftPoint right_t0;
  SoftPoint right_t1;
  SoftPoint left_t1;
};

/// Circular stereo+temporal matching (SOFT). Stub until implemented.
std::vector<QuadMatch> CircularMatch(const SoftPointBank& left_t0,
                                     const SoftPointBank& right_t0,
                                     const SoftPointBank& right_t1,
                                     const SoftPointBank& left_t1,
                                     const MatchParams& params,
                                     const cv::Mat& img_left_t0,
                                     const cv::Mat& img_right_t0,
                                     const cv::Mat& img_right_t1,
                                     const cv::Mat& img_left_t1);

}  // namespace soft::matching
