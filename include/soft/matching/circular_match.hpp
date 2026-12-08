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
  int constrained_radius_px{30};  // temporal search radius around the motion prediction (pass 2)
};

/// One circular match: Left_t0, Right_t0, Right_t1, Left_t1.
struct QuadMatch {
  SoftPoint left_t0;
  SoftPoint right_t0;
  SoftPoint right_t1;
  SoftPoint left_t1;
};

/// Circular stereo+temporal matching (SOFT): L0→R0→R1→L1 + NCC.
std::vector<QuadMatch> CircularMatch(const SoftPointBank& left_t0,
                                     const SoftPointBank& right_t0,
                                     const SoftPointBank& right_t1,
                                     const SoftPointBank& left_t1,
                                     const MatchParams& params,
                                     const cv::Mat& img_left_t0,
                                     const cv::Mat& img_right_t0,
                                     const cv::Mat& img_right_t1,
                                     const cv::Mat& img_left_t1);

/// Soft ECMR two-pass second stage: temporal search around the pass-1 motion prediction.
std::vector<QuadMatch> CircularMatchConstrained(const SoftPointBank& left_t0,
                                                const SoftPointBank& right_t0,
                                                const SoftPointBank& right_t1,
                                                const SoftPointBank& left_t1,
                                                const MatchParams& params,
                                                const cv::Mat& img_left_t0,
                                                const cv::Mat& img_right_t0,
                                                const cv::Mat& img_right_t1,
                                                const cv::Mat& img_left_t1,
                                                const cv::Mat& soft_delta_4x4,
                                                const cv::Mat& P_left,
                                                const cv::Mat& P_right);

}  // namespace soft::matching
