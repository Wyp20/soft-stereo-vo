#pragma once

#include "soft/matching/circular_match.hpp"
#include <opencv2/core.hpp>

namespace soft::motion {

struct StereoCalib {
  cv::Mat P_left;   // 3x4
  cv::Mat P_right;  // 3x4
};

/// Estimate relative pose from circular matches (SOFT: 5-pt rot + stereo transl.).
/// Returns 4x4 T_{t0<-t1} in left-camera frame (identity on failure / stub).
cv::Mat EstimateDelta(const std::vector<matching::QuadMatch>& matches,
                      const StereoCalib& calib);

}  // namespace soft::motion
