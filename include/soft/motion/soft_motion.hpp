#pragma once

#include "soft/matching/circular_match.hpp"
#include <opencv2/core.hpp>
#include <string>

namespace soft::motion {

struct StereoCalib {
  cv::Mat P_left;   // 3x4
  cv::Mat P_right;  // 3x4
};

enum class MotionMode {
  kSoft = 0,   ///< Essential init + stereo PnP (SOFT-like 3D–2D translation).
  kSoft2 = 1,  ///< Soft2-ish: epipolar LM + joint (s,R_right); optional temporal BA in driver.
};

MotionMode ParseMotionMode(const std::string& name);
const char* MotionModeName(MotionMode mode);

/// SOFT-like: 5-pt / essential rotation seed + stereo-triangulated PnP.
cv::Mat EstimateDeltaSoft(const std::vector<matching::QuadMatch>& matches,
                          const StereoCalib& calib);

/// Soft2-ish frame-to-frame motion (epipolar LM + joint scale/extrinsics). Temporal BA is
/// applied in soft_kitti when SOFT2_BA_WINDOW>=3 (N-pose window + skip edges). Still not
/// full TRO Soft2 (lite MHPC only; no kittical).
cv::Mat EstimateDeltaSoft2(const std::vector<matching::QuadMatch>& matches,
                           const StereoCalib& calib);

/// Dispatch by mode.
cv::Mat EstimateDelta(const std::vector<matching::QuadMatch>& matches, const StereoCalib& calib,
                      MotionMode mode = MotionMode::kSoft);

}  // namespace soft::motion
