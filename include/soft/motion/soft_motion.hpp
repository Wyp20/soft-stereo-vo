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
  kSoft = 0,   ///< Soft ECMR: Essential R (2D–2D) + stereo PnP translation (3D–2D).
  kSoft2 = 1,  ///< Soft2-ish: epipolar LM + joint (s,R_right); optional temporal BA in driver.
};

MotionMode ParseMotionMode(const std::string& name);
const char* MotionModeName(MotionMode mode);

/// Soft ECMR-like: keep Essential rotation; PnP supplies translation only (valid-depth + E inliers).
cv::Mat EstimateDeltaSoft(const std::vector<matching::QuadMatch>& matches,
                          const StereoCalib& calib);

/// Soft2-ish frame-to-frame motion (epipolar LM + joint scale/extrinsics). Temporal BA is
/// applied in soft_kitti when SOFT2_BA_WINDOW>=3. Still not full TRO Soft2 (no MHPC yet).
cv::Mat EstimateDeltaSoft2(const std::vector<matching::QuadMatch>& matches,
                           const StereoCalib& calib);

/// Dispatch by mode.
cv::Mat EstimateDelta(const std::vector<matching::QuadMatch>& matches, const StereoCalib& calib,
                      MotionMode mode = MotionMode::kSoft);

}  // namespace soft::motion
