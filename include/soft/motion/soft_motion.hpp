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
  kSoft = 0,   ///< Soft ECMR: Essential R (2D–2D) + stereo 3D–2D translation (PnP or GN t-only).
  kSoft2 = 1,  ///< Soft2-ish: epipolar LM + joint (s,R_right); optional temporal BA in driver.
};

MotionMode ParseMotionMode(const std::string& name);
const char* MotionModeName(MotionMode mode);

/// Soft ECMR: keep Essential rotation; translation from stereo 3D–2D reprojection.
/// gn_t_only=false: legacy iterative-PnP t (Essential R kept). true: t-only Gauss–Newton on
/// left+right reprojection with R frozen (falls back to PnP t if too few features).
cv::Mat EstimateDeltaSoft(const std::vector<matching::QuadMatch>& matches,
                          const StereoCalib& calib, bool gn_t_only = false,
                          const cv::Mat& R_hint = cv::Mat(), double hint_w = 0.5);

/// Essential rotation between a track's position one frame before t0 and t1 (the t-2 -> t pair
/// for tracks with has_prev). Used as the Slerp target; returns false with <20 such tracks.
bool EstimateRotationSkip(const std::vector<matching::QuadMatch>& matches,
                          const StereoCalib& calib, cv::Mat& R2, int skip = 2);

/// Soft2-ish frame-to-frame motion (epipolar LM + joint scale/extrinsics). Temporal BA is
/// applied in soft_kitti when SOFT2_BA_WINDOW>=3. Still not full TRO Soft2 (no MHPC yet).
cv::Mat EstimateDeltaSoft2(const std::vector<matching::QuadMatch>& matches,
                           const StereoCalib& calib);

/// Dispatch by mode.
cv::Mat EstimateDelta(const std::vector<matching::QuadMatch>& matches, const StereoCalib& calib,
                      MotionMode mode = MotionMode::kSoft);

}  // namespace soft::motion
