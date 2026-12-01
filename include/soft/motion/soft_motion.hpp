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
  kSoft2 = 1,  ///< Essential R + scaled t̂ (Soft2-ish 2D–2D + stereo scale; no BA/extrinsics).
};

MotionMode ParseMotionMode(const std::string& name);
const char* MotionModeName(MotionMode mode);

/// SOFT-like: 5-pt / essential rotation seed + stereo-triangulated PnP.
cv::Mat EstimateDeltaSoft(const std::vector<matching::QuadMatch>& matches,
                          const StereoCalib& calib);

/// Soft2-ish first cut: keep essential R; scale unit translation from dual stereo 3D.
/// Not paper Soft2 (no point-line LM, no online R_right, no epipolar BA, no MHPC).
cv::Mat EstimateDeltaSoft2(const std::vector<matching::QuadMatch>& matches,
                           const StereoCalib& calib);

/// Dispatch by mode.
cv::Mat EstimateDelta(const std::vector<matching::QuadMatch>& matches, const StereoCalib& calib,
                      MotionMode mode = MotionMode::kSoft);

}  // namespace soft::motion
