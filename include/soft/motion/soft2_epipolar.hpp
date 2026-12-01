#pragma once

#include "soft/motion/soft_motion.hpp"
#include <opencv2/core.hpp>
#include <vector>

namespace soft::motion {

/// Refine (R, t̂) with symmetric point-to-epipolar-line LM on essential inliers.
/// points_a / points_b are pixel coords matching recoverPose(E, a, b) convention
/// (P_a=[I|0], P_b=[R|t̂]). Returns false if refinement fails (leaves R,t unchanged).
bool RefineEssentialEpipolarLM(const std::vector<cv::Point2f>& points_a,
                               const std::vector<cv::Point2f>& points_b, const cv::Mat& K,
                               const cv::Mat& inlier_mask, cv::Mat& R, cv::Mat& t_unit,
                               int max_iters = 15);

/// Joint absolute scale s and right-camera extrinsic rotation R_right (about optical center)
/// via point-to-epipolar costs on (R1,L0), (L1,R0), (R1,R0). Baseline from stereo calib.
/// On success writes metric translation t = s * t_hat (and may update R_right_io).
bool RefineScaleAndRightExtrinsic(const std::vector<cv::Point2f>& pts_l0,
                                  const std::vector<cv::Point2f>& pts_r0,
                                  const std::vector<cv::Point2f>& pts_l1,
                                  const std::vector<cv::Point2f>& pts_r1, const cv::Mat& K,
                                  const cv::Mat& inlier_mask, const cv::Mat& R_ll,
                                  const cv::Mat& t_hat, double baseline,
                                  cv::Mat& R_right_io, double& scale_io, int max_iters = 20);

/// One consecutive left-camera motion for temporal epipolar BA.
/// Convention matches recoverPose(E, newer, older): X_older = R X_newer + scale * t_unit.
struct Soft2MotionEdge {
  std::vector<cv::Point2f> pts_newer;
  std::vector<cv::Point2f> pts_older;
  cv::Mat R;
  cv::Mat t_unit;
  double scale{1.0};
};

/// Short-window (3 poses / 2 edges) epipolar-line BA. Thin wrapper around the N-edge API.
bool RefineEpipolarTemporalBA(const Soft2MotionEdge& e01, const Soft2MotionEdge& e12,
                              const cv::Mat& K, Soft2MotionEdge& e01_out, Soft2MotionEdge& e12_out,
                              int max_iters = 12);

/// Multi-frame epipolar-line BA over `edges.size()` consecutive motions (N+1 poses).
/// Optimizes each edge R / t̂; keeps metric |scale|. Residuals: consecutive E + all skip
/// spans chained through mid-frame matches (paper §IV-C style, still approximate).
/// Requires >=2 edges. On success writes refined edges into `out` (same length).
bool RefineEpipolarTemporalBAWindow(const std::vector<Soft2MotionEdge>& edges, const cv::Mat& K,
                                    std::vector<Soft2MotionEdge>& out, int max_iters = 12);

/// Build 4x4 delta from Soft2MotionEdge (R | scale*t_unit).
cv::Mat EdgeToDelta(const Soft2MotionEdge& e);

}  // namespace soft::motion
