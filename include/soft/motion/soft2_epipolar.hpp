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

}  // namespace soft::motion
