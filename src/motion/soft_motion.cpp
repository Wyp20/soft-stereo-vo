#include "soft/motion/soft_motion.hpp"

#include <opencv2/calib3d.hpp>
#include <cmath>
#include <vector>

namespace soft::motion {
namespace {

cv::Mat KFromP(const cv::Mat& P) {
  cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) K.at<double>(r, c) = P.at<double>(r, c);
  return K;
}

}  // namespace

cv::Mat EstimateDelta(const std::vector<matching::QuadMatch>& matches, const StereoCalib& calib) {
  cv::Mat T = cv::Mat::eye(4, 4, CV_64F);
  if (matches.size() < 8 || calib.P_left.empty() || calib.P_right.empty()) return T;

  std::vector<cv::Point2f> pts_l0, pts_r0, pts_l1;
  pts_l0.reserve(matches.size());
  pts_r0.reserve(matches.size());
  pts_l1.reserve(matches.size());
  for (const auto& m : matches) {
    pts_l0.emplace_back(static_cast<float>(m.left_t0.x), static_cast<float>(m.left_t0.y));
    pts_r0.emplace_back(static_cast<float>(m.right_t0.x), static_cast<float>(m.right_t0.y));
    pts_l1.emplace_back(static_cast<float>(m.left_t1.x), static_cast<float>(m.left_t1.y));
  }

  // OpenCV triangulatePoints with Point2f inputs yields CV_32F homogeneous coords.
  cv::Mat pts4d;
  cv::triangulatePoints(calib.P_left, calib.P_right, pts_l0, pts_r0, pts4d);
  std::vector<cv::Point3f> pts3d;
  pts3d.reserve(static_cast<size_t>(pts4d.cols));
  int usable = 0;
  for (int i = 0; i < pts4d.cols; ++i) {
    float x = 0.f, y = 0.f, z = 0.f, w = 0.f;
    if (pts4d.depth() == CV_32F) {
      x = pts4d.at<float>(0, i);
      y = pts4d.at<float>(1, i);
      z = pts4d.at<float>(2, i);
      w = pts4d.at<float>(3, i);
    } else {
      x = static_cast<float>(pts4d.at<double>(0, i));
      y = static_cast<float>(pts4d.at<double>(1, i));
      z = static_cast<float>(pts4d.at<double>(2, i));
      w = static_cast<float>(pts4d.at<double>(3, i));
    }
    if (std::abs(w) < 1e-12f) {
      pts3d.emplace_back(0.f, 0.f, 0.f);
      continue;
    }
    cv::Point3f p(x / w, y / w, z / w);
    pts3d.push_back(p);
    if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) && p.z > 0.1f && p.z < 200.f)
      ++usable;
  }
  if (usable < 8) return T;

  const double fx = calib.P_left.at<double>(0, 0);
  const cv::Point2d pp(calib.P_left.at<double>(0, 2), calib.P_left.at<double>(1, 2));

  // SOFT rotation: 5-point essential on left camera.
  cv::Mat E, mask;
  E = cv::findEssentialMat(pts_l1, pts_l0, fx, pp, cv::RANSAC, 0.999, 1.0, mask);
  cv::Mat R = cv::Mat::eye(3, 3, CV_64F);
  cv::Mat t_unit = cv::Mat::zeros(3, 1, CV_64F);
  if (!E.empty()) {
    cv::recoverPose(E, pts_l1, pts_l0, R, t_unit, fx, pp, mask);
  }

  // Stereo-scaled translation (+ refined R) via PnP on triangulated cloud vs left_t1.
  cv::Mat K = KFromP(calib.P_left);
  cv::Mat dist = cv::Mat::zeros(4, 1, CV_64F);
  cv::Mat rvec, tvec;
  cv::Rodrigues(R, rvec);
  tvec = cv::Mat::zeros(3, 1, CV_64F);
  cv::Mat inliers;
  const bool ok = cv::solvePnPRansac(pts3d, pts_l1, K, dist, rvec, tvec,
                                     /*useExtrinsicGuess=*/true, /*iterationsCount=*/200,
                                     /*reprojectionError=*/2.0, /*confidence=*/0.95, inliers,
                                     cv::SOLVEPNP_ITERATIVE);
  if (!ok) return T;

  cv::Rodrigues(rvec, R);
  cv::Mat t = -tvec;

  const double scale = cv::norm(t);
  if (!(scale > 0.05 && scale < 10.0)) {
    // Reject pathological spikes (same gate as community SOFT-VO integrator).
    return T;
  }

  R.copyTo(T(cv::Rect(0, 0, 3, 3)));
  t.copyTo(T(cv::Rect(3, 0, 1, 3)));
  return T;
}

}  // namespace soft::motion
