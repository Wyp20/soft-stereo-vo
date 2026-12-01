#include "soft/motion/soft_motion.hpp"
#include "soft/motion/soft2_epipolar.hpp"

#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>
#include <vector>

namespace soft::motion {
namespace {

cv::Mat KFromP(const cv::Mat& P) {
  cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) K.at<double>(r, c) = P.at<double>(r, c);
  return K;
}

void CollectPoints(const std::vector<matching::QuadMatch>& matches,
                   std::vector<cv::Point2f>& pts_l0, std::vector<cv::Point2f>& pts_r0,
                   std::vector<cv::Point2f>& pts_l1, std::vector<cv::Point2f>& pts_r1) {
  pts_l0.clear();
  pts_r0.clear();
  pts_l1.clear();
  pts_r1.clear();
  pts_l0.reserve(matches.size());
  pts_r0.reserve(matches.size());
  pts_l1.reserve(matches.size());
  pts_r1.reserve(matches.size());
  for (const auto& m : matches) {
    pts_l0.emplace_back(static_cast<float>(m.left_t0.x), static_cast<float>(m.left_t0.y));
    pts_r0.emplace_back(static_cast<float>(m.right_t0.x), static_cast<float>(m.right_t0.y));
    pts_l1.emplace_back(static_cast<float>(m.left_t1.x), static_cast<float>(m.left_t1.y));
    pts_r1.emplace_back(static_cast<float>(m.right_t1.x), static_cast<float>(m.right_t1.y));
  }
}

std::vector<cv::Point3d> Dehomogenize(const cv::Mat& pts4d) {
  std::vector<cv::Point3d> out;
  out.reserve(static_cast<size_t>(pts4d.cols));
  for (int i = 0; i < pts4d.cols; ++i) {
    double x = 0, y = 0, z = 0, w = 0;
    if (pts4d.depth() == CV_32F) {
      x = pts4d.at<float>(0, i);
      y = pts4d.at<float>(1, i);
      z = pts4d.at<float>(2, i);
      w = pts4d.at<float>(3, i);
    } else {
      x = pts4d.at<double>(0, i);
      y = pts4d.at<double>(1, i);
      z = pts4d.at<double>(2, i);
      w = pts4d.at<double>(3, i);
    }
    if (std::abs(w) < 1e-12) {
      out.emplace_back(0, 0, 0);
      continue;
    }
    out.emplace_back(x / w, y / w, z / w);
  }
  return out;
}

bool ValidDepth(const cv::Point3d& p) {
  return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) && p.z > 0.1 && p.z < 200.0;
}

bool EssentialRt(const std::vector<cv::Point2f>& pts_l1, const std::vector<cv::Point2f>& pts_l0,
                 const StereoCalib& calib, cv::Mat& R, cv::Mat& t_unit, cv::Mat& mask) {
  const double fx = calib.P_left.at<double>(0, 0);
  const cv::Point2d pp(calib.P_left.at<double>(0, 2), calib.P_left.at<double>(1, 2));
  cv::Mat E = cv::findEssentialMat(pts_l1, pts_l0, fx, pp, cv::RANSAC, 0.999, 1.0, mask);
  R = cv::Mat::eye(3, 3, CV_64F);
  t_unit = cv::Mat::zeros(3, 1, CV_64F);
  if (E.empty()) return false;
  cv::recoverPose(E, pts_l1, pts_l0, R, t_unit, fx, pp, mask);
  const double n = cv::norm(t_unit);
  if (n < 1e-9) return false;
  t_unit /= n;
  return true;
}

cv::Mat MakeT(const cv::Mat& R, const cv::Mat& t) {
  cv::Mat T = cv::Mat::eye(4, 4, CV_64F);
  R.copyTo(T(cv::Rect(0, 0, 3, 3)));
  t.copyTo(T(cv::Rect(3, 0, 1, 3)));
  return T;
}

bool ScaleGate(double scale) { return scale > 0.05 && scale < 10.0; }

}  // namespace

MotionMode ParseMotionMode(const std::string& name) {
  std::string s = name;
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (s == "soft2" || s == "soft-2" || s == "2") return MotionMode::kSoft2;
  return MotionMode::kSoft;
}

const char* MotionModeName(MotionMode mode) {
  return mode == MotionMode::kSoft2 ? "soft2" : "soft";
}

cv::Mat EstimateDeltaSoft(const std::vector<matching::QuadMatch>& matches, const StereoCalib& calib) {
  cv::Mat T = cv::Mat::eye(4, 4, CV_64F);
  if (matches.size() < 8 || calib.P_left.empty() || calib.P_right.empty()) return T;

  std::vector<cv::Point2f> pts_l0, pts_r0, pts_l1, pts_r1;
  CollectPoints(matches, pts_l0, pts_r0, pts_l1, pts_r1);

  // Soft ECMR: R from left-camera 2D–2D (essential / 5-point); t from stereo 3D–2D PnP.
  // Keep Essential R — do not overwrite with PnP rotation (community Soft-VO bug / prior modular path).
  cv::Mat R, t_unit, mask;
  if (!EssentialRt(pts_l1, pts_l0, calib, R, t_unit, mask)) return T;

  cv::Mat pts4d;
  cv::triangulatePoints(calib.P_left, calib.P_right, pts_l0, pts_r0, pts4d);
  const auto pts3d_d = Dehomogenize(pts4d);

  std::vector<cv::Point3f> pts3d;
  std::vector<cv::Point2f> pts2d;
  pts3d.reserve(pts3d_d.size());
  pts2d.reserve(pts3d_d.size());
  for (size_t i = 0; i < pts3d_d.size(); ++i) {
    if (!ValidDepth(pts3d_d[i])) continue;
    if (!mask.empty() && mask.at<uchar>(static_cast<int>(i)) == 0) continue;
    pts3d.emplace_back(static_cast<float>(pts3d_d[i].x), static_cast<float>(pts3d_d[i].y),
                       static_cast<float>(pts3d_d[i].z));
    pts2d.push_back(pts_l1[i]);
  }
  if (pts3d.size() < 8) return T;

  cv::Mat K = KFromP(calib.P_left);
  cv::Mat dist = cv::Mat::zeros(4, 1, CV_64F);
  cv::Mat rvec, tvec, inliers;
  // Seed PnP with Essential pose so translation solves near the 2D–2D motion; keep R from Essential.
  cv::Rodrigues(R, rvec);
  tvec = cv::Mat::zeros(3, 1, CV_64F);
  const bool ok = cv::solvePnPRansac(pts3d, pts2d, K, dist, rvec, tvec, true, 200, 2.0, 0.95,
                                     inliers, cv::SOLVEPNP_ITERATIVE);
  if (!ok) return T;
  cv::Mat t = -tvec;
  if (!ScaleGate(cv::norm(t))) return T;
  return MakeT(R, t);
}

cv::Mat EstimateDeltaSoft2(const std::vector<matching::QuadMatch>& matches, const StereoCalib& calib) {
  cv::Mat T = cv::Mat::eye(4, 4, CV_64F);
  if (matches.size() < 8 || calib.P_left.empty() || calib.P_right.empty()) return T;

  std::vector<cv::Point2f> pts_l0, pts_r0, pts_l1, pts_r1;
  CollectPoints(matches, pts_l0, pts_r0, pts_l1, pts_r1);

  cv::Mat R, t_hat, mask;
  if (!EssentialRt(pts_l1, pts_l0, calib, R, t_hat, mask)) return T;

  cv::Mat K = KFromP(calib.P_left);
  // Soft2-style: refine E on all RANSAC inliers with symmetric point-to-epipolar LM.
  RefineEssentialEpipolarLM(pts_l1, pts_l0, K, mask, R, t_hat);

  // Seed scale from dual stereo triangulation (depth only as initializer).
  cv::Mat pts4d0, pts4d1;
  cv::triangulatePoints(calib.P_left, calib.P_right, pts_l0, pts_r0, pts4d0);
  cv::triangulatePoints(calib.P_left, calib.P_right, pts_l1, pts_r1, pts4d1);
  const auto X0 = Dehomogenize(pts4d0);
  const auto X1 = Dehomogenize(pts4d1);

  const double denom = t_hat.dot(t_hat);
  if (denom < 1e-12) return T;

  std::vector<double> scales;
  scales.reserve(X0.size());
  for (size_t i = 0; i < X0.size(); ++i) {
    if (mask.empty() || mask.at<uchar>(static_cast<int>(i)) == 0) continue;
    if (!ValidDepth(X0[i]) || !ValidDepth(X1[i])) continue;
    cv::Mat x0 = (cv::Mat_<double>(3, 1) << X0[i].x, X0[i].y, X0[i].z);
    cv::Mat x1 = (cv::Mat_<double>(3, 1) << X1[i].x, X1[i].y, X1[i].z);
    cv::Mat rhs = x0 - R * x1;
    const double si = rhs.dot(t_hat) / denom;
    if (std::isfinite(si) && std::abs(si) > 0.05 && std::abs(si) < 10.0) scales.push_back(si);
  }
  if (scales.size() < 8) return T;
  std::nth_element(scales.begin(), scales.begin() + static_cast<std::ptrdiff_t>(scales.size() / 2),
                   scales.end());
  double s = scales[scales.size() / 2];
  if (s < 0) {
    s = -s;
    t_hat = -t_hat;
  }

  // Joint (s, R_right) via cross left/right epipolar costs (paper §IV-B, simplified LM).
  const double baseline = -calib.P_right.at<double>(0, 3) / calib.P_left.at<double>(0, 0);
  cv::Mat R_right = cv::Mat::eye(3, 3, CV_64F);
  if (baseline > 1e-3) {
    double s_opt = s;
    if (RefineScaleAndRightExtrinsic(pts_l0, pts_r0, pts_l1, pts_r1, K, mask, R, t_hat, baseline,
                                     R_right, s_opt)) {
      if (s_opt < 0) {
        t_hat = -t_hat;
        s = -s_opt;
      } else {
        s = s_opt;
      }
    }
  }

  cv::Mat t = s * t_hat;
  if (t.at<double>(2) < 0) t = -t;
  if (!ScaleGate(cv::norm(t))) return T;
  return MakeT(R, t);
}

cv::Mat EstimateDelta(const std::vector<matching::QuadMatch>& matches, const StereoCalib& calib,
                      MotionMode mode) {
  return mode == MotionMode::kSoft2 ? EstimateDeltaSoft2(matches, calib)
                                    : EstimateDeltaSoft(matches, calib);
}

}  // namespace soft::motion
