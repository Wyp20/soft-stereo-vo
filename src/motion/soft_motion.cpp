#include "soft/motion/soft_motion.hpp"
#include "soft/motion/soft2_epipolar.hpp"

#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <array>
#include <cstdlib>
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
                 const StereoCalib& calib, cv::Mat& R, cv::Mat& t_unit, cv::Mat& mask,
                 double far_thresh = -1.0) {
  const double fx = calib.P_left.at<double>(0, 0);
  const cv::Point2d pp(calib.P_left.at<double>(0, 2), calib.P_left.at<double>(1, 2));
  cv::Mat E = cv::findEssentialMat(pts_l1, pts_l0, fx, pp, cv::RANSAC, 0.999, 1.0, mask);
  R = cv::Mat::eye(3, 3, CV_64F);
  t_unit = cv::Mat::zeros(3, 1, CV_64F);
  if (E.empty()) return false;
  if (far_thresh > 0) {
    // Default recoverPose drops points beyond 50 baselines of the unit translation, which keeps
    // only the nearest few when the real step is small; use a large cutoff for the Soft path.
    cv::Mat K = (cv::Mat_<double>(3, 3) << fx, 0, pp.x, 0, fx, pp.y, 0, 0, 1);
    cv::recoverPose(E, pts_l1, pts_l0, K, R, t_unit, far_thresh, mask);
  } else {
    cv::recoverPose(E, pts_l1, pts_l0, R, t_unit, fx, pp, mask);
  }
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

constexpr double kHintMaxRad = 1.5 * 3.14159265358979 / 180.0;

bool ScaleGate(double scale) { return scale > 0.05 && scale < 10.0; }

/// One 3D–2D observation for the t-only solver: X in frame-0 left camera, obs in frame-1 image
/// of the camera whose centre sits at x = -bx in the left-camera frame (bx=0 left, B right).
struct TObs {
  cv::Point3d X;
  cv::Point2f uv;
  double bx;
  double w{1.0};  ///< Soft Soft age × radial weight (ECMR §IV-B / Soft-SLAM).
};

bool ResidualT(const TObs& o, const cv::Mat& R, const cv::Mat& t, const cv::Mat& K, double res[2],
               double J[6]) {
  const double Xc = R.at<double>(0, 0) * o.X.x + R.at<double>(0, 1) * o.X.y +
                    R.at<double>(0, 2) * o.X.z + t.at<double>(0) - o.bx;
  const double Yc = R.at<double>(1, 0) * o.X.x + R.at<double>(1, 1) * o.X.y +
                    R.at<double>(1, 2) * o.X.z + t.at<double>(1);
  const double Zc = R.at<double>(2, 0) * o.X.x + R.at<double>(2, 1) * o.X.y +
                    R.at<double>(2, 2) * o.X.z + t.at<double>(2);
  if (!(Zc > 0.1)) return false;
  const double fx = K.at<double>(0, 0), fy = K.at<double>(1, 1);
  const double cx = K.at<double>(0, 2), cy = K.at<double>(1, 2);
  const double iz = 1.0 / Zc;
  res[0] = fx * Xc * iz + cx - o.uv.x;
  res[1] = fy * Yc * iz + cy - o.uv.y;
  J[0] = fx * iz;  J[1] = 0.0;      J[2] = -fx * Xc * iz * iz;
  J[3] = 0.0;      J[4] = fy * iz;  J[5] = -fy * Yc * iz * iz;
  return true;
}

bool RefineTranslationGN(const std::vector<TObs>& obs, const cv::Mat& R, const cv::Mat& K,
                         cv::Mat& t, int max_iters, double huber = 0.0) {
  if (obs.size() < 2) return false;
  for (int it = 0; it < max_iters; ++it) {
    cv::Matx33d H = cv::Matx33d::zeros();
    cv::Vec3d g(0, 0, 0);
    int used = 0;
    for (const TObs& o : obs) {
      double r[2], J[6];
      if (!ResidualT(o, R, t, K, r, J)) continue;
      double w = std::max(1e-6, o.w);
      if (huber > 0) {
        const double rn = std::sqrt(r[0] * r[0] + r[1] * r[1]);
        if (rn > huber) w *= huber / rn;
      }
      for (int a = 0; a < 3; ++a) {
        g[a] += w * (J[a] * r[0] + J[3 + a] * r[1]);
        for (int b = 0; b < 3; ++b) H(a, b) += w * (J[a] * J[b] + J[3 + a] * J[3 + b]);
      }
      ++used;
    }
    if (used < 2) return false;
    for (int a = 0; a < 3; ++a) H(a, a) += 1e-6;
    cv::Vec3d dt;
    if (!cv::solve(H, -g, dt, cv::DECOMP_CHOLESKY)) return false;
    for (int a = 0; a < 3; ++a) t.at<double>(a) += dt[a];
    if (cv::norm(dt) < 1e-8) break;
  }
  return std::isfinite(t.at<double>(0)) && std::isfinite(t.at<double>(1)) &&
         std::isfinite(t.at<double>(2));
}

int CountInliers(const std::vector<TObs>& obs, const cv::Mat& R, const cv::Mat& t,
                 const cv::Mat& K, double thresh_px, std::vector<uchar>& mask) {
  mask.assign(obs.size(), 0);
  int n = 0;
  const double thr2 = thresh_px * thresh_px;
  for (size_t i = 0; i < obs.size(); ++i) {
    double r[2], J[6];
    if (!ResidualT(obs[i], R, t, K, r, J)) continue;
    if (r[0] * r[0] + r[1] * r[1] <= thr2) {
      mask[i] = 1;
      ++n;
    }
  }
  return n;
}

/// Soft ECMR §IV-B: t-only Gauss–Newton (R frozen). Paper Soft uses the **three-point**
/// method with RANSAC, then a final weighted GN on inliers (age × radial, Soft Soft).
/// Soft Soft default: sample 3 stereo features per hypothesis (`SOFT_PAR_T3=1`).
bool EstimateTranslationGN(const std::vector<std::array<TObs, 2>>& feats, const cv::Mat& R,
                           const cv::Mat& K, const cv::Mat& t_seed, cv::Mat& t_out) {
  const int n = static_cast<int>(feats.size());
  if (n < 8) return false;
  std::vector<TObs> all;
  all.reserve(static_cast<size_t>(2 * n));
  for (const auto& f : feats) {
    all.push_back(f[0]);
    all.push_back(f[1]);
  }
  static const double huber_px =
      std::getenv("SOFT_GN_HUBER10") ? std::atof(std::getenv("SOFT_GN_HUBER10")) / 10.0 : 0.0;
  static const double gn_thresh =
      std::getenv("SOFT_GN_THR10") ? std::atof(std::getenv("SOFT_GN_THR10")) / 10.0 : 2.5;
  // Soft Soft paper three-point (default on). SOFT_PAR_T3=0 keeps the older 2-feature sample.
  static const bool use_t3 =
      !std::getenv("SOFT_PAR_T3") || std::string(std::getenv("SOFT_PAR_T3")) != "0";
  cv::RNG rng(20261202);
  const int iters = 200;
  cv::Mat best_t = t_seed.clone();
  int best_inl = -1;
  std::vector<uchar> mask, best_mask;
  for (int it = 0; it < iters; ++it) {
    std::vector<TObs> sub;
    if (use_t3) {
      const int i0 = rng.uniform(0, n), i1 = rng.uniform(0, n), i2 = rng.uniform(0, n);
      if (i0 == i1 || i0 == i2 || i1 == i2) continue;
      sub = {feats[static_cast<size_t>(i0)][0], feats[static_cast<size_t>(i0)][1],
             feats[static_cast<size_t>(i1)][0], feats[static_cast<size_t>(i1)][1],
             feats[static_cast<size_t>(i2)][0], feats[static_cast<size_t>(i2)][1]};
    } else {
      const int i0 = rng.uniform(0, n), i1 = rng.uniform(0, n);
      if (i0 == i1) continue;
      sub = {feats[static_cast<size_t>(i0)][0], feats[static_cast<size_t>(i0)][1],
             feats[static_cast<size_t>(i1)][0], feats[static_cast<size_t>(i1)][1]};
    }
    cv::Mat t = t_seed.clone();
    if (!RefineTranslationGN(sub, R, K, t, 6)) continue;
    const int inl = CountInliers(all, R, t, K, gn_thresh, mask);
    if (inl > best_inl) {
      best_inl = inl;
      best_t = t.clone();
      best_mask = mask;
    }
  }
  if (best_inl < 8) return false;
  std::vector<TObs> inl_obs;
  for (size_t i = 0; i < all.size(); ++i)
    if (best_mask[i]) inl_obs.push_back(all[i]);
  cv::Mat t = best_t.clone();
  if (!RefineTranslationGN(inl_obs, R, K, t, 10, huber_px)) return false;
  t_out = t;
  return true;
}

double SoftSoftObsWeight(const cv::Point2f& uv, const cv::Mat& K, int age) {
  // Soft Soft: lower weight far from principal point (ECMR §IV); boost older tracks (Soft-SLAM).
  static const bool use_w =
      !std::getenv("SOFT_PAR_TWEIGHT") || std::string(std::getenv("SOFT_PAR_TWEIGHT")) != "0";
  if (!use_w) return 1.0;
  const double cx = K.at<double>(0, 2), cy = K.at<double>(1, 2);
  const double dx = static_cast<double>(uv.x) - cx;
  const double dy = static_cast<double>(uv.y) - cy;
  const double r_ref2 = cx * cx + 1e-6;
  const double radial = 1.0 / (1.0 + (dx * dx + dy * dy) / r_ref2);
  const double age_w = 1.0 + 0.25 * static_cast<double>(std::max(0, age));
  return radial * age_w;
}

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

bool EstimateRotationSkip(const std::vector<matching::QuadMatch>& matches,
                          const StereoCalib& calib, cv::Mat& R2, int skip) {
  std::vector<cv::Point2f> cur, prev;
  for (const auto& m : matches) {
    const bool ok = skip == 2 ? m.left_t0.has_prev : m.left_t0.has_prev2;
    if (!ok) continue;
    cur.emplace_back(static_cast<float>(m.left_t1.x), static_cast<float>(m.left_t1.y));
    if (skip == 2)
      prev.emplace_back(static_cast<float>(m.left_t0.prev_x), static_cast<float>(m.left_t0.prev_y));
    else
      prev.emplace_back(static_cast<float>(m.left_t0.prev2_x), static_cast<float>(m.left_t0.prev2_y));
  }
  if (cur.size() < 20) return false;
  cv::Mat t_unit, mask;
  return EssentialRt(cur, prev, calib, R2, t_unit, mask, 2000.0);
}

cv::Mat EstimateDeltaSoft(const std::vector<matching::QuadMatch>& matches, const StereoCalib& calib,
                          bool gn_t_only, const cv::Mat& R_hint, double hint_w) {
  cv::Mat T = cv::Mat::eye(4, 4, CV_64F);
  if (matches.size() < 8 || calib.P_left.empty() || calib.P_right.empty()) return T;

  std::vector<cv::Point2f> pts_l0, pts_r0, pts_l1, pts_r1;
  CollectPoints(matches, pts_l0, pts_r0, pts_l1, pts_r1);

  // Soft ECMR: R from left-camera 2D–2D (essential / 5-point); t from stereo 3D–2D.
  // Keep Essential R — do not overwrite with PnP rotation (community Soft-VO bug / prior modular path).
  static const double far_cut = std::getenv("SOFT_FAR_CUT") ? std::atof(std::getenv("SOFT_FAR_CUT")) : 2000.0;
  cv::Mat R, t_unit, mask;
  if (!EssentialRt(pts_l1, pts_l0, calib, R, t_unit, mask, gn_t_only ? far_cut : -1.0)) return T;
  if (gn_t_only && !R_hint.empty() && hint_w > 0) {
    // Soft ECMR §IV-A: Slerp the frame rotation toward the one implied by the t-2 estimate.
    cv::Mat dR = R.t() * R_hint, rv;
    cv::Rodrigues(dR, rv);
    if (cv::norm(rv) < kHintMaxRad) {
      cv::Mat part = rv * hint_w, Rp;
      cv::Rodrigues(part, Rp);
      R = R * Rp;
    }
  }

  cv::Mat pts4d;
  cv::triangulatePoints(calib.P_left, calib.P_right, pts_l0, pts_r0, pts4d);
  const auto pts3d_d = Dehomogenize(pts4d);

  if (gn_t_only) {
    // delta maps frame-1 coords to frame-0: X0 = R X1 + t. Solve t1 in X1 = R^T X0 + t1 (R frozen).
    cv::Mat pts4d1;
    cv::triangulatePoints(calib.P_left, calib.P_right, pts_l1, pts_r1, pts4d1);
    const auto pts3d_1 = Dehomogenize(pts4d1);
    const double fx = calib.P_left.at<double>(0, 0);
    const double baseline = -calib.P_right.at<double>(0, 3) / fx;
    const cv::Mat Rinv = R.t();
    const cv::Mat K = KFromP(calib.P_left);

    std::vector<std::array<TObs, 2>> feats;
    std::vector<double> sx, sy, sz;
    for (size_t i = 0; i < pts3d_d.size(); ++i) {
      if (!ValidDepth(pts3d_d[i])) continue;
      if (!mask.empty() && mask.at<uchar>(static_cast<int>(i)) == 0) continue;
      const int age = (i < matches.size()) ? matches[i].left_t0.age : 0;
      const double wl = SoftSoftObsWeight(pts_l1[i], K, age);
      const double wr = SoftSoftObsWeight(pts_r1[i], K, age);
      feats.push_back({TObs{pts3d_d[i], pts_l1[i], 0.0, wl},
                       TObs{pts3d_d[i], pts_r1[i], baseline, wr}});
      if (ValidDepth(pts3d_1[i])) {
        cv::Mat x0 = (cv::Mat_<double>(3, 1) << pts3d_d[i].x, pts3d_d[i].y, pts3d_d[i].z);
        cv::Mat d = (cv::Mat_<double>(3, 1) << pts3d_1[i].x, pts3d_1[i].y, pts3d_1[i].z) - Rinv * x0;
        sx.push_back(d.at<double>(0));
        sy.push_back(d.at<double>(1));
        sz.push_back(d.at<double>(2));
      }
    }
    // Too few valid features / failed solve: fall through to the iterative-PnP t below.
    if (feats.size() >= 8) {
      auto median = [](std::vector<double>& v) {
        if (v.empty()) return 0.0;
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
        return v[v.size() / 2];
      };
      cv::Mat t_seed = (cv::Mat_<double>(3, 1) << median(sx), median(sy), median(sz));
      cv::Mat t1;
      if (EstimateTranslationGN(feats, Rinv, K, t_seed, t1)) {
        cv::Mat t = -(R * t1);
        if (ScaleGate(cv::norm(t))) return MakeT(R, t);
      }
    }
  }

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
