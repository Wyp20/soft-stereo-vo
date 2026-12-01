#include "soft/motion/soft2_epipolar.hpp"

#include <Eigen/Dense>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>
#include <functional>
#include <tuple>
#include <vector>

namespace soft::motion {
namespace {

cv::Mat Skew(const cv::Mat& t) {
  const double x = t.at<double>(0), y = t.at<double>(1), z = t.at<double>(2);
  return (cv::Mat_<double>(3, 3) << 0, -z, y, z, 0, -x, -y, x, 0);
}

cv::Mat EssentialFromRt(const cv::Mat& R, const cv::Mat& t) {
  return Skew(t) * R;
}

cv::Vec3d NormalizePixel(const cv::Point2f& p, const cv::Mat& Kinv) {
  cv::Mat x = (cv::Mat_<double>(3, 1) << p.x, p.y, 1.0);
  cv::Mat xn = Kinv * x;
  return {xn.at<double>(0), xn.at<double>(1), xn.at<double>(2)};
}

double PointLineDist(const cv::Vec3d& x, const cv::Vec3d& l) {
  const double num = l[0] * x[0] + l[1] * x[1] + l[2] * x[2];
  const double den = std::sqrt(l[0] * l[0] + l[1] * l[1] + 1e-18);
  return num / den;
}

void SphericalFromUnit(const cv::Mat& t, double& theta, double& phi) {
  const double x = t.at<double>(0), y = t.at<double>(1), z = t.at<double>(2);
  theta = std::acos(std::max(-1.0, std::min(1.0, z)));
  phi = std::atan2(y, x);
}

cv::Mat UnitFromSpherical(double theta, double phi) {
  const double st = std::sin(theta), ct = std::cos(theta);
  const double sp = std::sin(phi), cp = std::cos(phi);
  return (cv::Mat_<double>(3, 1) << st * cp, st * sp, ct);
}

cv::Mat RodriguesVec(const cv::Mat& R) {
  cv::Mat r;
  cv::Rodrigues(R, r);
  return r;
}

cv::Mat RotationFromVec(const cv::Mat& r) {
  cv::Mat R;
  cv::Rodrigues(r, R);
  return R;
}

struct Corr {
  cv::Vec3d a;  // first image (normalized)
  cv::Vec3d b;  // second image
};

void GatherInliers(const std::vector<cv::Point2f>& pts_a, const std::vector<cv::Point2f>& pts_b,
                   const cv::Mat& Kinv, const cv::Mat& mask, std::vector<Corr>& out) {
  out.clear();
  out.reserve(pts_a.size());
  for (size_t i = 0; i < pts_a.size(); ++i) {
    if (!mask.empty() && mask.at<uchar>(static_cast<int>(i)) == 0) continue;
    out.push_back({NormalizePixel(pts_a[i], Kinv), NormalizePixel(pts_b[i], Kinv)});
  }
}

double SymEpipolarCost(const std::vector<Corr>& corrs, const cv::Mat& E) {
  double cost = 0;
  for (const auto& c : corrs) {
    cv::Mat xa = (cv::Mat_<double>(3, 1) << c.a[0], c.a[1], c.a[2]);
    cv::Mat xb = (cv::Mat_<double>(3, 1) << c.b[0], c.b[1], c.b[2]);
    cv::Mat l0 = E.t() * xb;  // line in a from b
    cv::Mat l1 = E * xa;      // line in b from a
    const cv::Vec3d L0(l0.at<double>(0), l0.at<double>(1), l0.at<double>(2));
    const cv::Vec3d L1(l1.at<double>(0), l1.at<double>(1), l1.at<double>(2));
    const double d0 = PointLineDist(c.a, L0);
    const double d1 = PointLineDist(c.b, L1);
    cost += d0 * d0 + d1 * d1;
  }
  return cost;
}

void SymEpipolarResiduals(const std::vector<Corr>& corrs, const cv::Mat& E,
                          Eigen::VectorXd& r) {
  r.resize(static_cast<Eigen::Index>(corrs.size() * 2));
  for (size_t i = 0; i < corrs.size(); ++i) {
    const auto& c = corrs[i];
    cv::Mat xa = (cv::Mat_<double>(3, 1) << c.a[0], c.a[1], c.a[2]);
    cv::Mat xb = (cv::Mat_<double>(3, 1) << c.b[0], c.b[1], c.b[2]);
    cv::Mat l0 = E.t() * xb;
    cv::Mat l1 = E * xa;
    r(static_cast<Eigen::Index>(2 * i)) =
        PointLineDist(c.a, {l0.at<double>(0), l0.at<double>(1), l0.at<double>(2)});
    r(static_cast<Eigen::Index>(2 * i + 1)) =
        PointLineDist(c.b, {l1.at<double>(0), l1.at<double>(1), l1.at<double>(2)});
  }
}

bool SolveLm(int n_params,
             const std::function<void(const Eigen::VectorXd&, Eigen::VectorXd&)>& residuals,
             Eigen::VectorXd& x, int max_iters) {
  const double eps = 1e-7;
  double lambda = 1e-3;
  Eigen::VectorXd r;
  residuals(x, r);
  double cost = r.squaredNorm();
  for (int iter = 0; iter < max_iters; ++iter) {
    Eigen::MatrixXd J(r.size(), n_params);
    Eigen::VectorXd x_eps = x;
    for (int j = 0; j < n_params; ++j) {
      x_eps[j] += eps;
      Eigen::VectorXd r_eps;
      residuals(x_eps, r_eps);
      J.col(j) = (r_eps - r) / eps;
      x_eps[j] = x[j];
    }
    Eigen::MatrixXd H = J.transpose() * J;
    Eigen::VectorXd g = J.transpose() * r;
    H.diagonal().array() += lambda * H.diagonal().array().max(1e-12);
    Eigen::VectorXd dx = -H.ldlt().solve(g);
    if (!dx.allFinite() || dx.norm() < 1e-10) break;
    Eigen::VectorXd x_new = x + dx;
    Eigen::VectorXd r_new;
    residuals(x_new, r_new);
    const double cost_new = r_new.squaredNorm();
    if (cost_new < cost) {
      x = x_new;
      r = r_new;
      cost = cost_new;
      lambda = std::max(1e-7, lambda * 0.5);
      if (dx.norm() < 1e-8) break;
    } else {
      lambda = std::min(1e7, lambda * 2.0);
    }
  }
  return std::isfinite(cost);
}

}  // namespace

bool RefineEssentialEpipolarLM(const std::vector<cv::Point2f>& points_a,
                               const std::vector<cv::Point2f>& points_b, const cv::Mat& K,
                               const cv::Mat& inlier_mask, cv::Mat& R, cv::Mat& t_unit,
                               int max_iters) {
  if (K.empty() || R.empty() || t_unit.empty()) return false;
  cv::Mat Kinv = K.inv();
  std::vector<Corr> corrs;
  GatherInliers(points_a, points_b, Kinv, inlier_mask, corrs);
  if (corrs.size() < 8) return false;

  cv::Mat rvec = RodriguesVec(R);
  double theta = 0, phi = 0;
  SphericalFromUnit(t_unit, theta, phi);
  Eigen::VectorXd x(5);
  x << rvec.at<double>(0), rvec.at<double>(1), rvec.at<double>(2), theta, phi;

  auto residuals = [&](const Eigen::VectorXd& p, Eigen::VectorXd& out) {
    cv::Mat rv = (cv::Mat_<double>(3, 1) << p[0], p[1], p[2]);
    cv::Mat Rr = RotationFromVec(rv);
    cv::Mat tt = UnitFromSpherical(p[3], p[4]);
    cv::Mat E = EssentialFromRt(Rr, tt);
    SymEpipolarResiduals(corrs, E, out);
  };

  if (!SolveLm(5, residuals, x, max_iters)) return false;
  R = RotationFromVec((cv::Mat_<double>(3, 1) << x[0], x[1], x[2]));
  t_unit = UnitFromSpherical(x[3], x[4]);
  return true;
}

bool RefineScaleAndRightExtrinsic(const std::vector<cv::Point2f>& pts_l0,
                                  const std::vector<cv::Point2f>& pts_r0,
                                  const std::vector<cv::Point2f>& pts_l1,
                                  const std::vector<cv::Point2f>& pts_r1, const cv::Mat& K,
                                  const cv::Mat& inlier_mask, const cv::Mat& R_ll,
                                  const cv::Mat& t_hat, double baseline, cv::Mat& R_right_io,
                                  double& scale_io, int max_iters) {
  if (K.empty() || R_ll.empty() || t_hat.empty() || baseline <= 1e-6) return false;
  cv::Mat Kinv = K.inv();
  std::vector<size_t> idx;
  idx.reserve(pts_l0.size());
  for (size_t i = 0; i < pts_l0.size(); ++i) {
    if (!inlier_mask.empty() && inlier_mask.at<uchar>(static_cast<int>(i)) == 0) continue;
    idx.push_back(i);
  }
  if (idx.size() < 8) return false;

  if (R_right_io.empty()) R_right_io = cv::Mat::eye(3, 3, CV_64F);
  cv::Mat r_right = RodriguesVec(R_right_io);
  Eigen::VectorXd x(4);
  x << scale_io, r_right.at<double>(0), r_right.at<double>(1), r_right.at<double>(2);

  cv::Mat b = (cv::Mat_<double>(3, 1) << baseline, 0.0, 0.0);

  auto pack_corr = [&](size_t i, const std::vector<cv::Point2f>& A,
                       const std::vector<cv::Point2f>& B) -> Corr {
    return {NormalizePixel(A[i], Kinv), NormalizePixel(B[i], Kinv)};
  };

  auto residuals = [&](const Eigen::VectorXd& p, Eigen::VectorXd& out) {
    const double s = p[0];
    cv::Mat R_z =
        RotationFromVec((cv::Mat_<double>(3, 1) << p[1], p[2], p[3]));
    // Pair costs: (R1,L0), (L1,R0), (R1,R0) — recoverPose convention first=[I|0].
    // X_L0 = R_ll X_L1 + s t_hat; X_L = R_z X_R + b.
    cv::Mat R_R1_L0 = R_ll * R_z;
    cv::Mat t_R1_L0 = R_ll * b + s * t_hat;
    cv::Mat E_R1_L0 = EssentialFromRt(R_R1_L0, t_R1_L0);

    cv::Mat R_L1_R0 = R_z.t() * R_ll;
    cv::Mat t_L1_R0 = R_z.t() * (s * t_hat - b);
    cv::Mat E_L1_R0 = EssentialFromRt(R_L1_R0, t_L1_R0);

    cv::Mat R_R1_R0 = R_z.t() * R_ll * R_z;
    cv::Mat t_R1_R0 = R_z.t() * ((R_ll * b) + s * t_hat - b);
    cv::Mat E_R1_R0 = EssentialFromRt(R_R1_R0, t_R1_R0);

    out.resize(static_cast<Eigen::Index>(idx.size() * 6));
    Eigen::Index row = 0;
    for (size_t i : idx) {
      for (const auto& pack : {std::tuple{pts_r1, pts_l0, E_R1_L0},
                               std::tuple{pts_l1, pts_r0, E_L1_R0},
                               std::tuple{pts_r1, pts_r0, E_R1_R0}}) {
        const auto& A = std::get<0>(pack);
        const auto& B = std::get<1>(pack);
        const cv::Mat& E = std::get<2>(pack);
        Corr c = pack_corr(i, A, B);
        cv::Mat xa = (cv::Mat_<double>(3, 1) << c.a[0], c.a[1], c.a[2]);
        cv::Mat xb = (cv::Mat_<double>(3, 1) << c.b[0], c.b[1], c.b[2]);
        cv::Mat l0 = E.t() * xb;
        cv::Mat l1 = E * xa;
        out(row++) =
            PointLineDist(c.a, {l0.at<double>(0), l0.at<double>(1), l0.at<double>(2)});
        out(row++) =
            PointLineDist(c.b, {l1.at<double>(0), l1.at<double>(1), l1.at<double>(2)});
      }
    }
  };

  if (!SolveLm(4, residuals, x, max_iters)) return false;
  if (!std::isfinite(x[0]) || std::abs(x[0]) < 0.05 || std::abs(x[0]) > 10.0) return false;
  scale_io = x[0];
  R_right_io = RotationFromVec((cv::Mat_<double>(3, 1) << x[1], x[2], x[3]));
  return true;
}

namespace {

void AppendSymResiduals(const std::vector<Corr>& corrs, const cv::Mat& E, Eigen::VectorXd& out,
                        Eigen::Index& row) {
  for (const auto& c : corrs) {
    cv::Mat xa = (cv::Mat_<double>(3, 1) << c.a[0], c.a[1], c.a[2]);
    cv::Mat xb = (cv::Mat_<double>(3, 1) << c.b[0], c.b[1], c.b[2]);
    cv::Mat l0 = E.t() * xb;
    cv::Mat l1 = E * xa;
    out(row++) = PointLineDist(c.a, {l0.at<double>(0), l0.at<double>(1), l0.at<double>(2)});
    out(row++) = PointLineDist(c.b, {l1.at<double>(0), l1.at<double>(1), l1.at<double>(2)});
  }
}

std::vector<Corr> ChainSkipCorrs(const Soft2MotionEdge& e01, const Soft2MotionEdge& e12,
                                 const cv::Mat& Kinv, float max_px) {
  std::vector<Corr> out;
  const float max2 = max_px * max_px;
  for (size_t i = 0; i < e01.pts_newer.size(); ++i) {
    const cv::Point2f& mid_a = e01.pts_newer[i];
    int best = -1;
    float best_d2 = max2;
    for (size_t j = 0; j < e12.pts_older.size(); ++j) {
      const cv::Point2f& mid_b = e12.pts_older[j];
      const float dx = mid_a.x - mid_b.x, dy = mid_a.y - mid_b.y;
      const float d2 = dx * dx + dy * dy;
      if (d2 < best_d2) {
        best_d2 = d2;
        best = static_cast<int>(j);
      }
    }
    if (best < 0) continue;
    // Skip edge: newer=frame2 (e12.pts_newer), older=frame0 (e01.pts_older)
    out.push_back({NormalizePixel(e12.pts_newer[static_cast<size_t>(best)], Kinv),
                   NormalizePixel(e01.pts_older[i], Kinv)});
  }
  return out;
}

void PackEdgeParams(const Soft2MotionEdge& e, Eigen::VectorXd& x, int offset) {
  cv::Mat r = RodriguesVec(e.R);
  double th = 0, ph = 0;
  SphericalFromUnit(e.t_unit, th, ph);
  x[offset + 0] = r.at<double>(0);
  x[offset + 1] = r.at<double>(1);
  x[offset + 2] = r.at<double>(2);
  x[offset + 3] = th;
  x[offset + 4] = ph;
}

void UnpackEdgeParams(const Eigen::VectorXd& x, int offset, Soft2MotionEdge& e) {
  e.R = RotationFromVec(
      (cv::Mat_<double>(3, 1) << x[offset], x[offset + 1], x[offset + 2]));
  e.t_unit = UnitFromSpherical(x[offset + 3], x[offset + 4]);
}

}  // namespace

cv::Mat EdgeToDelta(const Soft2MotionEdge& e) {
  cv::Mat T = cv::Mat::eye(4, 4, CV_64F);
  e.R.copyTo(T(cv::Rect(0, 0, 3, 3)));
  cv::Mat t = e.scale * e.t_unit;
  t.copyTo(T(cv::Rect(3, 0, 1, 3)));
  return T;
}

bool RefineEpipolarTemporalBA(const Soft2MotionEdge& e01, const Soft2MotionEdge& e12,
                              const cv::Mat& K, Soft2MotionEdge& e01_out, Soft2MotionEdge& e12_out,
                              int max_iters) {
  if (K.empty() || e01.R.empty() || e12.R.empty()) return false;
  if (e01.pts_newer.size() < 8 || e12.pts_newer.size() < 8) return false;
  if (!(e01.scale > 1e-6) || !(e12.scale > 1e-6)) return false;

  cv::Mat Kinv = K.inv();
  std::vector<Corr> c01, c12;
  GatherInliers(e01.pts_newer, e01.pts_older, Kinv, cv::Mat(), c01);
  GatherInliers(e12.pts_newer, e12.pts_older, Kinv, cv::Mat(), c12);
  if (c01.size() < 8 || c12.size() < 8) return false;
  std::vector<Corr> c02 = ChainSkipCorrs(e01, e12, Kinv, /*max_px=*/3.0f);

  const double sr0 = e12.scale / e01.scale;
  Eigen::VectorXd x(11);
  PackEdgeParams(e01, x, 0);
  PackEdgeParams(e12, x, 5);
  x[10] = sr0;

  auto residuals = [&](const Eigen::VectorXd& p, Eigen::VectorXd& out) {
    Soft2MotionEdge a = e01, b = e12;
    UnpackEdgeParams(p, 0, a);
    UnpackEdgeParams(p, 5, b);
    const double sr = p[10];
    cv::Mat E01 = EssentialFromRt(a.R, a.t_unit);
    cv::Mat E12 = EssentialFromRt(b.R, b.t_unit);
    // Composition with unit t01 and relative scale sr on edge12 (paper §IV-C).
    cv::Mat t02 = a.R * (sr * b.t_unit) + a.t_unit;
    const double n02 = cv::norm(t02);
    cv::Mat R02 = a.R * b.R;
    cv::Mat E02 =
        (n02 > 1e-12) ? EssentialFromRt(R02, t02 / n02) : EssentialFromRt(R02, a.t_unit);

    const Eigen::Index n =
        static_cast<Eigen::Index>((c01.size() + c12.size() + c02.size()) * 2);
    out.resize(n);
    Eigen::Index row = 0;
    AppendSymResiduals(c01, E01, out, row);
    AppendSymResiduals(c12, E12, out, row);
    if (!c02.empty()) AppendSymResiduals(c02, E02, out, row);
  };

  if (!SolveLm(11, residuals, x, max_iters)) return false;
  if (!std::isfinite(x[10]) || x[10] < 0.05 || x[10] > 20.0) return false;

  e01_out = e01;
  e12_out = e12;
  UnpackEdgeParams(x, 0, e01_out);
  UnpackEdgeParams(x, 5, e12_out);
  // Paper: BA corrects rotation / translation *direction* only — keep metric scales.
  e01_out.scale = std::abs(e01.scale);
  e12_out.scale = std::abs(e12.scale);
  if (e01_out.t_unit.at<double>(2) < 0) e01_out.t_unit = -e01_out.t_unit;
  if (e12_out.t_unit.at<double>(2) < 0) e12_out.t_unit = -e12_out.t_unit;
  return true;
}

}  // namespace soft::motion
