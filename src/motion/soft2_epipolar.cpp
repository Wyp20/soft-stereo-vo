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

int NearestIndex(const std::vector<cv::Point2f>& pts, const cv::Point2f& q, float max_px) {
  const float max2 = max_px * max_px;
  int best = -1;
  float best_d2 = max2;
  for (size_t j = 0; j < pts.size(); ++j) {
    const float dx = q.x - pts[j].x, dy = q.y - pts[j].y;
    const float d2 = dx * dx + dy * dy;
    if (d2 < best_d2) {
      best_d2 = d2;
      best = static_cast<int>(j);
    }
  }
  return best;
}

/// Chain matches across edges[i0..i1] (inclusive) → skip corr (newer=end, older=start).
std::vector<Corr> ChainSkipAcross(const std::vector<Soft2MotionEdge>& edges, size_t i0,
                                  size_t i1, const cv::Mat& Kinv, float max_px) {
  std::vector<Corr> out;
  if (i1 <= i0 || i1 >= edges.size()) return out;
  out.reserve(edges[i0].pts_older.size() / 4);
  for (size_t a = 0; a < edges[i0].pts_older.size(); ++a) {
    size_t idx = a;
    bool ok = true;
    for (size_t e = i0; e < i1; ++e) {
      const int mid = NearestIndex(edges[e + 1].pts_older, edges[e].pts_newer[idx], max_px);
      if (mid < 0) {
        ok = false;
        break;
      }
      idx = static_cast<size_t>(mid);
    }
    if (!ok) continue;
    out.push_back({NormalizePixel(edges[i1].pts_newer[idx], Kinv),
                   NormalizePixel(edges[i0].pts_older[a], Kinv)});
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

/// Compose edges[i0..i1] using relative scales sr[i]=scale_i/scale_0 (sr[0]=1).
bool ComposeSkipRtRel(const std::vector<Soft2MotionEdge>& edges, const Eigen::VectorXd& sr,
                      size_t i0, size_t i1, cv::Mat& R_out, cv::Mat& t_unit_out) {
  if (i1 < i0 || i1 >= edges.size() || sr.size() < static_cast<Eigen::Index>(edges.size()))
    return false;
  cv::Mat R = cv::Mat::eye(3, 3, CV_64F);
  cv::Mat t = cv::Mat::zeros(3, 1, CV_64F);
  for (size_t e = i0; e <= i1; ++e) {
    if (edges[e].R.empty() || edges[e].t_unit.empty()) return false;
    const double s = sr[static_cast<Eigen::Index>(e)];
    if (!(s > 1e-9)) return false;
    t = R * (s * edges[e].t_unit) + t;
    R = R * edges[e].R;
  }
  const double n = cv::norm(t);
  if (n < 1e-12) return false;
  R_out = R;
  t_unit_out = t / n;
  return true;
}

}  // namespace

cv::Mat EdgeToDelta(const Soft2MotionEdge& e) {
  cv::Mat T = cv::Mat::eye(4, 4, CV_64F);
  e.R.copyTo(T(cv::Rect(0, 0, 3, 3)));
  cv::Mat t = e.scale * e.t_unit;
  t.copyTo(T(cv::Rect(3, 0, 1, 3)));
  return T;
}

bool RefineEpipolarTemporalBAWindow(const std::vector<Soft2MotionEdge>& edges, const cv::Mat& K,
                                    std::vector<Soft2MotionEdge>& out, int max_iters) {
  const int n_edges = static_cast<int>(edges.size());
  if (K.empty() || n_edges < 2) return false;
  if (n_edges == 2) {
    Soft2MotionEdge a, b;
    if (!RefineEpipolarTemporalBA(edges[0], edges[1], K, a, b, max_iters)) return false;
    out = {a, b};
    return true;
  }
  for (const auto& e : edges) {
    if (e.R.empty() || e.t_unit.empty() || e.pts_newer.size() < 8 || e.pts_older.size() < 8)
      return false;
    if (!(e.scale > 1e-6)) return false;
  }

  cv::Mat Kinv = K.inv();
  std::vector<std::vector<Corr>> consec(static_cast<size_t>(n_edges));
  for (int i = 0; i < n_edges; ++i) {
    GatherInliers(edges[static_cast<size_t>(i)].pts_newer, edges[static_cast<size_t>(i)].pts_older,
                  Kinv, cv::Mat(), consec[static_cast<size_t>(i)]);
    if (consec[static_cast<size_t>(i)].size() < 8) return false;
  }

  // Skip spans: every adjacent skip (i→i+2) plus the full-window skip (0→N) when N>2.
  // Long intermediate skips with NN-chained tracks are noisy vs paper feature tracks.
  struct SkipTerm {
    size_t i0, i1;
    std::vector<Corr> corrs;
  };
  std::vector<SkipTerm> skips;
  auto maybe_add_skip = [&](int i0, int i1) {
    if (i0 < 0 || i1 <= i0 || i1 >= n_edges) return;
    auto corrs = ChainSkipAcross(edges, static_cast<size_t>(i0), static_cast<size_t>(i1), Kinv,
                                 /*max_px=*/3.0f);
    if (corrs.size() >= 4)
      skips.push_back({static_cast<size_t>(i0), static_cast<size_t>(i1), std::move(corrs)});
  };
  for (int i0 = 0; i0 + 1 < n_edges; ++i0) maybe_add_skip(i0, i0 + 1);
  if (n_edges > 2) maybe_add_skip(0, n_edges - 1);

  // Params: 5 per edge (R, t̂) + relative scales sr[i]=s_i/s_0 for i>=1 (sr[0] fixed = 1).
  const int n_params = 5 * n_edges + (n_edges - 1);
  Eigen::VectorXd x(n_params);
  for (int i = 0; i < n_edges; ++i) PackEdgeParams(edges[static_cast<size_t>(i)], x, 5 * i);
  const double s0 = std::abs(edges[0].scale);
  for (int i = 1; i < n_edges; ++i)
    x[5 * n_edges + (i - 1)] = std::abs(edges[static_cast<size_t>(i)].scale) / s0;

  auto residuals = [&](const Eigen::VectorXd& p, Eigen::VectorXd& r) {
    std::vector<Soft2MotionEdge> cur = edges;
    for (int i = 0; i < n_edges; ++i) UnpackEdgeParams(p, 5 * i, cur[static_cast<size_t>(i)]);
    Eigen::VectorXd sr(n_edges);
    sr[0] = 1.0;
    for (int i = 1; i < n_edges; ++i) sr[i] = p[5 * n_edges + (i - 1)];

    size_t n_res = 0;
    for (const auto& c : consec) n_res += c.size() * 2;
    for (const auto& s : skips) n_res += s.corrs.size() * 2;
    r.resize(static_cast<Eigen::Index>(n_res));
    Eigen::Index row = 0;
    for (int i = 0; i < n_edges; ++i) {
      cv::Mat E = EssentialFromRt(cur[static_cast<size_t>(i)].R, cur[static_cast<size_t>(i)].t_unit);
      AppendSymResiduals(consec[static_cast<size_t>(i)], E, r, row);
    }
    for (const auto& s : skips) {
      cv::Mat Rsk, tsk;
      if (!ComposeSkipRtRel(cur, sr, s.i0, s.i1, Rsk, tsk)) continue;
      cv::Mat E = EssentialFromRt(Rsk, tsk);
      AppendSymResiduals(s.corrs, E, r, row);
    }
    if (row < r.size()) r.conservativeResize(row);
  };

  if (!SolveLm(n_params, residuals, x, max_iters)) return false;
  for (int i = 1; i < n_edges; ++i) {
    const double sr = x[5 * n_edges + (i - 1)];
    if (!std::isfinite(sr) || sr < 0.02 || sr > 50.0) return false;
  }

  out = edges;
  for (int i = 0; i < n_edges; ++i) {
    UnpackEdgeParams(x, 5 * i, out[static_cast<size_t>(i)]);
    // Paper: BA corrects rotation / translation *direction* only — keep metric scales.
    out[static_cast<size_t>(i)].scale = std::abs(edges[static_cast<size_t>(i)].scale);
    if (out[static_cast<size_t>(i)].t_unit.at<double>(2) < 0)
      out[static_cast<size_t>(i)].t_unit = -out[static_cast<size_t>(i)].t_unit;
  }
  return true;
}

bool RefineEpipolarTemporalBA(const Soft2MotionEdge& e01, const Soft2MotionEdge& e12,
                              const cv::Mat& K, Soft2MotionEdge& e01_out, Soft2MotionEdge& e12_out,
                              int max_iters) {
  // Keep the original 2-edge LM (free relative scale + single skip) — more reliable than
  // the generic N-edge path on the default SOFT2_BA_WINDOW=3 setting.
  if (K.empty() || e01.R.empty() || e12.R.empty()) return false;
  if (e01.pts_newer.size() < 8 || e12.pts_newer.size() < 8) return false;
  if (!(e01.scale > 1e-6) || !(e12.scale > 1e-6)) return false;

  cv::Mat Kinv = K.inv();
  std::vector<Corr> c01, c12;
  GatherInliers(e01.pts_newer, e01.pts_older, Kinv, cv::Mat(), c01);
  GatherInliers(e12.pts_newer, e12.pts_older, Kinv, cv::Mat(), c12);
  if (c01.size() < 8 || c12.size() < 8) return false;
  std::vector<Corr> c02 = ChainSkipAcross({e01, e12}, 0, 1, Kinv, /*max_px=*/3.0f);

  const double sr0 = e12.scale / e01.scale;
  Eigen::VectorXd x(11);
  PackEdgeParams(e01, x, 0);
  PackEdgeParams(e12, x, 5);
  x[10] = sr0;

  auto residuals = [&](const Eigen::VectorXd& p, Eigen::VectorXd& out_r) {
    Soft2MotionEdge a = e01, b = e12;
    UnpackEdgeParams(p, 0, a);
    UnpackEdgeParams(p, 5, b);
    const double sr = p[10];
    cv::Mat E01 = EssentialFromRt(a.R, a.t_unit);
    cv::Mat E12 = EssentialFromRt(b.R, b.t_unit);
    cv::Mat t02 = a.R * (sr * b.t_unit) + a.t_unit;
    const double n02 = cv::norm(t02);
    cv::Mat R02 = a.R * b.R;
    cv::Mat E02 =
        (n02 > 1e-12) ? EssentialFromRt(R02, t02 / n02) : EssentialFromRt(R02, a.t_unit);

    const Eigen::Index n =
        static_cast<Eigen::Index>((c01.size() + c12.size() + c02.size()) * 2);
    out_r.resize(n);
    Eigen::Index row = 0;
    AppendSymResiduals(c01, E01, out_r, row);
    AppendSymResiduals(c12, E12, out_r, row);
    if (!c02.empty()) AppendSymResiduals(c02, E02, out_r, row);
  };

  if (!SolveLm(11, residuals, x, max_iters)) return false;
  if (!std::isfinite(x[10]) || x[10] < 0.05 || x[10] > 20.0) return false;

  e01_out = e01;
  e12_out = e12;
  UnpackEdgeParams(x, 0, e01_out);
  UnpackEdgeParams(x, 5, e12_out);
  e01_out.scale = std::abs(e01.scale);
  e12_out.scale = std::abs(e12.scale);
  if (e01_out.t_unit.at<double>(2) < 0) e01_out.t_unit = -e01_out.t_unit;
  if (e12_out.t_unit.at<double>(2) < 0) e12_out.t_unit = -e12_out.t_unit;
  return true;
}

}  // namespace soft::motion
