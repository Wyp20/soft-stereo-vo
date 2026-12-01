#include "soft/matching/circular_match.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace soft::matching {
namespace {

cv::Mat ToGray(const cv::Mat& img) {
  if (img.channels() == 1) return img;
  cv::Mat g;
  cv::cvtColor(img, g, cv::COLOR_BGR2GRAY);
  return g;
}

int ClampBin(int v, int n) { return std::min(std::max(v, 0), n - 1); }

/// bins[class * xbins * ybins + y * xbins + x] → indices into softPoints of that class
std::vector<std::vector<int>> BuildBins(const SoftPointSet& points, int xbins, int ybins,
                                        int bin_size) {
  std::vector<std::vector<int>> bins(static_cast<size_t>(xbins * ybins));
  for (int i = 0; i < static_cast<int>(points.size()); ++i) {
    int xb = ClampBin(static_cast<int>(points[i].x) / bin_size, xbins);
    int yb = ClampBin(static_cast<int>(points[i].y) / bin_size, ybins);
    bins[static_cast<size_t>(yb * xbins + xb)].push_back(i);
  }
  return bins;
}

std::tuple<int, int, int> SearchMatch(const SoftPoint& query, const SoftPointSet& candidates,
                                      const std::vector<std::vector<int>>& bins, int xbins,
                                      int ybins, const MatchParams& params) {
  const int r = params.radius_px;
  const int x0 = ClampBin(static_cast<int>(query.x - r) / params.bin_size, xbins);
  const int x1 = ClampBin(static_cast<int>(query.x + r) / params.bin_size, xbins);
  const int y0 = ClampBin(static_cast<int>(query.y - r) / params.bin_size, ybins);
  const int y1 = ClampBin(static_cast<int>(query.y + r) / params.bin_size, ybins);

  double best = std::numeric_limits<double>::infinity();
  int best_i = -1, best_in_bin = -1, best_bin = -1;
  const double r2 = static_cast<double>(r) * r;

  for (int yb = y0; yb <= y1; ++yb) {
    for (int xb = x0; xb <= x1; ++xb) {
      const int bin_id = yb * xbins + xb;
      const auto& cell = bins[static_cast<size_t>(bin_id)];
      for (int k = 0; k < static_cast<int>(cell.size()); ++k) {
        const int idx = cell[static_cast<size_t>(k)];
        const SoftPoint& c = candidates[static_cast<size_t>(idx)];
        const double dx = c.x - query.x;
        const double dy = c.y - query.y;
        if (dx * dx + dy * dy > r2) continue;
        const double diff = (c.pattern - query.pattern).lpNorm<1>();
        if (diff < best) {
          best = diff;
          best_i = idx;
          best_in_bin = k;
          best_bin = bin_id;
        }
      }
    }
  }
  if (best_i < 0 || best > params.pattern_l1_tol) return {-1, -1, -1};
  return {best_i, best_in_bin, best_bin};
}

bool NccOk(const SoftPoint& a, const SoftPoint& b, const cv::Mat& ia, const cv::Mat& ib,
           int win, double tol) {
  const int xa = static_cast<int>(std::lround(a.x));
  const int ya = static_cast<int>(std::lround(a.y));
  const int xb = static_cast<int>(std::lround(b.x));
  const int yb = static_cast<int>(std::lround(b.y));
  if (xa - win < 0 || ya - win < 0 || xb - win < 0 || yb - win < 0) return false;
  if (xa + win >= ia.cols || ya + win >= ia.rows || xb + win >= ib.cols || yb + win >= ib.rows)
    return false;
  cv::Mat t1 = ia(cv::Range(ya - win, ya + win + 1), cv::Range(xa - win, xa + win + 1));
  cv::Mat t2 = ib(cv::Range(yb - win, yb + win + 1), cv::Range(xb - win, xb + win + 1));
  cv::Mat score;
  cv::matchTemplate(t1, t2, score, cv::TM_CCORR_NORMED);
  return score.at<float>(0, 0) > static_cast<float>(tol);
}

bool QuadNcc(const QuadMatch& q, const cv::Mat& L0, const cv::Mat& R0, const cv::Mat& R1,
             const cv::Mat& L1, const MatchParams& p) {
  return NccOk(q.left_t0, q.right_t0, L0, R0, p.ncc_window, p.ncc_tol) &&
         NccOk(q.right_t0, q.right_t1, R0, R1, p.ncc_window, p.ncc_tol) &&
         NccOk(q.right_t1, q.left_t1, R1, L1, p.ncc_window, p.ncc_tol) &&
         NccOk(q.left_t1, q.left_t0, L1, L0, p.ncc_window, p.ncc_tol);
}

}  // namespace

std::vector<QuadMatch> CircularMatch(const SoftPointBank& left_t0, const SoftPointBank& right_t0,
                                     const SoftPointBank& right_t1, const SoftPointBank& left_t1,
                                     const MatchParams& params, const cv::Mat& img_left_t0,
                                     const cv::Mat& img_right_t0, const cv::Mat& img_right_t1,
                                     const cv::Mat& img_left_t1) {
  CV_Assert(!img_left_t0.empty());
  const int width = img_left_t0.cols;
  const int height = img_left_t0.rows;
  const int xbins = std::max(1, (width + params.bin_size - 1) / params.bin_size);
  const int ybins = std::max(1, (height + params.bin_size - 1) / params.bin_size);
  const double r2 = static_cast<double>(params.radius_px) * params.radius_px;

  const cv::Mat L0 = ToGray(img_left_t0);
  const cv::Mat R0 = ToGray(img_right_t0);
  const cv::Mat R1 = ToGray(img_right_t1);
  const cv::Mat L1 = ToGray(img_left_t1);

  std::vector<QuadMatch> matches;

  for (int cls = 0; cls < 4; ++cls) {
    auto bins_r0 = BuildBins(right_t0[static_cast<size_t>(cls)], xbins, ybins, params.bin_size);
    auto bins_r1 = BuildBins(right_t1[static_cast<size_t>(cls)], xbins, ybins, params.bin_size);
    auto bins_l1 = BuildBins(left_t1[static_cast<size_t>(cls)], xbins, ybins, params.bin_size);

    const SoftPointSet& L0pts = left_t0[static_cast<size_t>(cls)];
    const SoftPointSet& R0pts = right_t0[static_cast<size_t>(cls)];
    const SoftPointSet& R1pts = right_t1[static_cast<size_t>(cls)];
    const SoftPointSet& L1pts = left_t1[static_cast<size_t>(cls)];

    for (const SoftPoint& pL0 : L0pts) {
      int i_r0, k_r0, b_r0;
      std::tie(i_r0, k_r0, b_r0) =
          SearchMatch(pL0, R0pts, bins_r0, xbins, ybins, params);
      if (i_r0 < 0) continue;
      if (std::abs(pL0.y - R0pts[static_cast<size_t>(i_r0)].y) > params.stereo_y_tol) continue;

      int i_r1, k_r1, b_r1;
      std::tie(i_r1, k_r1, b_r1) =
          SearchMatch(R0pts[static_cast<size_t>(i_r0)], R1pts, bins_r1, xbins, ybins, params);
      if (i_r1 < 0) continue;

      int i_l1, k_l1, b_l1;
      std::tie(i_l1, k_l1, b_l1) =
          SearchMatch(R1pts[static_cast<size_t>(i_r1)], L1pts, bins_l1, xbins, ybins, params);
      if (i_l1 < 0) continue;
      if (std::abs(R1pts[static_cast<size_t>(i_r1)].y - L1pts[static_cast<size_t>(i_l1)].y) >
          params.stereo_y_tol)
        continue;

      const SoftPoint& pL1 = L1pts[static_cast<size_t>(i_l1)];
      const double dx = pL1.x - pL0.x;
      const double dy = pL1.y - pL0.y;
      const double pattern_diff = (pL1.pattern - pL0.pattern).lpNorm<1>();
      // Close the circle: pattern + temporal distance (squared vs radius²).
      if (pattern_diff > params.pattern_l1_tol || dx * dx + dy * dy > r2 * 4.0) continue;

      QuadMatch q;
      q.left_t0 = pL0;
      q.right_t0 = R0pts[static_cast<size_t>(i_r0)];
      q.right_t1 = R1pts[static_cast<size_t>(i_r1)];
      q.left_t1 = pL1;
      if (!QuadNcc(q, L0, R0, R1, L1, params)) continue;

      matches.push_back(q);
      // Remove used candidates from bins (swap-erase by bin slot).
      auto erase_at = [](std::vector<int>& cell, int slot) {
        if (slot < 0 || slot >= static_cast<int>(cell.size())) return;
        cell[static_cast<size_t>(slot)] = cell.back();
        cell.pop_back();
      };
      erase_at(bins_r0[static_cast<size_t>(b_r0)], k_r0);
      erase_at(bins_r1[static_cast<size_t>(b_r1)], k_r1);
      erase_at(bins_l1[static_cast<size_t>(b_l1)], k_l1);
    }
  }
  return matches;
}

}  // namespace soft::matching
