#include "soft/matching/mhpc.hpp"

#include <opencv2/imgproc.hpp>
#include <cmath>

namespace soft::matching {
namespace {

cv::Mat ToGray(const cv::Mat& img) {
  if (img.channels() == 1) return img;
  cv::Mat g;
  cv::cvtColor(img, g, cv::COLOR_BGR2GRAY);
  return g;
}

bool WarpedNccOk(const SoftPoint& a, const SoftPoint& b, const cv::Mat& ia, const cv::Mat& ib,
                 int half, double y_compress, double tol) {
  const int xa = static_cast<int>(std::lround(a.x));
  const int ya = static_cast<int>(std::lround(a.y));
  const int xb = static_cast<int>(std::lround(b.x));
  const int yb = static_cast<int>(std::lround(b.y));
  const int h = half;
  if (xa - h < 0 || ya - h < 0 || xb - h < 0 || yb - h < 0) return false;
  if (xa + h >= ia.cols || ya + h >= ia.rows || xb + h >= ib.cols || yb + h >= ib.rows)
    return false;
  cv::Mat patch_a = ia(cv::Range(ya - h, ya + h + 1), cv::Range(xa - h, xa + h + 1));
  cv::Mat patch_b = ib(cv::Range(yb - h, yb + h + 1), cv::Range(xb - h, xb + h + 1));
  // Compress rows of left patch as a cheap perspective stand-in for ground foreshortening.
  cv::Mat warped;
  cv::resize(patch_a, warped, patch_b.size(), 0, 0, cv::INTER_LINEAR);
  // Emphasize lower rows (near field) by blending with vertically scaled copy.
  cv::Mat scaled;
  cv::resize(patch_a, scaled,
             cv::Size(patch_a.cols, std::max(3, static_cast<int>(patch_a.rows * y_compress))), 0, 0,
             cv::INTER_AREA);
  cv::Mat scaled_pad = cv::Mat::zeros(patch_a.size(), patch_a.type());
  const int y0 = patch_a.rows - scaled.rows;
  scaled.copyTo(scaled_pad(cv::Range(std::max(0, y0), patch_a.rows), cv::Range::all()));
  cv::Mat mix;
  cv::addWeighted(warped, 0.5, scaled_pad, 0.5, 0, mix);
  if (mix.size() != patch_b.size()) cv::resize(mix, mix, patch_b.size());
  cv::Mat score;
  cv::matchTemplate(mix, patch_b, score, cv::TM_CCORR_NORMED);
  return score.at<float>(0, 0) > static_cast<float>(tol);
}

}  // namespace

void FilterGroundMatchesMhpc(std::vector<QuadMatch>& matches, const cv::Mat& img_left_t0,
                             const cv::Mat& img_right_t0, const MhpcParams& params) {
  if (matches.empty() || img_left_t0.empty() || img_right_t0.empty()) return;
  const cv::Mat L = ToGray(img_left_t0);
  const cv::Mat R = ToGray(img_right_t0);
  const double y_gate = params.ground_y_frac * L.rows;
  const int half = std::max(2, params.patch / 2);
  std::vector<QuadMatch> kept;
  kept.reserve(matches.size());
  for (const auto& m : matches) {
    if (m.left_t0.y < y_gate) {
      kept.push_back(m);
      continue;
    }
    if (WarpedNccOk(m.left_t0, m.right_t0, L, R, half, params.y_compress, params.ncc_tol))
      kept.push_back(m);
  }
  matches.swap(kept);
}

}  // namespace soft::matching
