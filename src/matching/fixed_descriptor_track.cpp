#include "soft/matching/fixed_descriptor_track.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace soft::matching {
namespace {

void SuppressNear(SoftPointSet& pts, double x, double y, double r) {
  const double r2 = r * r;
  SoftPointSet kept;
  kept.reserve(pts.size());
  for (const SoftPoint& p : pts) {
    const double dx = p.x - x;
    const double dy = p.y - y;
    if (dx * dx + dy * dy > r2) kept.push_back(p);
  }
  pts.swap(kept);
}

void InjectTracked(SoftPointBank& bank, SoftPoint pt, double replace_r) {
  const size_t cls = static_cast<size_t>(pt.cls);
  if (cls >= bank.size()) return;
  SuppressNear(bank[cls], pt.x, pt.y, replace_r);
  bank[cls].push_back(std::move(pt));
}

float SampleSobel(const cv::Mat& sobel, double x, double y) {
  const int x0 = static_cast<int>(std::floor(x));
  const int y0 = static_cast<int>(std::floor(y));
  const int x1 = x0 + 1;
  const int y1 = y0 + 1;
  if (x0 < 0 || y0 < 0 || x1 >= sobel.cols || y1 >= sobel.rows) return 0.f;
  const float ax = static_cast<float>(x - x0);
  const float ay = static_cast<float>(y - y0);
  const float v00 = sobel.at<float>(y0, x0);
  const float v10 = sobel.at<float>(y0, x1);
  const float v01 = sobel.at<float>(y1, x0);
  const float v11 = sobel.at<float>(y1, x1);
  return (1.f - ax) * (1.f - ay) * v00 + ax * (1.f - ay) * v10 + (1.f - ax) * ay * v01 +
         ax * ay * v11;
}

void SamplePattern(Eigen::Matrix<double, 24, 1>& pattern, const cv::Mat& sobel, double x,
                   double y) {
  auto at = [&](double dy, double dx) -> double {
    return static_cast<double>(SampleSobel(sobel, x + dx, y + dy));
  };
  pattern << at(-5, -1), at(-5, 1), at(-3, -5), at(-3, -3), at(-3, -1), at(-3, 1), at(-3, 3),
      at(-3, 5), at(-1, -3), at(-1, -1), at(-1, 1), at(-1, 3), at(1, -3), at(1, -1), at(1, 1),
      at(1, 3), at(3, -5), at(3, -3), at(3, -1), at(3, 1), at(3, 3), at(-3, 5), at(5, -1),
      at(5, 1);
}

double PatternL1(const Eigen::Matrix<double, 24, 1>& a, const Eigen::Matrix<double, 24, 1>& b) {
  return (a - b).lpNorm<1>();
}

bool ParabolaPeak(double ym1, double y0, double yp1, double& offset) {
  const double denom = ym1 - 2.0 * y0 + yp1;
  if (std::abs(denom) < 1e-12) {
    offset = 0.0;
    return false;
  }
  offset = 0.5 * (ym1 - yp1) / denom;
  if (offset < -1.0 || offset > 1.0) {
    offset = 0.0;
    return false;
  }
  return true;
}

}  // namespace

void PropagateFixedDescriptorTracks(const std::vector<QuadMatch>& matches,
                                    SoftPointBank& bank_left_t1,
                                    SoftPointBank& bank_right_t1,
                                    double replace_radius_px /*=3.0*/,
                                    bool track_right /*=false*/) {
  for (const QuadMatch& m : matches) {
    SoftPoint left = m.left_t1;
    // Keep the descriptor from the older occurrence (track start / prior hop).
    left.pattern = m.left_t0.pattern;
    left.age = m.left_t0.age + 1;
    left.cls = m.left_t0.cls;
    left.prev_x = m.left_t0.x;
    left.prev_y = m.left_t0.y;
    left.has_prev = true;
    left.has_prev2 = m.left_t0.has_prev;
    left.prev2_x = m.left_t0.prev_x;
    left.prev2_y = m.left_t0.prev_y;
    InjectTracked(bank_left_t1, std::move(left), replace_radius_px);

    if (!track_right) continue;
    SoftPoint right = m.right_t1;
    right.pattern = m.right_t0.pattern;
    right.age = m.right_t0.age + 1;
    right.cls = m.right_t0.cls;
    InjectTracked(bank_right_t1, std::move(right), replace_radius_px);
  }
}

void PreferOlderTracks(SoftPointBank& bank) {
  for (SoftPointSet& pts : bank) {
    std::stable_sort(pts.begin(), pts.end(), [](const SoftPoint& a, const SoftPoint& b) {
      if (a.age != b.age) return a.age > b.age;
      return a.strength > b.strength;
    });
  }
}

namespace {

cv::Mat SobelOf(const cv::Mat& img) {
  cv::Mat bgr;
  if (img.channels() == 1) {
    cv::cvtColor(img, bgr, cv::COLOR_GRAY2BGR);
  } else {
    bgr = img;
  }
  cv::Mat sobel;
  cv::Sobel(bgr, sobel, CV_32F, 1, 1, 3);
  cv::cvtColor(sobel, sobel, cv::COLOR_BGR2GRAY);
  return sobel;
}

/// Integer search +-r around (x,y) for the min pattern L1 to `fixed`, then parabola per axis.
void RefineOne(const cv::Mat& sobel, const Eigen::Matrix<double, 24, 1>& fixed, int r, double& x,
               double& y) {
  Eigen::Matrix<double, 24, 1> cand;
  const int cx = static_cast<int>(std::lround(x));
  const int cy = static_cast<int>(std::lround(y));
  double best = std::numeric_limits<double>::infinity();
  int best_x = cx, best_y = cy;
  for (int dy = -r; dy <= r; ++dy) {
    for (int dx = -r; dx <= r; ++dx) {
      SamplePattern(cand, sobel, cx + dx, cy + dy);
      const double cost = PatternL1(cand, fixed);
      if (cost < best) {
        best = cost;
        best_x = cx + dx;
        best_y = cy + dy;
      }
    }
  }
  SamplePattern(cand, sobel, best_x - 1, best_y);
  const double cxm = PatternL1(cand, fixed);
  SamplePattern(cand, sobel, best_x, best_y);
  const double c00 = PatternL1(cand, fixed);
  SamplePattern(cand, sobel, best_x + 1, best_y);
  const double cxp = PatternL1(cand, fixed);
  SamplePattern(cand, sobel, best_x, best_y - 1);
  const double cym = PatternL1(cand, fixed);
  SamplePattern(cand, sobel, best_x, best_y + 1);
  const double cyp = PatternL1(cand, fixed);
  double ox = 0.0, oy = 0.0;
  // Cost is minimised, so fit the parabola on the negated cost.
  ParabolaPeak(-cxm, -c00, -cxp, ox);
  ParabolaPeak(-cym, -c00, -cyp, oy);
  x = static_cast<double>(best_x) + ox;
  y = static_cast<double>(best_y) + oy;
}

}  // namespace

void RefineFixedDescriptorSubpixel(std::vector<QuadMatch>& matches, const cv::Mat& img_left_t1,
                                   int search_radius_px /*=1*/) {
  if (matches.empty() || img_left_t1.empty() || search_radius_px < 0) return;
  const cv::Mat sobel = SobelOf(img_left_t1);
  for (QuadMatch& m : matches)
    RefineOne(sobel, m.left_t0.pattern, search_radius_px, m.left_t1.x, m.left_t1.y);
}

void RefineRightSubpixel(std::vector<QuadMatch>& matches, const cv::Mat& img_right_t0,
                         const cv::Mat& img_right_t1, int search_radius_px /*=1*/) {
  if (matches.empty() || search_radius_px < 0) return;
  const cv::Mat s0 = SobelOf(img_right_t0);
  const cv::Mat s1 = SobelOf(img_right_t1);
  for (QuadMatch& m : matches) {
    RefineOne(s0, m.left_t0.pattern, search_radius_px, m.right_t0.x, m.right_t0.y);
    RefineOne(s1, m.left_t0.pattern, search_radius_px, m.right_t1.x, m.right_t1.y);
  }
}

}  // namespace soft::matching
