#include "soft/features/detector.hpp"

#include <opencv2/imgproc.hpp>
#include <cmath>

namespace soft::features {
namespace {

bool IsExtremumInNeighborhood(const cv::Mat& img, double val, bool want_max, int x, int y,
                              int half) {
  const int x0 = std::max(0, x - half);
  const int y0 = std::max(0, y - half);
  const int x1 = std::min(img.cols, x + half);
  const int y1 = std::min(img.rows, y + half);
  if (x1 <= x0 || y1 <= y0) return false;
  cv::Mat roi = img(cv::Range(y0, y1), cv::Range(x0, x1));
  double mn = 0, mx = 0;
  cv::minMaxLoc(roi, &mn, &mx);
  return want_max ? (mx <= val + 1e-6) : (mn >= val - 1e-6);
}

void FillPattern(SoftPoint& pt, const cv::Mat& sobel) {
  const int x = static_cast<int>(std::lround(pt.x));
  const int y = static_cast<int>(std::lround(pt.y));
  auto at = [&](int yy, int xx) -> double {
    yy = std::min(std::max(yy, 0), sobel.rows - 1);
    xx = std::min(std::max(xx, 0), sobel.cols - 1);
    return sobel.at<float>(yy, xx);
  };
  // 24-sample Soft-style ring on Sobel magnitude (same layout as community SOFT-VO).
  pt.pattern << at(y - 5, x - 1), at(y - 5, x + 1), at(y - 3, x - 5), at(y - 3, x - 3),
      at(y - 3, x - 1), at(y - 3, x + 1), at(y - 3, x + 3), at(y - 3, x + 5), at(y - 1, x - 3),
      at(y - 1, x - 1), at(y - 1, x + 1), at(y - 1, x + 3), at(y + 1, x - 3), at(y + 1, x - 1),
      at(y + 1, x + 1), at(y + 1, x + 3), at(y + 3, x - 5), at(y + 3, x - 3), at(y + 3, x - 1),
      at(y + 3, x + 1), at(y + 3, x + 3), at(y - 3, x + 5), at(y + 5, x - 1), at(y + 5, x + 1);
}

SoftPointSet BuildClass(const std::vector<cv::Point>& locs, const cv::Mat& response,
                        const cv::Mat& sobel, FeatureClass cls) {
  SoftPointSet out;
  out.reserve(locs.size());
  for (const auto& p : locs) {
    SoftPoint sp;
    sp.x = p.x;
    sp.y = p.y;
    sp.strength = response.at<float>(p.y, p.x);
    sp.cls = cls;
    FillPattern(sp, sobel);
    if (sp.pattern.norm() == 0.0) continue;
    out.push_back(sp);
  }
  return out;
}

}  // namespace

SoftPointBank Detect(const cv::Mat& image, const DetectorParams& params) {
  CV_Assert(!image.empty());
  cv::Mat bgr;
  if (image.channels() == 1) {
    cv::cvtColor(image, bgr, cv::COLOR_GRAY2BGR);
  } else {
    bgr = image;
  }

  cv::Mat blob_k =
      (cv::Mat_<double>(5, 5) << -1, -1, -1, -1, -1, -1, 1, 1, 1, -1, -1, 1, 8, 1, -1, -1, 1, 1, 1,
       -1, -1, -1, -1, -1, -1) /
      25.0;
  cv::Mat corner_k =
      (cv::Mat_<double>(5, 5) << -1, -1, 0, 1, 1, -1, -1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, -1, -1, 1,
       1, 0, -1, -1) /
      25.0;

  cv::Mat blob, corner, sobel;
  cv::filter2D(bgr, blob, CV_32F, blob_k);
  cv::cvtColor(blob, blob, cv::COLOR_BGR2GRAY);
  cv::filter2D(bgr, corner, CV_32F, corner_k);
  cv::cvtColor(corner, corner, cv::COLOR_BGR2GRAY);
  cv::Sobel(bgr, sobel, CV_32F, 1, 1, 3);
  cv::cvtColor(sobel, sobel, cv::COLOR_BGR2GRAY);

  const int box = std::max(5, params.nms_range);
  std::vector<cv::Point> blob_max, blob_min, corner_max, corner_min;

  for (int y = box; y + box < blob.rows; y += box) {
    for (int x = box; x + box < blob.cols; x += box) {
      cv::Mat blob_box = blob(cv::Range(y, y + box), cv::Range(x, x + box));
      cv::Mat corner_box = corner(cv::Range(y, y + box), cv::Range(x, x + box));
      double bmin, bmax, cmin, cmax;
      cv::Point bmin_i, bmax_i, cmin_i, cmax_i;
      cv::minMaxLoc(blob_box, &bmin, &bmax, &bmin_i, &bmax_i);
      cv::minMaxLoc(corner_box, &cmin, &cmax, &cmin_i, &cmax_i);
      bmax_i.x += x;
      bmax_i.y += y;
      bmin_i.x += x;
      bmin_i.y += y;
      cmax_i.x += x;
      cmax_i.y += y;
      cmin_i.x += x;
      cmin_i.y += y;
      if (IsExtremumInNeighborhood(blob, bmax, true, bmax_i.x, bmax_i.y, box))
        blob_max.push_back(bmax_i);
      if (IsExtremumInNeighborhood(blob, bmin, false, bmin_i.x, bmin_i.y, box))
        blob_min.push_back(bmin_i);
      if (IsExtremumInNeighborhood(corner, cmax, true, cmax_i.x, cmax_i.y, box))
        corner_max.push_back(cmax_i);
      if (IsExtremumInNeighborhood(corner, cmin, false, cmin_i.x, cmin_i.y, box))
        corner_min.push_back(cmin_i);
    }
  }

  SoftPointBank bank;
  bank[0] = BuildClass(blob_max, blob, sobel, FeatureClass::kBlobMax);
  bank[1] = BuildClass(blob_min, blob, sobel, FeatureClass::kBlobMin);
  bank[2] = BuildClass(corner_max, corner, sobel, FeatureClass::kCornerMax);
  bank[3] = BuildClass(corner_min, corner, sobel, FeatureClass::kCornerMin);
  return bank;
}

}  // namespace soft::features
