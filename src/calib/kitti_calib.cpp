#include "soft/calib/kitti_calib.hpp"

#include <opencv2/core.hpp>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace soft::calib {

motion::StereoCalib LoadKittiCalib(const std::string& calib_txt_path) {
  std::ifstream in(calib_txt_path);
  if (!in) {
    throw std::runtime_error("Cannot open calib: " + calib_txt_path);
  }
  motion::StereoCalib out;
  out.P_left = cv::Mat::zeros(3, 4, CV_64F);
  out.P_right = cv::Mat::zeros(3, 4, CV_64F);
  std::string line;
  while (std::getline(in, line)) {
    if (line.size() < 3) continue;
    std::string tag = line.substr(0, 2);
    if (tag != "P0" && tag != "P1") continue;
    std::istringstream ss(line.substr(4));
    cv::Mat& P = (tag == "P0") ? out.P_left : out.P_right;
    for (int i = 0; i < 12; ++i) {
      double v = 0;
      ss >> v;
      P.at<double>(i / 4, i % 4) = v;
    }
  }
  return out;
}

}  // namespace soft::calib
