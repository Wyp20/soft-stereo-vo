#include "soft/calib/kitti_calib.hpp"

#include <opencv2/core.hpp>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace soft::calib {
namespace {

cv::Mat ReadMatRequired(cv::FileStorage& fs, const char* key) {
  cv::Mat m = fs[key].mat();
  if (m.empty()) throw std::runtime_error(std::string("kittical missing matrix: ") + key);
  return m;
}

}  // namespace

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

KitticalCalib LoadKitticalYaml(const std::string& yaml_path) {
  cv::FileStorage fs(yaml_path, cv::FileStorage::READ);
  if (!fs.isOpened()) throw std::runtime_error("Cannot open kittical yaml: " + yaml_path);

  KitticalCalib out;
  out.yaml_path = yaml_path;
  out.image_width = static_cast<int>(fs["image_width"].real());
  out.image_height = static_cast<int>(fs["image_height"].real());
  out.stereo.P_left = ReadMatRequired(fs, "CAM1_P").clone();
  out.stereo.P_right = ReadMatRequired(fs, "CAM2_P").clone();
  if (out.stereo.P_left.type() != CV_64F) out.stereo.P_left.convertTo(out.stereo.P_left, CV_64F);
  if (out.stereo.P_right.type() != CV_64F) out.stereo.P_right.convertTo(out.stereo.P_right, CV_64F);

  cv::Mat R = ReadMatRequired(fs, "KITTI_TO_CAM1_R");
  cv::Mat t = ReadMatRequired(fs, "KITTI_TO_CAM1_T");
  if (R.type() != CV_64F) R.convertTo(R, CV_64F);
  if (t.type() != CV_64F) t.convertTo(t, CV_64F);
  out.T_kitti_from_cam1 = cv::Mat::eye(4, 4, CV_64F);
  R.copyTo(out.T_kitti_from_cam1(cv::Rect(0, 0, 3, 3)));
  t.copyTo(out.T_kitti_from_cam1(cv::Rect(3, 0, 1, 3)));
  fs.release();
  return out;
}

std::string ResolveKitticalYamlName(const std::string& seq_id) {
  // Upstream ships only two date-group files. Seq 03 has no dedicated yaml;
  // use 04_12 (same day cluster as mid sequences).
  if (seq_id == "00" || seq_id == "01" || seq_id == "02") return "lamor_00_02.yaml";
  return "lamor_04_12.yaml";
}

KitticalCalib LoadKitticalForSequence(const std::string& seq_id, const std::string& kittical_dir) {
  const std::string path = kittical_dir + "/" + ResolveKitticalYamlName(seq_id);
  return LoadKitticalYaml(path);
}

void AlignPosesCam1ToKitti(std::vector<cv::Mat>& poses_cam1, const cv::Mat& T_kitti_from_cam1) {
  if (T_kitti_from_cam1.empty() || poses_cam1.empty()) return;
  cv::Mat M = T_kitti_from_cam1.clone();
  if (M.type() != CV_64F) M.convertTo(M, CV_64F);
  cv::Mat Minv = M.inv();
  for (auto& T : poses_cam1) {
    if (T.empty()) continue;
    T = M * T * Minv;
  }
}

}  // namespace soft::calib
