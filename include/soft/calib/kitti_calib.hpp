#pragma once

#include "soft/motion/soft_motion.hpp"
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace soft::calib {

/// Load KITTI sequences/*/calib.txt → left/right 3x4 projection matrices.
motion::StereoCalib LoadKittiCalib(const std::string& calib_txt_path);

/// Author [kittical](https://bitbucket.org/unizg-fer-lamor/kittical) YAML (CAM1/CAM2).
/// Drop-in on odometry gray (no raw re-rectify); Soft Soft opt-in via SOFT_KITTICAL.
struct KitticalCalib {
  motion::StereoCalib stereo;  ///< CAM1_P / CAM2_P (rectified in CAM1 frame).
  cv::Mat T_kitti_from_cam1;   ///< 4x4 KITTI_TO_CAM1 (pose frame align).
  std::string yaml_path;
  int image_width{0};
  int image_height{0};
};

/// Parse lamor_*.yaml → projection matrices + KITTI↔CAM1 transform.
KitticalCalib LoadKitticalYaml(const std::string& yaml_path);

/// Map KITTI odometry sequence id ("00"…"10") → vendored yaml basename.
/// 00–02 → lamor_00_02.yaml; 03–10 → lamor_04_12.yaml (03 has no dedicated file).
std::string ResolveKitticalYamlName(const std::string& seq_id);

/// Load from directory containing lamor_*.yaml (default: third_party/kittical).
KitticalCalib LoadKitticalForSequence(const std::string& seq_id, const std::string& kittical_dir);

/// Apply KITTI = KITTI_TO_CAM1 * ODOM_cam1 * CAM1_TO_KITTI to each 4x4 pose.
void AlignPosesCam1ToKitti(std::vector<cv::Mat>& poses_cam1, const cv::Mat& T_kitti_from_cam1);

}  // namespace soft::calib
