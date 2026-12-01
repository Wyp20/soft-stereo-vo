#include "soft/calib/kitti_calib.hpp"
#include "soft/features/detector.hpp"
#include "soft/io/kitti_io.hpp"
#include "soft/matching/circular_match.hpp"
#include "soft/motion/soft_motion.hpp"

#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <string>

static void usage() {
  std::cerr
      << "Usage: soft_kitti <sequence_dir> [out_poses.txt]\n"
      << "  sequence_dir e.g. /data/kitti/odometry/sequences/04\n"
      << "Stub driver: loads calib + lists frames; motion modules still TODO.\n";
}

int main(int argc, char** argv) {
  if (argc < 2) {
    usage();
    return 1;
  }
  cv::setNumThreads(4);

  const std::string seq = argv[1];
  const std::string out_poses = (argc >= 3) ? argv[2] : "poses.txt";

  auto calib = soft::calib::LoadKittiCalib(seq + "/calib.txt");
  auto paths = soft::io::ListKittiSequence(seq);
  std::cout << "soft_kitti: " << paths.left.size() << " frames from " << seq << "\n";
  std::cout << "P0(0,0)=" << calib.P_left.at<double>(0, 0)
            << " P1(0,3)=" << calib.P_right.at<double>(0, 3) << "\n";

  if (paths.left.empty()) {
    std::cerr << "No frames\n";
    return 2;
  }

  // Identity trajectory stub (modules not yet producing motion).
  std::vector<cv::Mat> poses(paths.left.size(), cv::Mat::eye(4, 4, CV_64F));
  soft::io::WriteKittiPoses(out_poses, poses);
  std::cout << "Wrote identity poses stub → " << out_poses
            << " (implement Detect/CircularMatch/EstimateDelta next)\n";
  return 0;
}
