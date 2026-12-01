#include "soft/calib/kitti_calib.hpp"
#include "soft/features/detector.hpp"
#include "soft/io/kitti_io.hpp"
#include "soft/matching/circular_match.hpp"
#include "soft/motion/soft_motion.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <utility>

static void usage() {
  std::cerr
      << "Usage: soft_kitti <sequence_dir> [out_poses.txt] [--motion soft|soft2]\n"
      << "  sequence_dir e.g. /data/kitti/odometry/sequences/04\n"
      << "Env:\n"
      << "  SOFT_MAX_FRAMES  max frame pairs (default: all)\n"
      << "  SOFT_QUIET       reduce per-frame logs\n"
      << "  SOFT_MOTION      soft (default) | soft2\n";
}

static bool Quiet() { return std::getenv("SOFT_QUIET") != nullptr; }

static size_t CountBank(const soft::SoftPointBank& bank) {
  size_t n = 0;
  for (const auto& s : bank) n += s.size();
  return n;
}

static soft::motion::MotionMode ResolveMotionMode(int argc, char** argv) {
  for (int i = 1; i + 1 < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--motion" || a == "-m") return soft::motion::ParseMotionMode(argv[i + 1]);
  }
  if (const char* env = std::getenv("SOFT_MOTION")) return soft::motion::ParseMotionMode(env);
  return soft::motion::MotionMode::kSoft;
}

static std::string ResolveOutPoses(int argc, char** argv) {
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--motion" || a == "-m") {
      ++i;
      continue;
    }
    if (!a.empty() && a[0] != '-') return a;
  }
  return "poses.txt";
}

int main(int argc, char** argv) {
  if (argc < 2) {
    usage();
    return 1;
  }
  cv::setNumThreads(4);

  const std::string seq = argv[1];
  const std::string out_poses = ResolveOutPoses(argc, argv);
  const soft::motion::MotionMode motion_mode = ResolveMotionMode(argc, argv);

  auto calib_raw = soft::calib::LoadKittiCalib(seq + "/calib.txt");
  soft::motion::StereoCalib calib{calib_raw.P_left, calib_raw.P_right};
  auto paths = soft::io::ListKittiSequence(seq);
  std::cout << "soft_kitti: " << paths.left.size() << " frames from " << seq
            << " motion=" << soft::motion::MotionModeName(motion_mode) << "\n";
  std::cout << "P0(0,0)=" << calib.P_left.at<double>(0, 0)
            << " P1(0,3)=" << calib.P_right.at<double>(0, 3) << "\n";

  if (paths.left.size() < 2) {
    std::cerr << "Need at least 2 stereo frames\n";
    return 2;
  }

  int max_pairs = static_cast<int>(paths.left.size()) - 1;
  if (const char* env = std::getenv("SOFT_MAX_FRAMES")) {
    max_pairs = std::min(max_pairs, std::atoi(env));
  }

  soft::features::DetectorParams det_params;
  soft::matching::MatchParams match_params;

  cv::Mat img_l0 = cv::imread(paths.left[0], cv::IMREAD_COLOR);
  cv::Mat img_r0 = cv::imread(paths.right[0], cv::IMREAD_COLOR);
  if (img_l0.empty() || img_r0.empty()) {
    std::cerr << "Failed to read frame 0\n";
    return 3;
  }
  soft::SoftPointBank bank_l0 = soft::features::Detect(img_l0, det_params);
  soft::SoftPointBank bank_r0 = soft::features::Detect(img_r0, det_params);

  std::vector<cv::Mat> poses;
  poses.reserve(paths.left.size());
  cv::Mat pose = cv::Mat::eye(4, 4, CV_64F);
  poses.push_back(pose.clone());

  size_t match_sum = 0;
  size_t match_min = static_cast<size_t>(-1);
  size_t match_max = 0;
  int motion_frames = 0;

  for (int i = 0; i < max_pairs; ++i) {
    cv::Mat img_l1 = cv::imread(paths.left[static_cast<size_t>(i + 1)], cv::IMREAD_COLOR);
    cv::Mat img_r1 = cv::imread(paths.right[static_cast<size_t>(i + 1)], cv::IMREAD_COLOR);
    if (img_l1.empty() || img_r1.empty()) {
      std::cerr << "Empty image at frame " << (i + 1) << "\n";
      poses.push_back(pose.clone());
      img_l0 = img_l1;
      img_r0 = img_r1;
      continue;
    }

    soft::SoftPointBank bank_l1 = soft::features::Detect(img_l1, det_params);
    soft::SoftPointBank bank_r1 = soft::features::Detect(img_r1, det_params);

    auto matches = soft::matching::CircularMatch(bank_l0, bank_r0, bank_r1, bank_l1, match_params,
                                                 img_l0, img_r0, img_r1, img_l1);
    const size_t n_m = matches.size();
    match_sum += n_m;
    match_min = std::min(match_min, n_m);
    match_max = std::max(match_max, n_m);

    cv::Mat delta = soft::motion::EstimateDelta(matches, calib, motion_mode);
    const double step = cv::norm(delta(cv::Rect(3, 0, 1, 3)));
    if (step > 1e-6) {
      pose = pose * delta;
      ++motion_frames;
    }
    poses.push_back(pose.clone());

    if (!Quiet() || (i % 50 == 0)) {
      std::cout << "frame " << i << "/" << max_pairs << " matches=" << n_m
                << " feats_l1=" << CountBank(bank_l1) << " step=" << step
                << " t=[" << pose.at<double>(0, 3) << "," << pose.at<double>(1, 3) << ","
                << pose.at<double>(2, 3) << "]\n";
    }

    bank_l0 = std::move(bank_l1);
    bank_r0 = std::move(bank_r1);
    img_l0 = std::move(img_l1);
    img_r0 = std::move(img_r1);
  }

  while (poses.size() < paths.left.size()) poses.push_back(pose.clone());

  soft::io::WriteKittiPoses(out_poses, poses);

  const double match_avg =
      max_pairs > 0 ? static_cast<double>(match_sum) / static_cast<double>(max_pairs) : 0.0;
  std::cout << "Wrote " << out_poses << " (" << poses.size() << " poses)\n";
  std::cout << "match stats: avg=" << match_avg
            << " min=" << (match_min == static_cast<size_t>(-1) ? 0 : match_min)
            << " max=" << match_max << " motion_frames=" << motion_frames << "/" << max_pairs
            << " motion=" << soft::motion::MotionModeName(motion_mode) << "\n";
  return 0;
}
