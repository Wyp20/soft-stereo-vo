#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace soft::io {

struct SequencePaths {
  std::vector<std::string> left;
  std::vector<std::string> right;
  std::vector<double> timestamps;
};

SequencePaths ListKittiSequence(const std::string& sequence_dir);

void WriteKittiPoses(const std::string& path, const std::vector<cv::Mat>& poses_4x4);

}  // namespace soft::io
