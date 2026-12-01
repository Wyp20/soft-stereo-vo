#include "soft/io/kitti_io.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace soft::io {

SequencePaths ListKittiSequence(const std::string& sequence_dir) {
  SequencePaths out;
  const std::string times_path = sequence_dir + "/times.txt";
  std::ifstream times(times_path);
  if (!times) {
    throw std::runtime_error("Cannot open " + times_path);
  }
  std::string line;
  while (std::getline(times, line)) {
    if (line.empty()) continue;
    out.timestamps.push_back(std::stod(line));
  }
  out.left.resize(out.timestamps.size());
  out.right.resize(out.timestamps.size());
  for (size_t i = 0; i < out.timestamps.size(); ++i) {
    std::ostringstream ss;
    ss << std::setfill('0') << std::setw(6) << i;
    out.left[i] = sequence_dir + "/image_0/" + ss.str() + ".png";
    out.right[i] = sequence_dir + "/image_1/" + ss.str() + ".png";
  }
  return out;
}

void WriteKittiPoses(const std::string& path, const std::vector<cv::Mat>& poses_4x4) {
  std::ofstream ofs(path);
  if (!ofs) {
    throw std::runtime_error("Cannot write poses: " + path);
  }
  ofs << std::setprecision(9);
  for (const auto& T : poses_4x4) {
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 4; ++c) {
        if (r || c) ofs << ' ';
        ofs << T.at<double>(r, c);
      }
    }
    ofs << '\n';
  }
}

}  // namespace soft::io
