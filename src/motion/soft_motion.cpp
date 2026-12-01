#include "soft/motion/soft_motion.hpp"

namespace soft::motion {

cv::Mat EstimateDelta(const std::vector<matching::QuadMatch>& /*matches*/,
                      const StereoCalib& /*calib*/) {
  // TODO: essential-matrix rotation + stereo-scaled translation (SOFT).
  return cv::Mat::eye(4, 4, CV_64F);
}

}  // namespace soft::motion
