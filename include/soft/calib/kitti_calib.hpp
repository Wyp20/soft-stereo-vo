#pragma once

#include "soft/motion/soft_motion.hpp"
#include <string>

namespace soft::calib {

/// Load KITTI sequences/*/calib.txt → left/right 3x4 projection matrices.
motion::StereoCalib LoadKittiCalib(const std::string& calib_txt_path);

}  // namespace soft::calib
