#pragma once

#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <vector>

namespace soft {

enum class FeatureClass : std::uint8_t {
  kBlobMax = 0,
  kBlobMin = 1,
  kCornerMax = 2,
  kCornerMin = 3,
};

struct SoftPoint {
  double x{0};
  double y{0};
  double strength{0};
  int age{0};
  FeatureClass cls{FeatureClass::kBlobMax};
  Eigen::Matrix<double, 24, 1> pattern{Eigen::Matrix<double, 24, 1>::Zero()};
  // Position one frame earlier on a propagated fixed-descriptor track (Soft only).
  double prev_x{0};
  double prev_y{0};
  bool has_prev{false};
  double prev2_x{0};
  double prev2_y{0};
  bool has_prev2{false};
};

using SoftPointSet = std::vector<SoftPoint>;
/// Four class buckets: blob+/blob-/corner+/corner-
using SoftPointBank = std::array<SoftPointSet, 4>;

using Pose4d = Eigen::Matrix4d;

}  // namespace soft
