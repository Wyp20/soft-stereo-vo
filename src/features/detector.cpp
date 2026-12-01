#include "soft/features/detector.hpp"

namespace soft::features {

SoftPointBank Detect(const cv::Mat& /*image*/, const DetectorParams& /*params*/) {
  // TODO: SOFT blob/corner kernels + NMS + Sobel pattern descriptors.
  return {};
}

}  // namespace soft::features
