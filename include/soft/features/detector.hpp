#pragma once

#include "soft/common/types.hpp"
#include <opencv2/core.hpp>

namespace soft::features {

struct DetectorParams {
  int nms_range{15};
};

/// Detect blob/corner SoftPoints on a BGR or gray image (SOFT-style filters).
SoftPointBank Detect(const cv::Mat& image, const DetectorParams& params = {});

}  // namespace soft::features
