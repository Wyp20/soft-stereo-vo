#include "soft/matching/circular_match.hpp"

namespace soft::matching {

std::vector<QuadMatch> CircularMatch(const SoftPointBank& /*left_t0*/,
                                     const SoftPointBank& /*right_t0*/,
                                     const SoftPointBank& /*right_t1*/,
                                     const SoftPointBank& /*left_t1*/,
                                     const MatchParams& /*params*/,
                                     const cv::Mat& /*img_left_t0*/,
                                     const cv::Mat& /*img_right_t0*/,
                                     const cv::Mat& /*img_right_t1*/,
                                     const cv::Mat& /*img_left_t1*/) {
  // TODO: bin search + circular consistency + NCC gating.
  return {};
}

}  // namespace soft::matching
