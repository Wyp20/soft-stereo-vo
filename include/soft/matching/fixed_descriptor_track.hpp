#pragma once

#include "soft/common/types.hpp"
#include "soft/matching/circular_match.hpp"

#include <vector>

namespace soft::matching {

/// Soft ECMR §III-C: after a successful circular match, keep the *initial*
/// descriptor on the newer SoftPoints and bump age. Nearby fresh detections in
/// the t1 banks are replaced so the next frame matches against the fixed pattern
/// (limits appearance drift vs refreshing the descriptor each frame).
///
/// Default Soft driver tracks the **left** camera only (`track_right=false`);
/// fixing right descriptors was neutral/worse on seq04 A/B.
///
/// @param replace_radius_px  suppress fresh detections within this radius (px)
/// @param track_right        also rewrite right_t1 banks (off by default in Soft)
void PropagateFixedDescriptorTracks(const std::vector<QuadMatch>& matches,
                                    SoftPointBank& bank_left_t1,
                                    SoftPointBank& bank_right_t1,
                                    double replace_radius_px = 3.0,
                                    bool track_right = false);

/// Prefer older SoftPoints first so long-lived fixed-descriptor tracks claim
/// candidates before age-0 detections (lightweight age-aware selection).
void PreferOlderTracks(SoftPointBank& bank);

/// Soft ECMR §III-C: refine left_t1 to subpixel vs the fixed left_t0 pattern
/// (Sobel-domain 24-sample L1, ±search + parabolic fit). Soft path only.
void RefineFixedDescriptorSubpixel(std::vector<QuadMatch>& matches, const cv::Mat& img_left_t1,
                                   int search_radius_px = 1);

/// Same refinement for right_t0 / right_t1 against the fixed left_t0 pattern in the right images.
void RefineRightSubpixel(std::vector<QuadMatch>& matches, const cv::Mat& img_right_t0,
                         const cv::Mat& img_right_t1, int search_radius_px = 1);

}  // namespace soft::matching
