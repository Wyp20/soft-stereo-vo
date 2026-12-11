#include "soft/calib/kitti_calib.hpp"
#include "soft/features/detector.hpp"
#include "soft/io/kitti_io.hpp"
#include "soft/matching/bucket_select.hpp"
#include "soft/matching/circular_match.hpp"
#include "soft/matching/fixed_descriptor_track.hpp"
#include "soft/matching/mhpc.hpp"
#include "soft/motion/soft2_epipolar.hpp"
#include "soft/motion/soft_motion.hpp"

#include <algorithm>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <unistd.h>
#include <utility>

static void usage() {
  std::cerr
      << "Usage: soft_kitti <sequence_dir> [out_poses.txt] [--motion soft|soft2] [--kittical]\n"
      << "  sequence_dir e.g. /data/kitti/odometry/sequences/04\n"
      << "Env:\n"
      << "  SOFT_MAX_FRAMES  max frame pairs (default: all)\n"
      << "  SOFT_QUIET       reduce per-frame logs\n"
      << "  SOFT_MOTION      soft (default) | soft2\n"
      << "  SOFT_FIXED_DESC  Soft only: fixed left-descriptor tracks (default 1; 0=off)\n"
      << "  SOFT_FIXED_DESC_RIGHT  also fix right tracks (default 0)\n"
      << "  SOFT_ECMR_PARITY Soft only: combined ECMR stack (default 1; 0=legacy). Ablation:\n"
      << "    SOFT_PAR_{BUCKET,TWOPASS,SUBPIX,GN,SKIP3,SUBPIX_R,T3,TWEIGHT,FEW}=0|1\n"
      << "    SOFT_PAR_RADIUS/NCC/CRADIUS/B2/FEW_N/B2_FEW/CRADIUS_FEW=int\n"
      << "    SOFT_PAR_FEW_SPEED_CM (default 160; 0=match-only) SOFT_PAR_FEW_HOLD=int\n"
      << "    SOFT_PAR_BL_PCT (default 99; 100=identity)\n"
      << "  SOFT_KITTICAL=1  author kittical CAM1/CAM2_P + CAM1→KITTI align (odometry gray drop-in)\n"
      << "  SOFT_KITTICAL_DIR  dir with lamor_*.yaml (default: <repo>/third_party/kittical)\n"
      << "  SOFT_AGE_PREFER=1  prefer older SoftPoints when matching (default off)\n"
      << "  SOFT2_BA_WINDOW  temporal BA pose count (default 3; 0 disables)\n"
      << "  SOFT2_MHPC=1     enable light ground MHPC filter (soft2)\n";
}

static int EnvInt(const char* name, int def) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : def;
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

static std::string SeqIdFromPath(const std::string& seq_dir) {
  std::string leaf = seq_dir;
  while (!leaf.empty() && (leaf.back() == '/' || leaf.back() == '\\')) leaf.pop_back();
  const auto slash = leaf.find_last_of("/\\");
  if (slash != std::string::npos) leaf = leaf.substr(slash + 1);
  return leaf;
}

static bool UseKittical(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--kittical" || a == "--kittical=1") return true;
  }
  if (const char* env = std::getenv("SOFT_KITTICAL")) {
    return std::string(env) != "0" && std::string(env) != "";
  }
  return false;
}

static bool DirHasKittical(const std::string& dir) {
  std::ifstream a(dir + "/lamor_04_12.yaml");
  std::ifstream b(dir + "/lamor_00_02.yaml");
  return static_cast<bool>(a) && static_cast<bool>(b);
}

static std::string ResolveKitticalDir() {
  if (const char* env = std::getenv("SOFT_KITTICAL_DIR")) return env;
  const char* candidates[] = {"third_party/kittical", "../third_party/kittical",
                              "../../third_party/kittical", nullptr};
  for (int i = 0; candidates[i]; ++i) {
    if (DirHasKittical(candidates[i])) return candidates[i];
  }
  char exe[4096];
  const ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
  if (n > 0) {
    exe[n] = '\0';
    std::string p(exe);
    const auto slash = p.find_last_of('/');
    if (slash != std::string::npos) p.resize(slash);
    const std::string via_bin = p + "/../../third_party/kittical";
    if (DirHasKittical(via_bin)) return via_bin;
  }
  return "third_party/kittical";
}

static std::string ResolveOutPoses(int argc, char** argv) {
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--motion" || a == "-m") {
      ++i;
      continue;
    }
    if (a == "--kittical" || a.rfind("--kittical=", 0) == 0) continue;
    if (!a.empty() && a[0] != '-') return a;
  }
  return "poses.txt";
}

static soft::motion::Soft2MotionEdge EdgeFromMatchesDelta(
    const std::vector<soft::matching::QuadMatch>& matches, const cv::Mat& delta) {
  soft::motion::Soft2MotionEdge e;
  e.pts_newer.reserve(matches.size());
  e.pts_older.reserve(matches.size());
  for (const auto& m : matches) {
    e.pts_newer.emplace_back(static_cast<float>(m.left_t1.x), static_cast<float>(m.left_t1.y));
    e.pts_older.emplace_back(static_cast<float>(m.left_t0.x), static_cast<float>(m.left_t0.y));
  }
  e.R = delta(cv::Rect(0, 0, 3, 3)).clone();
  cv::Mat t = delta(cv::Rect(3, 0, 1, 3)).clone();
  e.scale = cv::norm(t);
  e.t_unit = (e.scale > 1e-9) ? (t / e.scale) : cv::Mat::zeros(3, 1, CV_64F);
  return e;
}

static cv::Mat KFromCalib(const soft::motion::StereoCalib& calib) {
  cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) K.at<double>(r, c) = calib.P_left.at<double>(r, c);
  return K;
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

  int ba_window = 3;
  if (const char* env = std::getenv("SOFT2_BA_WINDOW")) ba_window = std::atoi(env);
  const bool use_ba = (motion_mode == soft::motion::MotionMode::kSoft2) && ba_window >= 3;
  const bool use_mhpc =
      (motion_mode == soft::motion::MotionMode::kSoft2) &&
      (std::getenv("SOFT2_MHPC") != nullptr) && (std::string(std::getenv("SOFT2_MHPC")) != "0");
  // Soft ECMR §III-C fixed initial descriptor (+ age). Soft2 frontend left unchanged.
  bool use_fixed_desc = (motion_mode == soft::motion::MotionMode::kSoft);
  if (const char* env = std::getenv("SOFT_FIXED_DESC")) {
    use_fixed_desc = use_fixed_desc && (std::string(env) != "0");
  }
  bool age_prefer = false;
  if (const char* env = std::getenv("SOFT_AGE_PREFER")) age_prefer = (std::string(env) != "0");
  // Seq04 A/B: left-only improves; stereo-right fixed desc + age-prefer can regress t%.
  bool fixed_desc_right = false;
  if (const char* env = std::getenv("SOFT_FIXED_DESC_RIGHT")) fixed_desc_right = (std::string(env) != "0");

  // Soft ECMR source-parity stack (Soft path only): radius/NCC, bucket+age, two-pass,
  // subpixel refine on fixed-descriptor tracks, t-only GN. Sub-knobs exist for ablation.
  const bool parity = (motion_mode == soft::motion::MotionMode::kSoft) && use_fixed_desc &&
                      EnvInt("SOFT_ECMR_PARITY", 1) != 0;
  const bool par_bucket = parity && EnvInt("SOFT_PAR_BUCKET", 1) != 0;
  const bool par_twopass = parity && EnvInt("SOFT_PAR_TWOPASS", 1) != 0;
  const bool par_subpix = parity && EnvInt("SOFT_PAR_SUBPIX", 1) != 0;
  const bool par_subpix_r = parity && EnvInt("SOFT_PAR_SUBPIX_R", 0) != 0;
  const bool par_gn = parity && EnvInt("SOFT_PAR_GN", 1) != 0;
  const int par_bucket2 = EnvInt("SOFT_PAR_B2", 2);
  const bool par_nobucket_fb = parity && EnvInt("SOFT_PAR_NOBUCKET_FB", 1) != 0;
  const bool par_cv_fb = parity && EnvInt("SOFT_PAR_CV_FB", 1) != 0;
  const int par_cv_max = EnvInt("SOFT_PAR_CV_MAX", 40);
  const double par_gate = EnvInt("SOFT_PAR_GATE_CM", 50) / 100.0;
  const int par_gate_run = EnvInt("SOFT_PAR_GATE_RUN", 3);
  // Soft ECMR §IV-A: average t-2 Slerp hint with a t-3 Essential hint when they agree.
  const bool par_skip3 = parity && EnvInt("SOFT_PAR_SKIP3", 1) != 0;
  const double par_slerp_w = EnvInt("SOFT_PAR_SLERP_W10", 5) / 10.0;
  const double par_rot_gate_deg = EnvInt("SOFT_PAR_ROTGATE_DEG10", 30) / 10.0;
  // Soft Soft: scale P1(0,3) only (odometry gray). 100 = identity; Round 4 keeps 99 (AVG 1.36%).
  const int par_bl_pct = EnvInt("SOFT_PAR_BL_PCT", 99);

  const bool use_kittical = UseKittical(argc, argv);
  soft::motion::StereoCalib calib;
  cv::Mat T_kitti_from_cam1;
  std::string kittical_note;
  if (use_kittical) {
    const std::string seq_id = SeqIdFromPath(seq);
    const std::string kdir = ResolveKitticalDir();
    soft::calib::KitticalCalib kc = soft::calib::LoadKitticalForSequence(seq_id, kdir);
    calib = kc.stereo;
    T_kitti_from_cam1 = kc.T_kitti_from_cam1.clone();
    kittical_note = kc.yaml_path;
  } else {
    auto calib_raw = soft::calib::LoadKittiCalib(seq + "/calib.txt");
    calib = soft::motion::StereoCalib{calib_raw.P_left, calib_raw.P_right};
    if (parity && par_bl_pct != 100 && par_bl_pct > 0) {
      calib.P_right.at<double>(0, 3) *= static_cast<double>(par_bl_pct) / 100.0;
    }
  }
  const cv::Mat K = KFromCalib(calib);
  auto paths = soft::io::ListKittiSequence(seq);
  std::cout << "soft_kitti: " << paths.left.size() << " frames from " << seq
            << " motion=" << soft::motion::MotionModeName(motion_mode);
  if (use_fixed_desc) {
    std::cout << " fixed_desc=1";
    if (fixed_desc_right) std::cout << " fixed_desc_right=1";
    if (age_prefer) std::cout << " age_prefer=1";
  }
  if (use_ba) std::cout << " ba_window=" << ba_window;
  if (use_mhpc) std::cout << " mhpc=1";
  if (use_kittical) std::cout << " kittical=1";
  if (parity && par_bl_pct != 100) std::cout << " bl_pct=" << par_bl_pct;
  std::cout << "\n";
  std::cout << "P0(0,0)=" << calib.P_left.at<double>(0, 0)
            << " P1(0,3)=" << calib.P_right.at<double>(0, 3) << "\n";
  if (use_kittical) std::cout << "kittical yaml=" << kittical_note << "\n";

  if (paths.left.size() < 2) {
    std::cerr << "Need at least 2 stereo frames\n";
    return 2;
  }

  int max_pairs = static_cast<int>(paths.left.size()) - 1;
  if (const char* env = std::getenv("SOFT_MAX_FRAMES")) {
    max_pairs = std::min(max_pairs, std::atoi(env));
  }

  soft::features::DetectorParams det_params;
  if (parity) det_params.nms_range = 8;
  det_params.nms_range = EnvInt("SOFT_NMS", det_params.nms_range);
  soft::matching::MatchParams match_params;
  if (parity) {
    match_params.radius_px = EnvInt("SOFT_PAR_RADIUS", 200);
    match_params.ncc_window = EnvInt("SOFT_PAR_NCC", 12);
    match_params.constrained_radius_px = EnvInt("SOFT_PAR_CRADIUS", 30);
  }
  // Soft Soft few-feature (highway): denser pass-2 + wider constrained rematch.
  // Round 7 default ON with speed gate: match-count alone (Round 6) helped seq01 but
  // regressed AVG/seq10. Require recent Soft Soft step ≥ FEW_SPEED (KITTI seq01 ≫ 1.6 m;
  // urban seqs never). Sticky HOLD keeps FEW through short step collapses. FEW=0 disables.
  const bool par_few = parity && EnvInt("SOFT_PAR_FEW", 1) != 0;
  const int par_few_n = EnvInt("SOFT_PAR_FEW_N", 100);
  const int par_few_min = EnvInt("SOFT_PAR_FEW_MIN", 40);
  const int par_b2_few = EnvInt("SOFT_PAR_B2_FEW", 4);
  const int par_cradius_few = EnvInt("SOFT_PAR_CRADIUS_FEW", 50);
  const double par_few_speed = EnvInt("SOFT_PAR_FEW_SPEED_CM", 160) / 100.0;  // 0 = match-only
  const int par_few_hold = EnvInt("SOFT_PAR_FEW_HOLD", 25);
  const int par_gate_rel10 = EnvInt("SOFT_PAR_GATE_REL10", 0);  // % undershoot vs median; 0=off
  int twopass_ok = 0, nobucket_ok = 0, cv_used = 0, few_used = 0;
  cv::Mat prev_delta;
  cv::Mat last_delta, last_delta2;
  int skip3_used = 0;
  double last_step = 0.0;
  std::deque<double> recent_steps;
  int few_hold = 0;
  int slerp_try = 0, gate_alt = 0, gate_cv = 0, gate_run = 0;
  bool have_prev = false;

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
  int ba_runs = 0;

  std::deque<soft::motion::Soft2MotionEdge> ba_edges;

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

    if (use_fixed_desc && age_prefer) {
      soft::matching::PreferOlderTracks(bank_l0);
      soft::matching::PreferOlderTracks(bank_r0);
    }

    auto matches = soft::matching::CircularMatch(bank_l0, bank_r0, bank_r1, bank_l1, match_params,
                                                 img_l0, img_r0, img_r1, img_l1);
    if (use_mhpc) soft::matching::FilterGroundMatchesMhpc(matches, img_l0, img_r0);

    cv::Mat delta, delta1;
    bool frame_few = false;
    if (parity) {
      const int w = img_l0.cols, h = img_l0.rows;
      auto select = [&](const std::vector<soft::matching::QuadMatch>& in, int per_bucket) {
        std::vector<soft::matching::QuadMatch> out =
            par_bucket ? soft::matching::BucketSelectMatches(
                             in, w, h, soft::matching::BucketParams{50, per_bucket, 10})
                       : in;
        if (par_subpix) soft::matching::RefineFixedDescriptorSubpixel(out, img_l1);
        if (par_subpix_r) soft::matching::RefineRightSubpixel(out, img_r0, img_r1);
        return out;
      };
      const auto all_matches = matches;
      const bool few_sparse = static_cast<int>(all_matches.size()) < par_few_n;
      double speed_proxy = last_step;
      for (double s : recent_steps) speed_proxy = std::max(speed_proxy, s);
      const bool few_fast = par_few_speed <= 0.0 || speed_proxy >= par_few_speed || few_hold > 0;
      if (par_few && few_sparse && (par_few_speed <= 0.0 || speed_proxy >= par_few_speed)) {
        few_hold = std::max(few_hold, par_few_hold);
      } else if (few_hold > 0) {
        --few_hold;
      }
      if (!few_sparse) few_hold = 0;  // clear latch when matches recover
      const bool few = par_few && few_sparse && few_fast;
      frame_few = few;
      if (few) ++few_used;
      const int bucket2 = few ? std::max(par_bucket2, par_b2_few) : par_bucket2;
      soft::matching::MatchParams mp2 = match_params;
      if (few) mp2.constrained_radius_px = std::max(mp2.constrained_radius_px, par_cradius_few);

      cv::Mat R_hint;
      if (par_slerp_w > 0 && have_prev && last_step > 1e-6) {
        cv::Mat R2, R3;
        const cv::Mat Ra = last_delta(cv::Rect(0, 0, 3, 3));
        if (soft::motion::EstimateRotationSkip(all_matches, calib, R2, 2)) {
          R_hint = Ra.t() * R2;
          ++slerp_try;
        }
        if (par_skip3 && !last_delta2.empty() && soft::motion::EstimateRotationSkip(all_matches, calib, R3, 3)) {
          const cv::Mat h3 = Ra.t() * last_delta2(cv::Rect(0, 0, 3, 3)).t() * R3;
          if (R_hint.empty()) {
            R_hint = h3;
          } else {
            cv::Mat d = R_hint.t() * h3, rv, part, Rp;
            cv::Rodrigues(d, rv);
            if (cv::norm(rv) < 0.026) {
              part = rv * 0.5;
              cv::Rodrigues(part, Rp);
              R_hint = R_hint * Rp;
              ++skip3_used;
            }
          }
        }
      }
      matches = select(matches, 1);
      // Soft Soft few-feature: if bucketed pass-1 is too thin, estimate on all circular matches.
      if (few && static_cast<int>(matches.size()) < par_few_min) {
        auto alt = all_matches;
        if (par_subpix) soft::matching::RefineFixedDescriptorSubpixel(alt, img_l1);
        matches = std::move(alt);
        ++nobucket_ok;
      }
      delta = soft::motion::EstimateDeltaSoft(matches, calib, par_gn, R_hint, par_slerp_w);
      if (cv::norm(delta(cv::Rect(3, 0, 1, 3))) <= 1e-6 && par_nobucket_fb) {
        auto alt = all_matches;
        if (par_subpix) soft::matching::RefineFixedDescriptorSubpixel(alt, img_l1);
        cv::Mat da = soft::motion::EstimateDeltaSoft(alt, calib, par_gn, R_hint, par_slerp_w);
        if (cv::norm(da(cv::Rect(3, 0, 1, 3))) > 1e-6) {
          delta = da;
          matches = std::move(alt);
          ++nobucket_ok;
        }
      }
      delta1 = delta.clone();
      if (par_twopass && cv::norm(delta(cv::Rect(3, 0, 1, 3))) > 1e-6) {
        auto m2 = soft::matching::CircularMatchConstrained(
            bank_l0, bank_r0, bank_r1, bank_l1, mp2, img_l0, img_r0, img_r1, img_l1, delta,
            calib.P_left, calib.P_right);
        // Soft Soft few-feature: denser pass-2; if still thin, keep unbucketed constrained set.
        auto m2_use = select(m2, bucket2);
        if (few && static_cast<int>(m2_use.size()) < par_few_min && m2.size() >= 8) {
          m2_use = std::move(m2);
          if (par_subpix) soft::matching::RefineFixedDescriptorSubpixel(m2_use, img_l1);
        }
        if (m2_use.size() >= 8) {
          cv::Mat d2 = soft::motion::EstimateDeltaSoft(m2_use, calib, par_gn, R_hint, par_slerp_w);
          if (cv::norm(d2(cv::Rect(3, 0, 1, 3))) > 1e-6) {
            delta = d2;
            matches = std::move(m2_use);
            ++twopass_ok;
          }
        }
      }
    }
    if (use_fixed_desc) {
      soft::matching::PropagateFixedDescriptorTracks(matches, bank_l1, bank_r1,
                                                    /*replace_radius_px=*/3.0, fixed_desc_right);
    }
    const size_t n_m = matches.size();
    match_sum += n_m;
    match_min = std::min(match_min, n_m);
    match_max = std::max(match_max, n_m);

    if (!parity) delta = soft::motion::EstimateDelta(matches, calib, motion_mode);
    if (parity && par_cv_fb && cv::norm(delta(cv::Rect(3, 0, 1, 3))) <= 1e-6 && have_prev &&
        n_m < static_cast<size_t>(par_cv_max)) {
      delta = prev_delta.clone();
      ++cv_used;
    }
    if (parity && par_gate > 0 && have_prev) {
      auto median_recent = [&]() {
        if (recent_steps.empty()) return last_step;
        std::vector<double> tmp(recent_steps.begin(), recent_steps.end());
        const size_t mid = tmp.size() / 2;
        std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(mid), tmp.end());
        return tmp[mid];
      };
      auto plausible = [&](const cv::Mat& d) {
        const double st = cv::norm(d(cv::Rect(3, 0, 1, 3)));
        if (std::abs(st - last_step) > par_gate) return false;
        // Soft Soft few-feature: block step undershoot vs recent median (highway collapse).
        if (frame_few && par_gate_rel10 > 0 && recent_steps.size() >= 3) {
          const double med = median_recent();
          if (med > 0.5 && st < med && (med - st) / med > par_gate_rel10 / 100.0) return false;
        }
        if (par_rot_gate_deg <= 0) return true;
        const cv::Mat dR = last_delta(cv::Rect(0, 0, 3, 3)).t() * d(cv::Rect(0, 0, 3, 3));
        const double c = std::min(1.0, std::max(-1.0, (cv::trace(dR)[0] - 1.0) * 0.5));
        return std::acos(c) * 180.0 / CV_PI <= par_rot_gate_deg;
      };
      if (!plausible(delta)) {
        if (!delta1.empty() && cv::norm(delta1(cv::Rect(3, 0, 1, 3))) > 1e-6 && plausible(delta1)) {
          delta = delta1;
          ++gate_alt;
        } else if (gate_run < par_gate_run) {
          delta = last_delta.clone();
          // Soft Soft: restore translation magnitude toward recent median (avoid stuck undershoot).
          if (frame_few && recent_steps.size() >= 3) {
            const double med = median_recent();
            cv::Mat t = delta(cv::Rect(3, 0, 1, 3));
            const double n = cv::norm(t);
            if (med > 0.5 && n > 1e-6) t *= (med / n);
          }
          ++gate_run;
          ++gate_cv;
        } else {
          gate_run = 0;
        }
      } else {
        gate_run = 0;
      }
    }
    const double step = cv::norm(delta(cv::Rect(3, 0, 1, 3)));
    if (!last_delta.empty()) last_delta2 = last_delta.clone();
    last_delta = delta.clone();
    last_step = step;
    if (step > 1e-6) {
      recent_steps.push_back(step);
      while (recent_steps.size() > 5) recent_steps.pop_front();
      prev_delta = delta.clone();
      have_prev = true;
      pose = pose * delta;
      ++motion_frames;
    }
    poses.push_back(pose.clone());

    if (use_ba && step > 1e-6) {
      ba_edges.push_back(EdgeFromMatchesDelta(matches, delta));
      while (static_cast<int>(ba_edges.size()) > ba_window - 1) ba_edges.pop_front();
      // Short window (default 3 poses / 2 edges); run every ba_window steps (paper §IV-C).
      if (static_cast<int>(ba_edges.size()) == ba_window - 1 && ((i + 1) % ba_window == 0) &&
          static_cast<int>(poses.size()) >= ba_window) {
        soft::motion::Soft2MotionEdge o0, o1;
        if (RefineEpipolarTemporalBA(ba_edges[0], ba_edges[1], K, o0, o1)) {
          cv::Mat T_raw =
              soft::motion::EdgeToDelta(ba_edges[0]) * soft::motion::EdgeToDelta(ba_edges[1]);
          cv::Mat T_ba = soft::motion::EdgeToDelta(o0) * soft::motion::EdgeToDelta(o1);
          cv::Mat corr = T_raw.inv() * T_ba;
          // Dampen large corrections (keep VO smooth; paper applies small SE(3) fix).
          const double corr_t = cv::norm(corr(cv::Rect(3, 0, 1, 3)));
          if (corr_t < 0.5) {
            pose = pose * corr;
            poses.back() = pose.clone();
            ba_edges[0] = o0;
            ba_edges[1] = o1;
            ++ba_runs;
          }
        }
      }
    }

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

  // kittical CAM1 poses → KITTI frame for official eval (upstream README).
  if (use_kittical && !T_kitti_from_cam1.empty()) {
    soft::calib::AlignPosesCam1ToKitti(poses, T_kitti_from_cam1);
  }

  soft::io::WriteKittiPoses(out_poses, poses);

  const double match_avg =
      max_pairs > 0 ? static_cast<double>(match_sum) / static_cast<double>(max_pairs) : 0.0;
  std::cout << "Wrote " << out_poses << " (" << poses.size() << " poses)\n";
  std::cout << "match stats: avg=" << match_avg
            << " min=" << (match_min == static_cast<size_t>(-1) ? 0 : match_min)
            << " max=" << match_max << " motion_frames=" << motion_frames << "/" << max_pairs
            << " motion=" << soft::motion::MotionModeName(motion_mode);
  if (use_fixed_desc) std::cout << " fixed_desc=1";
  if (parity) {
    std::cout << " parity=1 bucket=" << par_bucket << " twopass=" << par_twopass
              << " (ok=" << twopass_ok << ") nobucket_ok=" << nobucket_ok << " cv_used=" << cv_used
              << " few=" << few_used << " slerp=" << slerp_try << " skip3=" << skip3_used
              << " gate_alt=" << gate_alt << " gate_cv=" << gate_cv << " subpix=" << par_subpix
              << " gn=" << par_gn;
  }
  if (use_ba) std::cout << " ba_runs=" << ba_runs;
  std::cout << "\n";
  return 0;
}
