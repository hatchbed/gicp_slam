// Copyright 2026 Hatchbed L.L.C.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//    * Redistributions of source code must retain the above copyright
//      notice, this list of conditions and the following disclaimer.
//
//    * Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//
//    * Neither the name of the copyright holder nor the names of its
//      contributors may be used to endorse or promote products derived from
//      this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include <gicp_slam/parameters.h>

#include <cmath>

#include <boost/math/distributions/chi_squared.hpp>

namespace gicp_slam {

void GicpSlamParams::rebuildMahalThreshold() {
    const int dof = general.mode_3d ? 6 : 3;
    boost::math::chi_squared chi_dist(dof);
    mahal_threshold_ = boost::math::quantile(chi_dist, slam.odom_mahal_confidence);
}

void GicpSlamParams::rebuildCovScale(double pos_scale, double rot_scale) {
    cov_scale_ <<
        std::sqrt(pos_scale),
        std::sqrt(pos_scale),
        std::sqrt(pos_scale),
        std::sqrt(rot_scale),
        std::sqrt(rot_scale),
        std::sqrt(rot_scale);
}

void GicpSlamParams::rebuildCovNoiseFloor(double floor_m, double floor_deg) {
    const double rad_per_deg = M_PI / 180.0;
    cov_noise_floor_ <<
        std::pow(floor_m, 2),
        std::pow(floor_m, 2),
        std::pow(floor_m, 2),
        std::pow(floor_deg * rad_per_deg, 2),
        std::pow(floor_deg * rad_per_deg, 2),
        std::pow(floor_deg * rad_per_deg, 2);
}

void GicpSlamParams::declareGeneralParams(hatchbed_common::ParamHandler& params) {
    std::string mode_str = "2d";
    params.param(&mode_str, "mode", std::string("2d"),
                 "SLAM mode: '2d' (x, y, yaw) or '3d' (all 6 DOF)").declare();
    general.mode_3d = (mode_str == "3d");

    params.param(&general.base_frame, "base_frame", std::string("base_link"),
                 "Robot base frame").declare();
    params.param(&general.map_frame,  "map_frame",  std::string("map"),
                 "Map frame").declare();
    params.param(&general.odom_frame, "odom_frame", std::string("odom"),
                 "Odometry frame").declare();
    params.param(&general.map_path, "map_path", std::string("/tmp/gicp_slam_map"),
                 "File path prefix for map save/load").declare();
    params.param(&general.diagnostic_path, "diagnostic_path", std::string(""),
                 "If non-empty, append one row of per-scan lidar-odometry "
                 "diagnostics (timing, quality, innovation vs dead-reckoning, gate "
                 "outcome) to this CSV file for offline load-level analysis.")
                 .declare();
    params.param(&general.deskew, "deskew", false,
                 "Enable per-point motion deskewing using the dead-reckoning pose buffer. "
                 "Requires a uint32 't' field (nanosecond offset from scan start) in the "
                 "incoming PointCloud2, as produced by the Ouster driver.").dynamic().declare();
    params.param(&general.localization_only, "localization_only", false,
                 "Start in localization-only mode: map nodes are locked static on init "
                 "and no new permanent nodes are added.").declare();
    params.param(&general.frame_min_distance, "frame_min_distance", 0.1,
                 "Minimum XY travel [m] between frames merged into the local map")
                 .min(0.0).max(5.0).dynamic().declare();
    params.param(&general.frame_min_angle, "frame_min_angle", 0.524,
                 "Minimum rotation [rad] between frames merged into the local map")
                 .min(0.0).max(M_PI).dynamic().declare();
    params.param(&general.node_travel_distance, "node_travel_distance", 3.0,
                 "Max XY travel from the last node before a new graph node is created [m]. "
                 "Upper bound on node spacing; measured in the continuous odom frame so it "
                 "is unaffected by anchor moves (failure resets / rotation refreshes).")
                 .min(0.1).max(20.0).dynamic().declare();
    params.param(&general.node_min_travel_distance, "node_min_travel_distance", 1.0,
                 "Min XY travel since the last leaf reset for a node to be worth creating [m]. "
                 "A node is cut at node_travel_distance only after at least this much travel, "
                 "and a failure reset finalizes its leaf into a seam node only if the leaf's "
                 "non-smeared travel reached this; shorter leaves are discarded. Must be < "
                 "node_travel_distance.")
                 .min(0.0).max(20.0).dynamic().declare();
    params.param(&general.leaf_require_registration, "leaf_require_registration", true,
                 "Only accumulate frames into the leaf submap whose pose came from a passed "
                 "GICP registration, so the submap stays non-smeared (no dead-reckoned frames). "
                 "On failure the leaf stops growing (coverage gap) instead of accumulating "
                 "smeared frames; makes the failure-seam node min-travel test meaningful.")
                 .dynamic().declare();
    params.param(&general.node_travel_angle, "node_travel_angle", 0.5,
                 "Accumulated rotation since the last anchor build that triggers an "
                 "in-place single-frame anchor refresh [rad]. Restores registration "
                 "overlap during in-place turning without moving the anchor origin or "
                 "creating a graph node (nodes stay travel-distance based).")
                 .min(0.05).max(3.14159).dynamic().declare();
    params.param(&general.tf_publish_rate, "tf_publish_rate", 10.0,
                 "Rate [Hz] at which the map->odom TF is broadcast")
                 .min(1.0).max(200.0).declare();
    params.param(&general.tf_future_tolerance, "tf_future_tolerance", 0.5,
                 "How far ahead [s] the periodic map->odom TF is stamped. Lets consumers "
                 "look up the transform at the newest odom time even if a broadcast is "
                 "delayed by executor or CPU starvation. Keep it above the longest "
                 "expected gap between broadcasts.")
                 .min(0.0).max(5.0).declare();
    params.param(&general.compute_threads, "compute_threads", 4,
                 "Max threads for TBB parallel compute (preprocessing, registration, BEV). "
                 "Distinct from the fixed-role coordination threads (odom, graph, LC, recovery).")
                 .min(1).max(64).declare();
}

void GicpSlamParams::declareOdometryParams(hatchbed_common::ParamHandler& params) {
    params.param(&odom.gicp_max_iterations, "gicp_max_iterations", 20,
                 "Max iterations per GICP call (LC and init)")
                 .min(1).max(200).dynamic().declare();
    params.param(&odom.max_iter, "odom_max_iter", 10,
                 "Max GICP iterations for odom registration (warm-start; fewer needed than LC)")
                 .min(1).max(200).dynamic().declare();
    params.param(&odom.gicp_max_correspondence, "gicp_max_correspondence", 1.0,
                 "Max correspondence distance for GICP [m]")
                 .min(0.01).max(10.0).dynamic().declare();
    params.param(&odom.two_stage_fallback, "odom_two_stage_fallback", true,
                 "On odom quality-gate failure, retry with a coarse-then-fine GICP pass "
                 "before counting the scan as failed (recovers marginal-overlap matches)")
                 .dynamic().declare();
    params.param(&odom.seam_repair, "odom_seam_repair", true,
                 "At a failure-triggered anchor reset, register the current scan against "
                 "the retained last-good frame to recover the drift dead-reckoned over "
                 "the failure window; corrects the graph odometry edge only (the odom "
                 "output stays continuous)")
                 .dynamic().declare();
    params.param(&odom.coarse_cell_size, "odom_coarse_cell_size", 2.0,
                 "Coarse anchor GaussianVoxelMap cell size for the odom fallback [m]")
                 .min(0.1).max(5.0).declare();
    params.param(&odom.coarse_corr_dist, "odom_coarse_corr_dist", 3.0,
                 "Coarse correspondence distance for the odom fallback [m]")
                 .min(0.1).max(20.0).dynamic().declare();
    params.param(&odom.coarse_max_iter, "odom_coarse_max_iter", 15,
                 "Max GICP iterations for the coarse stage of the odom fallback")
                 .min(1).max(100).dynamic().declare();
    params.param(&odom.pose_buffer_max_age, "pose_buffer_max_age", 30.0,
                 "Seconds of dead-reckoning history retained in the pose buffer. "
                 "A larger window prevents aged-out trigger scans from injecting "
                 "anchor-reset jumps under CPU load.")
                 .min(1.0).max(300.0).declare();
    params.param(&odom.anchor_cell_size, "odom_anchor_cell_size", 0.3,
                 "GaussianVoxelMap cell size for odom registration [m]")
                 .min(0.01).max(5.0).declare();
    params.param(&odom.anchor_voxel_size, "odom_anchor_voxel_size", 0.1,
                 "Voxel downsample resolution for raw frame before building odom anchor [m]")
                 .min(0.01).max(2.0).declare();
    params.param(&odom.anchor_knn, "odom_anchor_knn", 20,
                 "KNN neighbors for odom anchor covariance estimation")
                 .min(1).max(50).declare();
    params.param(&odom.frame_voxel_size, "odom_frame_voxel_size", 0.0,
                 "Voxel downsample resolution for current frame before GICP [m], 0 = disabled")
                 .min(0.0).max(2.0).declare();
    params.param(&odom.frame_knn, "odom_frame_knn", 10,
                 "KNN neighbors for frame covariance estimation; 0 skips KNN and uses "
                 "odom_frame_cov_floor * I (P2D-NDT style)")
                 .min(0).max(30).declare();
    params.param(&odom.frame_cov_floor, "odom_frame_cov_floor", 0.01,
                 "Isotropic source covariance floor [m^2] applied when odom_frame_knn = 0")
                 .min(0.0).max(1.0).declare();
}

void GicpSlamParams::declareSlamParams(hatchbed_common::ParamHandler& params) {
    params.param(&slam.map_voxel_size, "slam_map_voxel_size", 0.1,
                 "Leaf voxelmap cell size for SLAM node accumulation [m]")
                 .min(0.01).max(1.0).declare();
    params.param(&slam.map_cell_size, "slam_map_cell_size", 0.3,
                 "GaussianVoxelMap cell size for SLAM node registration [m]")
                 .min(0.01).max(5.0).declare();
    params.param(&slam.frame_voxel_size, "slam_frame_voxel_size", 0.05,
                 "Voxel downsample resolution applied to each frame before leaf map insertion "
                 "[m]; min_sq_dist_in_cell is set to slam_frame_voxel_size^2")
                 .min(0.001).max(1.0).declare();
    params.param(&slam.map_knn, "slam_map_knn", 10,
                 "KNN neighbors for SLAM node covariance estimation in extractSourceCloud")
                 .min(1).max(50).declare();

    params.param(&slam.odom_min_inlier_percent, "odom_min_inlier_percent", 80.0,
                 "Min GICP inlier percent for lidar odometry quality gate")
                 .min(0.0).max(100.0).dynamic().declare();
    params.param(&slam.max_condition_number, "max_condition_number", 1000.0,
                 "Max H condition number for lidar odometry quality gate")
                 .min(1.0).max(1e9).dynamic().declare();
    params.param(&slam.max_consecutive_failures, "max_consecutive_failures", 5,
                 "Consecutive GICP quality gate failures before anchor reset")
                 .min(1).max(50).dynamic().declare();
    params.param(&slam.odom_mahal_confidence, "mahal_confidence", 0.99,
                 "Target confidence level [0.0, 1.0] for the Mahalanobis distance gate. "
                 "Determines the probability threshold for rejecting GICP poses that deviate too "
                 "far from the dead-reckoning prediction.")
                 .min(0.001).max(0.9999).callback([this](double) {
                      rebuildMahalThreshold();
                  }).declare();
    params.param(&slam.cov_scale_position, "cov_scale_position", 100.0,
                 "Heuristic positional covariance scale to account for correlations")
                 .min(1.0).max(10000.0).callback([this](double value) {
                      rebuildCovScale(value, slam.cov_scale_rotation);
                  }).declare();
    params.param(&slam.cov_scale_rotation, "cov_scale_rotation", 10.0,
                 "Heuristic rotational covariance scale to account for correlations")
                 .min(1.0).max(10000.0).callback([this](double value) {
                      rebuildCovScale(slam.cov_scale_position, value);
                  }).declare();
    params.param(&slam.cov_noise_floor_m, "cov_noise_floor_m", 0.01,
                 "Minimum positional uncertainty in meters added to GICP-based edge covariance")
                 .min(0.0).max(1.0).callback([this](double value) {
                      rebuildCovNoiseFloor(value, slam.cov_noise_floor_deg);
                  }).declare();
    params.param(&slam.cov_noise_floor_deg, "cov_noise_floor_deg", 0.05,
                 "Minimum angular uncertainty in degrees added to GICP-based edge covariance")
                 .min(0.0).max(10.0).callback([this](double value) {
                      rebuildCovNoiseFloor(slam.cov_noise_floor_m, value);
                  }).declare();
    params.param(&slam.lc_search_radius, "lc_search_radius", 10.0,
                 "XY radius for loop closure candidate search [m]")
                 .min(0.5).max(100.0).dynamic().declare();
    params.param(&slam.lc_min_inlier_percent, "lc_min_inlier_percent", 80.0,
                 "Minimum GICP inlier percent for an accepted loop closure match")
                 .min(0.0).max(100.0).dynamic().declare();
    params.param(&slam.lc_attempt_trans_threshold, "lc_attempt_trans_threshold", 1.0,
                 "Min translation change [m] in initial guess before retrying a "
                 "failed loop closure between the same node pair")
                 .min(0.1).max(20.0).dynamic().declare();
    params.param(&slam.lc_attempt_rot_threshold, "lc_attempt_rot_threshold", 0.5,
                 "Min rotation change [rad] in initial guess before retrying a "
                 "failed loop closure between the same node pair")
                 .min(0.01).max(M_PI).dynamic().declare();
    params.param(&slam.lc_max_heading_correction, "lc_max_heading_correction", 0.26,
                 "Max relative-heading correction [rad] an accepted loop closure may "
                 "introduce vs the graph-pose initial guess. Odom heading is trusted, "
                 "so a larger correction marks a high-inlier wrong match. <=0 disables.")
                 .min(0.0).max(M_PI).dynamic().declare();
    params.param(&slam.lc_max_trans_correction, "lc_max_trans_correction", 0.0,
                 "Max translation correction [m] an accepted loop closure may introduce "
                 "vs the graph-pose initial guess. <=0 disables.")
                 .min(0.0).max(50.0).dynamic().declare();
    params.param(&slam.lc_coarse_cell_size, "lc_coarse_cell_size", 1.0,
                 "Coarse loop closure GaussianVoxelMap cell size [m]")
                 .min(0.1).max(5.0).declare();
    params.param(&slam.lc_coarse_corr_dist, "lc_coarse_corr_dist", 3.0,
                 "Coarse loop closure max correspondence distance [m]")
                 .min(0.1).max(20.0).declare();
    params.param(&slam.lc_coarse_max_iter, "lc_coarse_max_iter", 15,
                 "Coarse loop closure max GICP iterations")
                 .min(1).max(100).declare();
    params.param(&slam.lc_coarse_min_inlier_percent, "lc_coarse_min_inlier_percent", 80.0,
                 "Min inlier percent for coarse loop closure stage to pass")
                 .min(0.0).max(100.0).declare();

    params.param(&slam.ceres_max_iterations, "ceres_max_iterations", 100,
                 "Max Ceres solver iterations per optimization call")
                 .min(1).max(1000).dynamic().declare();
    params.param(&slam.max_temp_nodes, "max_temp_nodes", 20,
                 "Max temporary nodes kept in localization-only mode")
                 .min(2).max(500).dynamic().declare();
    params.param(&slam.map_publish_voxel_size, "map_publish_voxel_size", 0.0,
                 "Voxel filter resolution [m] applied to the merged map cloud before "
                 "publishing; 0 = disabled").min(0.0).max(10.0).declare();

    rebuildMahalThreshold();
    rebuildCovScale(slam.cov_scale_position, slam.cov_scale_rotation);
    rebuildCovNoiseFloor(slam.cov_noise_floor_m, slam.cov_noise_floor_deg);
}

void GicpSlamParams::declareBevParams(hatchbed_common::ParamHandler& params) {
    params.param(&init.bev.min_z, "bev_min_z", -1e9,
                 "Points with z below this value (in base_link frame) are excluded from "
                 "BEV rasterization [m]; set to e.g. 0.1 to strip ground-plane returns")
                 .declare();
    params.param(&init.bev.max_z, "bev_max_z", 2.0,
                 "Points with z above this value (in base_link frame) are excluded from "
                 "BEV rasterization [m]; prevents ceiling returns from dominating the "
                 "height map")
                 .declare();
    params.param(&init.bev.resolution, "bev_resolution", 0.10,
                 "BEV image resolution [m/pixel]").min(0.01).max(1.0).declare();
    params.param(&init.bev.map_padding, "bev_map_padding", 5.0,
                 "Padding added around loaded nodes in BEV map image [m]")
                 .min(0.0).max(50.0).declare();
    params.param(&init.bev.query_radius, "bev_query_radius", 12.0,
                 "Half-extent of BEV query image [m]; image side = 2*r/res + 1")
                 .min(1.0).max(100.0).declare();
    params.param(&init.bev.rotation_step, "bev_rotation_step_deg", 5.0,
                 "Angular step between NCC rotation candidates [deg]")
                 .min(0.1).max(45.0).declare();
    params.param(&init.bev.ncc_reject_threshold, "init_ncc_reject_threshold", 0.20,
                 "NCC score below which a BEV candidate is discarded")
                 .min(0.0).max(1.0).declare();
    params.param(&init.bev_eval_enabled, "bev_eval_enabled", false,
                 "Run sub-step BEV localization self-evaluation at startup when a map "
                 "is loaded; logs accuracy metrics grouped by within-step yaw offset")
                 .declare();
    params.param(&init.top_m_gicp, "init_top_m_gicp", 5,
                 "Top-M NCC peaks per live node to attempt coarse+fine GICP on")
                 .min(1).max(50).declare();
    params.param(&init.merge_trans_threshold, "init_merge_trans_threshold", 1.0,
                 "Max translation [m] to merge two hypotheses into one")
                 .min(0.1).max(20.0).declare();
    params.param(&init.merge_rot_threshold, "init_merge_rot_threshold", 0.2,
                 "Max rotation [rad] to merge two hypotheses into one")
                 .min(0.01).max(M_PI).declare();
    params.param(&init.min_inlier_percent, "init_min_inlier_percent", 80.0,
                 "Min inlier percent [0, 100] for a live-node overlap check to count as a "
                 "support vote during initialization")
                 .min(0.0).max(100.0).declare();
    params.param(&init.contradiction_penalty, "init_contradiction_penalty", 2.0,
                 "Weight of contradicting live nodes in the hypothesis scoring formula")
                 .min(0.0).max(10.0).dynamic().declare();
    params.param(&init.partial_threshold, "init_partial_threshold", 1.0,
                 "Aggregate support score to enter PARTIAL, in live-node vote units "
                 "(supporters - penalty*contradictors). The seed's automatic vote scores 1.0, "
                 "so the default admits a clean single-node match")
                 .min(0.0).max(100.0).dynamic().declare();
    params.param(&init.accept_threshold, "init_accept_threshold", 2.0,
                 "Aggregate support score to attempt FOUND, in live-node vote units. The "
                 "default requires the seed plus at least one corroborating node and no "
                 "contradictors")
                 .min(0.0).max(100.0).dynamic().declare();
    params.param(&init.gap_threshold, "init_gap_threshold", 1.0,
                 "Min support-score gap between best and second-best hypothesis for FOUND, in "
                 "live-node vote units. >= 1.0 requires the winner to have at least one more net "
                 "supporter than any rival, so corroboration breaks ties")
                 .min(0.0).max(100.0).dynamic().declare();
}

void GicpSlamParams::declareRecoveryParams(hatchbed_common::ParamHandler& params) {
    params.param(&reloc.ref_buffer_nodes, "reloc_ref_buffer_nodes", 5,
                 "Map re-lock: number of nodes immediately older than the query, in sequence "
                 "order, kept OUT of the reference BEV template so the query cannot self-match "
                 "its own drifted neighbors")
                 .min(1).max(200).dynamic().declare();
    params.param(&reloc.topo_hops, "reloc_topo_hops", 4,
                 "Map re-lock: a failed-LC candidate counts as a genuine revisit only if its "
                 "ALL_REAL graph hop distance from the query exceeds this (a loop closure "
                 "shortcuts topology)")
                 .min(1).max(50).dynamic().declare();
    params.param(&reloc.partition_hops, "reloc_partition_hops", 3,
                 "Map re-lock: radius (ODOMETRY_ONLY graph hops from the query) of the diverged "
                 "cluster re-anchored together on a successful relock")
                 .min(1).max(50).dynamic().declare();
    params.param(&reloc.min_interval_sec, "reloc_min_interval_sec", 5.0,
                 "Map re-lock: minimum interval [s, node clock] between heavy BEV recovery "
                 "attempts, so the sweep never starves the odom worker under load")
                 .min(0.0).max(600.0).dynamic().declare();
    params.param(&reloc.attempt_trans, "reloc_attempt_trans", 1.0,
                 "Map re-lock: reference-node translation move [m] that re-permits a previously "
                 "failed BEV attempt for the same query")
                 .min(0.0).max(50.0).dynamic().declare();
    params.param(&reloc.attempt_rot, "reloc_attempt_rot", 0.5,
                 "Map re-lock: reference-node rotation move [rad] that re-permits a previously "
                 "failed BEV attempt for the same query")
                 .min(0.0).max(M_PI).dynamic().declare();
    params.param(&reloc.min_supporters, "reloc_min_supporters", 2,
                 "Map re-lock: diverged-cluster nodes (including the query) that must "
                 "corroborate a hypothesis to accept a re-anchor; >= 2 mirrors the FOUND bar")
                 .min(1).max(50).dynamic().declare();
    params.param(&reloc.ncc_margin, "reloc_ncc_margin", 0.0,
                 "Map re-lock: minimum NCC score margin between the best and second-best BEV "
                 "peak to accept; 0 disables the ambiguity check")
                 .min(0.0).max(1.0).dynamic().declare();
    params.param(&reloc.lc_thread_nice, "lc_thread_nice", 10,
                 "Loop-closure thread nice level (SCHED_BATCH). Higher = lower priority; the "
                 "odom worker runs at 0. Steady fair share without preempting the worker.")
                 .min(0).max(19).declare();
    params.param(&reloc.recovery_thread_nice, "recovery_thread_nice", 15,
                 "Init / map re-lock recovery thread nice level (SCHED_BATCH). Heavier and less "
                 "urgent than loop closure, so it defaults below it.")
                 .min(0).max(19).declare();
}

}  // namespace gicp_slam
