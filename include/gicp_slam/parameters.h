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

#pragma once

#include <string>

#include <Eigen/Core>
#include <hatchbed_common/param_handler.h>

#include <gicp_slam/bev_image.h>

namespace gicp_slam {

// All ROS 2 parameters for GicpSlamNode, grouped by subsystem. One instance
// (cfg_) lives on the node; the declare*() methods register each group with
// the ParamHandler. declareSlamParams() accepts three callbacks for the
// dynamic parameters whose change handlers update derived node-level state
// (mahal_threshold_, cov_scale_, cov_noise_floor_), keeping this class
// decoupled from GicpSlamNode.
class GicpSlamParams {
public:
    // General: mode, coordinate frames, map path, frame and node spacing gates.
    struct GeneralParams {
        bool        mode_3d               = false;
        bool        deskew                = false;
        bool        localization_only     = false;
        std::string base_frame            = "base_link";
        std::string map_frame             = "map";
        std::string odom_frame            = "odom";
        std::string map_path              = "/tmp/gicp_slam_map";
        std::string diagnostic_path;
        double      frame_min_distance    = 0.1;
        double      frame_min_angle       = 0.524;
        double      node_travel_distance     = 3.0;
        double      node_min_travel_distance = 1.0;
        double      node_travel_angle        = 0.5;
        double      tf_publish_rate          = 10.0;
        double      tf_future_tolerance      = 0.5;
        bool        leaf_require_registration = true;
        int         compute_threads          = 4;
    };

    // Odometry: thread count, anchor/frame preprocessing, GICP settings,
    // two-stage fallback, pose buffer, and diagnostics CSV path.
    struct OdometryParams {
        int         gicp_max_iterations     = 20;
        int         max_iter                = 10;
        double      gicp_max_correspondence = 1.0;
        bool        two_stage_fallback      = true;
        bool        seam_repair             = true;
        double      coarse_cell_size        = 2.0;
        double      coarse_corr_dist        = 3.0;
        int         coarse_max_iter         = 15;
        double      pose_buffer_max_age     = 30.0;
        double      anchor_cell_size        = 0.3;
        double      anchor_voxel_size       = 0.1;
        int         anchor_knn              = 20;
        double      frame_voxel_size        = 0.0;
        int         frame_knn               = 10;
        double      frame_cov_floor         = 0.01;
    };

    // SLAM graph: voxel sizes, quality gates, covariance tuning, loop closure,
    // Ceres solver, and publishing settings.
    struct SlamParams {
        double map_voxel_size              = 0.1;
        double map_cell_size               = 0.3;
        double frame_voxel_size            = 0.05;
        int    map_knn                     = 10;
        double odom_min_inlier_percent     = 80.0;
        double max_condition_number        = 1000.0;
        int    max_consecutive_failures    = 5;
        double odom_mahal_confidence       = 0.99;
        double cov_scale_position          = 100.0;
        double cov_scale_rotation          = 10.0;
        double cov_noise_floor_m           = 0.01;
        double cov_noise_floor_deg         = 0.05;
        double lc_search_radius            = 10.0;
        double lc_min_inlier_percent       = 80.0;
        double lc_attempt_trans_threshold  = 1.0;
        double lc_attempt_rot_threshold    = 0.5;
        double lc_max_heading_correction   = 0.26;
        double lc_max_trans_correction     = 0.0;
        double lc_coarse_cell_size         = 1.0;
        double lc_coarse_corr_dist         = 3.0;
        int    lc_coarse_max_iter          = 15;
        double lc_coarse_min_inlier_percent = 80.0;
        int    ceres_max_iterations        = 100;
        int    max_temp_nodes              = 20;
        double map_publish_voxel_size      = 0.0;
    };

    // Initialization against a loaded map: BEV rasterization, NCC matching,
    // top-M GICP, hypothesis merging, and scoring thresholds.
    struct InitParams {
        BevParams bev;
        bool   bev_eval_enabled      = false;
        int    top_m_gicp            = 5;
        double merge_trans_threshold = 1.0;
        double merge_rot_threshold   = 0.2;
        double min_inlier_percent    = 80.0;
        double contradiction_penalty = 2.0;
        double partial_threshold     = 1.0;
        double accept_threshold      = 2.0;
        double gap_threshold         = 1.0;
    };

    // Map re-lock recovery sweep: divergence detection, re-anchor acceptance,
    // throttling, and background-thread scheduling.
    struct RecoveryParams {
        int    ref_buffer_nodes     = 5;
        int    topo_hops            = 4;
        int    partition_hops       = 3;
        double min_interval_sec     = 5.0;
        double attempt_trans        = 1.0;
        double attempt_rot          = 0.5;
        int    min_supporters       = 2;
        double ncc_margin           = 0.0;
        int    lc_thread_nice       = 10;
        int    recovery_thread_nice = 15;
    };

    GeneralParams  general;
    OdometryParams odom;
    SlamParams     slam;
    InitParams     init;
    RecoveryParams reloc;

    // Per-DOF scale factors applied to GICP covariance as diag(s)*C*diag(s).
    // Elements are sqrt(cov_scale_position_) for x/y/z, sqrt(cov_scale_rotation_) for r/p/y.
    Eigen::Matrix<double, 6, 1> cov_scale_ = Eigen::Matrix<double, 6, 1>::Constant(1.0);

    // Per-DOF variance floor [m^2, rad^2] added after scaling: [sx^2, sy^2, sz^2, srx^2, ...].
    Eigen::Matrix<double, 6, 1> cov_noise_floor_ = Eigen::Matrix<double, 6, 1>::Zero();

    // D^2 threshold derived from odom_mahal_confidence_ via the chi-squared inverse CDF.
    // DOF is 3 in 2D mode, 6 in 3D mode (set from general.mode_3d_).
    double mahal_threshold_ = 16.0;

    // Recompute derived state from the current parameter values. Called from
    // declareSlamParams() callbacks and once from onInit() after declare.
    void rebuildCovScale(double pos_scale, double rot_scale);
    void rebuildCovNoiseFloor(double floor_m, double floor_deg);
    void rebuildMahalThreshold();

    void declareGeneralParams(hatchbed_common::ParamHandler& params);
    void declareOdometryParams(hatchbed_common::ParamHandler& params);
    void declareSlamParams(hatchbed_common::ParamHandler& params);
    void declareBevParams(hatchbed_common::ParamHandler& params);
    void declareRecoveryParams(hatchbed_common::ParamHandler& params);
};

}  // namespace gicp_slam
