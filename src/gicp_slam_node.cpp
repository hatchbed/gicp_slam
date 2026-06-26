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

#include <gicp_slam/gicp_slam_node.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <limits>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <unordered_set>

#include <opencv2/core.hpp>

#include <boost/math/distributions/chi_squared.hpp>
#include <Eigen/Eigenvalues>
#include <gicp_slam/lidar_utils.h>
#include <small_gicp/util/downsampling.hpp>
#include <small_gicp/util/downsampling_tbb.hpp>
#include <gicp_slam/serialization.h>
#include <gicp_slam/visualization.h>
#include <hatchbed_common/logging/message_formatting.h>
#include <hatchbed_common/logging.h>
#include <hatchbed_common/simple_profiler.h>
#include <rclcpp_components/register_node_macro.hpp>
#include <tf2_eigen/tf2_eigen.hpp>

namespace gicp_slam {

namespace {
// CPU time consumed by the calling thread, in seconds. Compared against wall time
// to tell whether the odom worker is computing or stalled (descheduled/blocked).
inline double threadCpuSeconds() {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}
}  // namespace

GicpSlamNode::GicpSlamNode(const rclcpp::NodeOptions& options)
    : Node("gicp_slam", options)
{
    hatchbed_common::logging::set_default_logger(get_logger());

    init_timer_ = create_wall_timer(
        std::chrono::milliseconds(100),
        std::bind(&GicpSlamNode::onInit, this));
}

void GicpSlamNode::onInit() {
    init_timer_->cancel();

    params_ = std::make_shared<hatchbed_common::ParamHandler>(shared_from_this());
    params_->register_verbose_logging_param();

    declareGeneralParams();
    declareOdometryParams();
    declareSlamParams();
    declareBevParams();
    declareRecoveryParams();

    // Re-initialize the pose buffer with the configured window size.
    pose_buffer_ = hatchbed_common::transforms::PoseBuffer(pose_buffer_max_age_);
    gt_buffer_   = hatchbed_common::transforms::PoseBuffer(pose_buffer_max_age_);

    // Calculate the exact D^2 threshold using the inverse CDF
    int dof = mode_3d_ ? 6 : 3;
    boost::math::chi_squared chi_dist(dof);
    mahal_threshold_ = boost::math::quantile(chi_dist, odom_mahal_confidence_);

    rebuildCovScale(cov_scale_position_, cov_scale_rotation_);
    rebuildCovNoiseFloor(cov_noise_floor_m_, cov_noise_floor_deg_);

    graph_ = std::make_shared<SlamGraph>(slam_map_voxel_size_, slam_map_cell_size_, mode_3d_);
    HB_INFO(this, "GICP SLAM initialized in {} mode.", mode_3d_ ? "3D" : "2D");

    current_leaf_map_ = lidar_utils::makeVoxelMap(
        slam_map_voxel_size_, slam_frame_voxel_size_ * slam_frame_voxel_size_);

    const auto tf_period_ms =
        std::chrono::milliseconds(static_cast<int>(1000.0 / tf_publish_rate_));
    tf_timer_ = create_wall_timer(
        tf_period_ms, [this]() { broadcastMapOdomTf(); });

    pub_timer_ = create_wall_timer(
        tf_period_ms, std::bind(&GicpSlamNode::checkPubTimeout, this));

    // Attempt to load a prior map from the configured path. If the file exists,
    // its static nodes are available as loop closure targets immediately. The
    // robot's initial position within that map is resolved later via loop closure
    // against incoming scans;
    auto loaded_graph = loadFromFile(map_path_,
                                     slam_map_voxel_size_, slam_map_cell_size_,
                                     lc_coarse_cell_size_, slam_map_knn_, num_threads_);
    if (loaded_graph) {
        graph_ = loaded_graph;
        HB_INFO(this, "Loaded prior map from {} ({} nodes).", map_path_, graph_->nodeCount());
        publish_heavy_pending_ = true;
    }

    if (localization_only_) {
        graph_->lockMap();
        graph_->setLocalizationOnly(true);
        HB_INFO(this, "Starting in localization-only mode ({} static nodes).",
                graph_->nodeCount());
    }

    tf_buffer_      = std::make_shared<tf2_ros::Buffer>(get_clock());
    tf_listener_    = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        "points", rclcpp::SensorDataQoS(),
        std::bind(&GicpSlamNode::onPointCloud, this, std::placeholders::_1));

    twist_sub_ = create_subscription<
        geometry_msgs::msg::TwistWithCovarianceStamped>(
        "twist", rclcpp::SensorDataQoS(),
        std::bind(&GicpSlamNode::onTwist, this, std::placeholders::_1));

    map_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        "map_cloud", rclcpp::QoS(1).transient_local());
    graph_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
        "graph_markers", rclcpp::QoS(1).transient_local());
    map_markers_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
        "map_node_markers", rclcpp::QoS(1).transient_local());
    lidar_odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(
        "lidar_odom", rclcpp::SensorDataQoS());
    lidar_frame_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        "lidar_frame", rclcpp::SensorDataQoS());
    bev_map_pub_ = create_publisher<sensor_msgs::msg::Image>(
        "bev_map_image", rclcpp::QoS(1).transient_local());
    bev_ncc_pub_ = create_publisher<sensor_msgs::msg::Image>(
        "bev_ncc_heatmap", rclcpp::SensorDataQoS());
    bev_candidates_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
        "bev_candidates", rclcpp::SensorDataQoS());
    slam_anchored_pub_ = create_publisher<std_msgs::msg::Bool>(
        "slam_anchored", rclcpp::QoS(1).transient_local());
    slam_anchored_pub_->publish(std_msgs::msg::Bool{}.set__data(false));

    save_srv_ = create_service<std_srvs::srv::Trigger>(
        "save_map",
        std::bind(&GicpSlamNode::onSaveMap, this,
                  std::placeholders::_1, std::placeholders::_2));
    localization_only_srv_ = create_service<std_srvs::srv::SetBool>(
        "set_localization_only",
        std::bind(&GicpSlamNode::onSetLocalizationOnly, this,
                  std::placeholders::_1, std::placeholders::_2));

    instr_window_start_ = std::chrono::steady_clock::now();

    openDiagCsv();

    // Ground-truth subscription is only useful for the drift diagnostic, so it
    // is created only when the CSV is enabled. Remap "ground_truth" to the sim
    // ground-truth odometry (e.g. /sim/odom from the Gazebo OdometryPublisher).
    if (diag_csv_.is_open()) {
        gt_sub_ = create_subscription<nav_msgs::msg::Odometry>(
            "ground_truth", rclcpp::SensorDataQoS(),
            std::bind(&GicpSlamNode::onGroundTruth, this, std::placeholders::_1));
    }

    odom_running_ = true;
    odom_thread_  = std::thread(&GicpSlamNode::odomThreadFunc, this);

    // Graph-writer thread: applies node-creation requests from the odom worker so
    // the worker never blocks on graph_mutex_. Normal priority (not SCHED_IDLE) so
    // node creation is not starved while holding the graph lock.
    node_thread_ = std::thread(&GicpSlamNode::nodeWriterFunc, this);

    lc_running_ = true;
    lc_thread_  = std::thread(&GicpSlamNode::lcThreadFunc, this);

    // The init/recovery thread always runs: with a loaded map it first performs
    // global localization (STARTUP -> FOUND), then in every mode it runs the
    // self-driven map re-lock recovery sweep. init_running_ gates only the
    // pre-FOUND search phase, so it is set only when a map was loaded.
    if (loaded_graph) {
        init_state_ = InitState::STARTUP;
        init_running_ = true;
    }
    init_thread_ = std::thread(&GicpSlamNode::initThreadFunc, this);

    // The LC and init/recovery threads set their own scheduling (SCHED_BATCH +
    // nice) from inside their thread functions, so they make steady fair-share
    // progress under load without preempting the odom worker -- see
    // applyBackgroundScheduling().
}

void GicpSlamNode::declareGeneralParams() {
    std::string mode_str = "2d";
    params_->param(&mode_str, "mode", std::string("2d"),
                   "SLAM mode: '2d' (x, y, yaw) or '3d' (all 6 DOF)").declare();
    mode_3d_ = (mode_str == "3d");

    params_->param(&base_frame_, "base_frame", std::string("base_link"),
                   "Robot base frame").declare();
    params_->param(&map_frame_,  "map_frame",  std::string("map"),
                   "Map frame").declare();
    params_->param(&odom_frame_, "odom_frame", std::string("odom"),
                   "Odometry frame").declare();
    params_->param(&map_path_, "map_path", std::string("/tmp/gicp_slam_map"),
                   "File path prefix for map save/load").declare();

    params_->param(&deskew_, "deskew", false,
                   "Enable per-point motion deskewing using the dead-reckoning pose buffer. "
                   "Requires a uint32 't' field (nanosecond offset from scan start) in the "
                   "incoming PointCloud2, as produced by the Ouster driver.").dynamic().declare();
    params_->param(&localization_only_, "localization_only", false,
                   "Start in localization-only mode: map nodes are locked static on init "
                   "and no new permanent nodes are added.").declare();
    params_->param(&frame_min_distance_, "frame_min_distance", 0.1,
                   "Minimum XY travel [m] between frames merged into the local map")
                   .min(0.0).max(5.0).dynamic().declare();
    params_->param(&frame_min_angle_, "frame_min_angle", 0.524,
                   "Minimum rotation [rad] between frames merged into the local map")
                   .min(0.0).max(M_PI).dynamic().declare();
    params_->param(&node_travel_distance_, "node_travel_distance", 3.0,
                   "Max XY travel from the last node before a new graph node is created [m]. "
                   "Upper bound on node spacing; measured in the continuous odom frame so it "
                   "is unaffected by anchor moves (failure resets / rotation refreshes).")
                   .min(0.1).max(20.0).dynamic().declare();
    params_->param(&node_min_travel_distance_, "node_min_travel_distance", 1.0,
                   "Min XY travel since the last leaf reset for a node to be worth creating [m]. "
                   "A node is cut at node_travel_distance only after at least this much travel, "
                   "and a failure reset finalizes its leaf into a seam node only if the leaf's "
                   "non-smeared travel reached this; shorter leaves are discarded. Must be < "
                   "node_travel_distance.")
                   .min(0.0).max(20.0).dynamic().declare();
    params_->param(&leaf_require_registration_, "leaf_require_registration", true,
                   "Only accumulate frames into the leaf submap whose pose came from a passed "
                   "GICP registration, so the submap stays non-smeared (no dead-reckoned frames). "
                   "On failure the leaf stops growing (coverage gap) instead of accumulating "
                   "smeared frames; makes the failure-seam node min-travel test meaningful.")
                   .dynamic().declare();
    params_->param(&node_travel_angle_, "node_travel_angle", 0.5,
                   "Accumulated rotation since the last anchor build that triggers an "
                   "in-place single-frame anchor refresh [rad]. Restores registration "
                   "overlap during in-place turning without moving the anchor origin or "
                   "creating a graph node (nodes stay travel-distance based).")
                   .min(0.05).max(3.14159).dynamic().declare();
}

void GicpSlamNode::declareOdometryParams() {
    params_->param(&gicp_max_iterations_, "gicp_max_iterations", 20,
                   "Max iterations per GICP call (LC and init)")
                   .min(1).max(200).dynamic().declare();
    params_->param(&odom_max_iter_, "odom_max_iter", 10,
                   "Max GICP iterations for odom registration (warm-start; fewer needed than LC)")
                   .min(1).max(200).dynamic().declare();
    params_->param(&gicp_max_correspondence_, "gicp_max_correspondence", 1.0,
                   "Max correspondence distance for GICP [m]")
                   .min(0.01).max(10.0).dynamic().declare();
    params_->param(&odom_two_stage_fallback_, "odom_two_stage_fallback", true,
                   "On odom quality-gate failure, retry with a coarse-then-fine GICP pass "
                   "before counting the scan as failed (recovers marginal-overlap matches)")
                   .dynamic().declare();
    params_->param(&odom_coarse_cell_size_, "odom_coarse_cell_size", 2.0,
                   "Coarse anchor GaussianVoxelMap cell size for the odom fallback [m]")
                   .min(0.1).max(5.0).declare();
    params_->param(&odom_coarse_corr_dist_, "odom_coarse_corr_dist", 3.0,
                   "Coarse correspondence distance for the odom fallback [m]")
                   .min(0.1).max(20.0).dynamic().declare();
    params_->param(&odom_coarse_max_iter_, "odom_coarse_max_iter", 15,
                   "Max GICP iterations for the coarse stage of the odom fallback")
                   .min(1).max(100).dynamic().declare();
    params_->param(&num_threads_, "num_threads", 4,
                   "Threads for GICP preprocessing and registration")
                   .min(1).max(16).declare();
    params_->param(&pose_buffer_max_age_, "pose_buffer_max_age", 30.0,
                   "Seconds of dead-reckoning history retained in the pose buffer. "
                   "A larger window prevents aged-out trigger scans from injecting "
                   "anchor-reset jumps under CPU load.")
                   .min(1.0).max(300.0).declare();
    params_->param(&diag_csv_path_, "diag_csv_path", std::string(""),
                   "If non-empty, append one row of per-scan lidar-odometry "
                   "diagnostics (timing, quality, innovation vs dead-reckoning, gate "
                   "outcome) to this CSV file for offline load-level analysis.")
                   .declare();

    params_->param(&odom_anchor_cell_size_, "odom_anchor_cell_size", 0.3,
                   "GaussianVoxelMap cell size for odom registration [m]")
                   .min(0.01).max(5.0).declare();
    params_->param(&odom_anchor_voxel_size_, "odom_anchor_voxel_size", 0.1,
                   "Voxel downsample resolution for raw frame before building odom anchor [m]")
                   .min(0.01).max(2.0).declare();
    params_->param(&odom_anchor_knn_, "odom_anchor_knn", 20,
                   "KNN neighbors for odom anchor covariance estimation")
                   .min(1).max(50).declare();
    params_->param(&odom_frame_voxel_size_, "odom_frame_voxel_size", 0.0,
                   "Voxel downsample resolution for current frame before GICP [m], 0 = disabled")
                   .min(0.0).max(2.0).declare();
    params_->param(&odom_frame_knn_, "odom_frame_knn", 10,
                   "KNN neighbors for frame covariance estimation; 0 skips KNN and uses "
                   "odom_frame_cov_floor * I (P2D-NDT style)")
                   .min(0).max(30).declare();
    params_->param(&odom_frame_cov_floor_, "odom_frame_cov_floor", 0.01,
                   "Isotropic source covariance floor [m^2] applied when odom_frame_knn = 0")
                   .min(0.0).max(1.0).declare();
}

void GicpSlamNode::declareSlamParams() {
    params_->param(&slam_map_voxel_size_, "slam_map_voxel_size", 0.1,
                   "Leaf voxelmap cell size for SLAM node accumulation [m]")
                   .min(0.01).max(1.0).declare();
    params_->param(&slam_map_cell_size_, "slam_map_cell_size", 0.3,
                   "GaussianVoxelMap cell size for SLAM node registration [m]")
                   .min(0.01).max(5.0).declare();
    params_->param(&slam_frame_voxel_size_, "slam_frame_voxel_size", 0.05,
                   "Voxel downsample resolution applied to each frame before leaf map insertion "
                   "[m]; min_sq_dist_in_cell is set to slam_frame_voxel_size^2")
                   .min(0.001).max(1.0).declare();
    params_->param(&slam_map_knn_, "slam_map_knn", 10,
                   "KNN neighbors for SLAM node covariance estimation in extractSourceCloud")
                   .min(1).max(50).declare();

    params_->param(&odom_min_inlier_percent_, "odom_min_inlier_percent", 80.0,
                   "Min GICP inlier percent for lidar odometry quality gate")
                   .min(0.0).max(100.0).dynamic().declare();
    params_->param(&max_condition_number_, "max_condition_number", 1000.0,
                   "Max H condition number for lidar odometry quality gate")
                   .min(1.0).max(1e9).dynamic().declare();
    params_->param(&max_consecutive_failures_, "max_consecutive_failures", 5,
                   "Consecutive GICP quality gate failures before anchor reset")
                   .min(1).max(50).dynamic().declare();
    params_->param(&odom_mahal_confidence_, "mahal_confidence", 0.99,
                   "Target confidence level [0.0, 1.0] for the Mahalanobis distance gate. "
                   "Determines the probability threshold for rejecting GICP poses that deviate too "
                   "far from the dead-reckoning prediction.")
                   .min(0.001).max(0.9999).callback([this](double value) {
                        // Calculate the exact D^2 threshold using the inverse CDF
                        int dof = mode_3d_ ? 6 : 3;
                        boost::math::chi_squared chi_dist(dof);
                        mahal_threshold_ = boost::math::quantile(chi_dist, value);
                    }).declare();
    params_->param(&cov_scale_position_, "cov_scale_position", 100.0,
                   "Heuristic positional covariance scale to account for correlations")
                   .min(1.0).max(10000.0).callback([this](double value) {
                        rebuildCovScale(value, cov_scale_rotation_);
                    }).declare();
    params_->param(&cov_scale_rotation_, "cov_scale_rotation", 10.0,
                   "Heuristic rotational covariance scale to account for correlations")
                   .min(1.0).max(10000.0).callback([this](double value) {
                        rebuildCovScale(cov_scale_position_, value);
                    }).declare();
    params_->param(&cov_noise_floor_m_, "cov_noise_floor_m", 0.01,
                   "Minimum positional uncertainty in meters added to GICP-based edge covariance")
                   .min(0.0).max(1.0).callback([this](double value) {
                        rebuildCovNoiseFloor(value, cov_noise_floor_deg_);
                    }).declare();
    params_->param(&cov_noise_floor_deg_, "cov_noise_floor_deg", 0.05,
                   "Minimum angular uncertainty in degrees added to GICP-based edge covariance")
                   .min(0.0).max(10.0).callback([this](double value){
                        rebuildCovNoiseFloor(cov_noise_floor_m_, value);
                    }).declare();
    params_->param(&lc_search_radius_, "lc_search_radius", 10.0,
                   "XY radius for loop closure candidate search [m]")
                   .min(0.5).max(100.0).dynamic().declare();
    params_->param(&lc_min_inlier_percent_, "lc_min_inlier_percent", 80.0,
                   "Minimum GICP inlier percent for an accepted loop closure match")
                   .min(0.0).max(100.0).dynamic().declare();
    params_->param(&lc_attempt_trans_threshold_, "lc_attempt_trans_threshold", 1.0,
                   "Min translation change [m] in initial guess before retrying a "
                   "failed loop closure between the same node pair")
                   .min(0.1).max(20.0).dynamic().declare();
    params_->param(&lc_attempt_rot_threshold_, "lc_attempt_rot_threshold", 0.5,
                   "Min rotation change [rad] in initial guess before retrying a "
                   "failed loop closure between the same node pair")
                   .min(0.01).max(M_PI).dynamic().declare();
    params_->param(&lc_max_heading_correction_, "lc_max_heading_correction", 0.26,
                   "Max relative-heading correction [rad] an accepted loop closure may "
                   "introduce vs the graph-pose initial guess. Odom heading is trusted, "
                   "so a larger correction marks a high-inlier wrong match. <=0 disables.")
                   .min(0.0).max(M_PI).dynamic().declare();
    params_->param(&lc_max_trans_correction_, "lc_max_trans_correction", 0.0,
                   "Max translation correction [m] an accepted loop closure may introduce "
                   "vs the graph-pose initial guess. <=0 disables.")
                   .min(0.0).max(50.0).dynamic().declare();
    params_->param(&lc_coarse_cell_size_, "lc_coarse_cell_size", 1.0,
                   "Coarse loop closure GaussianVoxelMap cell size [m]")
                   .min(0.1).max(5.0).declare();
    params_->param(&lc_coarse_corr_dist_, "lc_coarse_corr_dist", 3.0,
                   "Coarse loop closure max correspondence distance [m]")
                   .min(0.1).max(20.0).declare();
    params_->param(&lc_coarse_max_iter_, "lc_coarse_max_iter", 15,
                   "Coarse loop closure max GICP iterations")
                   .min(1).max(100).declare();
    params_->param(&lc_coarse_min_inlier_percent_, "lc_coarse_min_inlier_percent", 80.0,
                   "Min inlier percent for coarse loop closure stage to pass")
                   .min(0.0).max(100.0).declare();

    params_->param(&ceres_max_iterations_, "ceres_max_iterations", 100,
                   "Max Ceres solver iterations per optimization call")
                   .min(1).max(1000).dynamic().declare();
    params_->param(&max_temp_nodes_, "max_temp_nodes", 20,
                   "Max temporary nodes kept in localization-only mode")
                   .min(2).max(500).dynamic().declare();
    params_->param(&tf_publish_rate_, "tf_publish_rate", 10.0,
                   "Rate [Hz] at which the map->odom TF is broadcast")
                   .min(1.0).max(200.0).declare();
    params_->param(&map_publish_voxel_size_, "map_publish_voxel_size", 0.0,
                   "Voxel filter resolution [m] applied to the merged map cloud before "
                   "publishing; 0 = disabled").min(0.0).max(10.0).declare();
}

void GicpSlamNode::declareBevParams() {
    params_->param(&bev_params_.min_z, "bev_min_z", -1e9,
                   "Points with z below this value (in base_link frame) are excluded from "
                   "BEV rasterization [m]; set to e.g. 0.1 to strip ground-plane returns")
                   .declare();
    params_->param(&bev_params_.max_z, "bev_max_z", 2.0,
                   "Points with z above this value (in base_link frame) are excluded from "
                   "BEV rasterization [m]; prevents ceiling returns from dominating the "
                   "height map")
                   .declare();
    params_->param(&bev_params_.resolution, "bev_resolution", 0.10,
                   "BEV image resolution [m/pixel]").min(0.01).max(1.0).declare();
    params_->param(&bev_params_.map_padding, "bev_map_padding", 5.0,
                   "Padding added around loaded nodes in BEV map image [m]")
                   .min(0.0).max(50.0).declare();
    params_->param(&bev_params_.query_radius, "bev_query_radius", 12.0,
                   "Half-extent of BEV query image [m]; image side = 2*r/res + 1")
                   .min(1.0).max(100.0).declare();
    params_->param(&bev_params_.rotation_step, "bev_rotation_step_deg", 5.0,
                   "Angular step between NCC rotation candidates [deg]")
                   .min(0.1).max(45.0).declare();
    params_->param(&bev_params_.ncc_reject_threshold, "init_ncc_reject_threshold", 0.20,
                   "NCC score below which a BEV candidate is discarded")
                   .min(0.0).max(1.0).declare();
    params_->param(&bev_eval_enabled_, "bev_eval_enabled", false,
                   "Run sub-step BEV localization self-evaluation at startup when a map "
                   "is loaded; logs accuracy metrics grouped by within-step yaw offset")
                   .declare();
    params_->param(&init_top_m_gicp_, "init_top_m_gicp", 5,
                   "Top-M NCC peaks per live node to attempt coarse+fine GICP on")
                   .min(1).max(50).declare();
    params_->param(&init_merge_trans_threshold_, "init_merge_trans_threshold", 1.0,
                   "Max translation [m] to merge two hypotheses into one")
                   .min(0.1).max(20.0).declare();
    params_->param(&init_merge_rot_threshold_, "init_merge_rot_threshold", 0.2,
                   "Max rotation [rad] to merge two hypotheses into one")
                   .min(0.01).max(M_PI).declare();
    params_->param(&init_min_inlier_percent_, "init_min_inlier_percent", 80.0,
                   "Min inlier percent [0, 100] for a live-node overlap check to count as a "
                   "support vote during initialization")
                   .min(0.0).max(100.0).declare();
    params_->param(&init_contradiction_penalty_, "init_contradiction_penalty", 2.0,
                   "Weight of contradicting live nodes in the hypothesis scoring formula")
                   .min(0.0).max(10.0).dynamic().declare();
    params_->param(&init_partial_threshold_, "init_partial_threshold", 1.0,
                   "Aggregate support score to enter PARTIAL, in live-node vote units "
                   "(supporters - penalty*contradictors). The seed's automatic vote scores 1.0, "
                   "so the default admits a clean single-node match")
                   .min(0.0).max(100.0).dynamic().declare();
    params_->param(&init_accept_threshold_, "init_accept_threshold", 2.0,
                   "Aggregate support score to attempt FOUND, in live-node vote units. The "
                   "default requires the seed plus at least one corroborating node and no "
                   "contradictors")
                   .min(0.0).max(100.0).dynamic().declare();
    params_->param(&init_gap_threshold_, "init_gap_threshold", 1.0,
                   "Min support-score gap between best and second-best hypothesis for FOUND, in "
                   "live-node vote units. >= 1.0 requires the winner to have at least one more net "
                   "supporter than any rival, so corroboration breaks ties")
                   .min(0.0).max(100.0).dynamic().declare();
}

void GicpSlamNode::declareRecoveryParams() {
    params_->param(&reloc_ref_buffer_nodes_, "reloc_ref_buffer_nodes", 5,
                   "Map re-lock: number of nodes immediately older than the query, in sequence "
                   "order, kept OUT of the reference BEV template so the query cannot self-match "
                   "its own drifted neighbors")
                   .min(1).max(200).dynamic().declare();
    params_->param(&reloc_topo_hops_, "reloc_topo_hops", 4,
                   "Map re-lock: a failed-LC candidate counts as a genuine revisit only if its "
                   "ALL_REAL graph hop distance from the query exceeds this (a loop closure "
                   "shortcuts topology)")
                   .min(1).max(50).dynamic().declare();
    params_->param(&reloc_partition_hops_, "reloc_partition_hops", 3,
                   "Map re-lock: radius (ODOMETRY_ONLY graph hops from the query) of the diverged "
                   "cluster re-anchored together on a successful relock")
                   .min(1).max(50).dynamic().declare();
    params_->param(&reloc_min_interval_sec_, "reloc_min_interval_sec", 5.0,
                   "Map re-lock: minimum interval [s, node clock] between heavy BEV recovery "
                   "attempts, so the sweep never starves the odom worker under load")
                   .min(0.0).max(600.0).dynamic().declare();
    params_->param(&reloc_attempt_trans_, "reloc_attempt_trans", 1.0,
                   "Map re-lock: reference-node translation move [m] that re-permits a previously "
                   "failed BEV attempt for the same query")
                   .min(0.0).max(50.0).dynamic().declare();
    params_->param(&reloc_attempt_rot_, "reloc_attempt_rot", 0.5,
                   "Map re-lock: reference-node rotation move [rad] that re-permits a previously "
                   "failed BEV attempt for the same query")
                   .min(0.0).max(M_PI).dynamic().declare();
    params_->param(&reloc_min_supporters_, "reloc_min_supporters", 2,
                   "Map re-lock: diverged-cluster nodes (including the query) that must "
                   "corroborate a hypothesis to accept a re-anchor; >= 2 mirrors the FOUND bar")
                   .min(1).max(50).dynamic().declare();
    params_->param(&reloc_ncc_margin_, "reloc_ncc_margin", 0.0,
                   "Map re-lock: minimum NCC score margin between the best and second-best BEV "
                   "peak to accept; 0 disables the ambiguity check")
                   .min(0.0).max(1.0).dynamic().declare();
    params_->param(&lc_thread_nice_, "lc_thread_nice", 10,
                   "Loop-closure thread nice level (SCHED_BATCH). Higher = lower priority; the "
                   "odom worker runs at 0. Steady fair share without preempting the worker.")
                   .min(0).max(19).declare();
    params_->param(&recovery_thread_nice_, "recovery_thread_nice", 15,
                   "Init / map re-lock recovery thread nice level (SCHED_BATCH). Heavier and less "
                   "urgent than loop closure, so it defaults below it.")
                   .min(0).max(19).declare();
}

GicpSlamNode::~GicpSlamNode() {
    odom_running_ = false;
    odom_cv_.notify_all();
    if (odom_thread_.joinable()) {
        odom_thread_.join();
    }

    // The worker has stopped producing node requests; drain and stop the graph
    // writer before the LC thread it feeds.
    {
        std::lock_guard<std::mutex> lock(node_mutex_);
        node_shutdown_ = true;
    }
    node_cv_.notify_all();
    if (node_thread_.joinable()) {
        node_thread_.join();
    }

    // Join the LC thread before the recovery (init) thread: nothing should be
    // mutating the graph once recovery winds down.
    lc_running_ = false;
    lc_cv_.notify_all();
    if (lc_thread_.joinable()) {
        lc_thread_.join();
    }

    // init_running_ only ends the pre-FOUND search phase; init_shutdown_ is what
    // terminates the thread now that it lives past FOUND for the recovery sweep.
    init_running_ = false;
    {
        std::lock_guard<std::mutex> lock(init_mutex_);
        init_shutdown_ = true;
    }
    init_cv_.notify_all();
    if (init_thread_.joinable()) {
        init_thread_.join();
    }
}

void GicpSlamNode::applyBackgroundScheduling(const char* name, int nice_level) {
    // Called from within a background thread. SCHED_BATCH keeps it from preempting
    // interactive threads (the odom worker / executor) on wakeup, while CFS still
    // guarantees a fair share -- unlike SCHED_IDLE, which is starved for seconds
    // under load (and then holds graph_mutex_ while descheduled). The nice level is
    // per-thread on Linux (setpriority with who=0 = the calling thread). Both are
    // privilege-free to lower; warn and continue on failure.
    struct sched_param sp = {};
    sp.sched_priority = 0;
    const int rc = pthread_setschedparam(pthread_self(), SCHED_BATCH, &sp);
    if (rc != 0) {
        HB_WARN(this, "Could not set {} thread to SCHED_BATCH (rc={}); continuing.", name, rc);
    }
    errno = 0;
    if (setpriority(PRIO_PROCESS, 0, nice_level) != 0 && errno != 0) {
        HB_WARN(this, "Could not nice {} thread to {} (errno={}); continuing.",
                name, nice_level, errno);
    }
}

// ---------------------------------------------------------------------------
// Parameter helpers
// ---------------------------------------------------------------------------

void GicpSlamNode::rebuildCovScale(double pos_scale, double rot_scale) {
    cov_scale_ <<
        std::sqrt(pos_scale),
        std::sqrt(pos_scale),
        std::sqrt(pos_scale),
        std::sqrt(rot_scale),
        std::sqrt(rot_scale),
        std::sqrt(rot_scale);
}

void GicpSlamNode::rebuildCovNoiseFloor(double floor_m, double floor_deg) {
    const double rad_per_deg = M_PI / 180.0;
    cov_noise_floor_ <<
        std::pow(floor_m, 2),
        std::pow(floor_m, 2),
        std::pow(floor_m, 2),
        std::pow(floor_deg * rad_per_deg, 2),
        std::pow(floor_deg * rad_per_deg, 2),
        std::pow(floor_deg * rad_per_deg, 2);
}

// ---------------------------------------------------------------------------
// Twist callback -- dead-reckoning integrator
// ---------------------------------------------------------------------------

void GicpSlamNode::onTwist(
    const geometry_msgs::msg::TwistWithCovarianceStamped::ConstSharedPtr& msg)
{
    // Runs on the executor thread; the odom worker reads/writes the same DR state.
    // Hold dr_mutex_ for the whole (cheap) integration. This is the only thing that
    // must stay responsive, and onPointCloud no longer blocks the executor thread.
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);

    const auto& stamp = msg->header.stamp;
    last_twist_ = msg->twist.twist;

    if (!twist_initialized_) {
        last_twist_stamp_  = stamp;
        twist_initialized_ = true;
        pose_buffer_.push(rclcpp::Time(stamp), T_anchor_dr_);
        return;
    }

    const double dt = (rclcpp::Time(stamp) - last_twist_stamp_).seconds();
    last_twist_stamp_ = rclcpp::Time(stamp);

    // Phase 0: twist throughput. A large max inter-arrival gap relative to the
    // nominal rate indicates dropped twists (best-effort QoS) while the scan
    // callback hogged the single executor thread.
    ++instr_twists_;
    if (dt > 0.0 && dt < 1.0) {
        instr_twist_gap_max_ = std::max(instr_twist_gap_max_, dt);
    }

    // Skip stale messages and zero-dt steps (duplicate stamps)
    if (dt <= 0.0 || dt > 1.0) {
        return;
    }

    if (mode_3d_) {
        integrateTwist3d(msg->twist.twist, msg->twist.covariance, dt);
    } else {
        integrateTwist2d(msg->twist.twist, msg->twist.covariance, dt);
    }

    // Record the post-integration pose for deskewing lookups.
    pose_buffer_.push(rclcpp::Time(stamp), T_anchor_dr_);
}

void GicpSlamNode::integrateTwist3d(const geometry_msgs::msg::Twist& twist,
                                    const std::array<double, 36>& covariance, double dt) {
    const auto& c = covariance;
    const double vx = twist.linear.x;
    const double vy = twist.linear.y;
    const double vz = twist.linear.z;
    const double wx = twist.angular.x;
    const double wy = twist.angular.y;
    const double wz = twist.angular.z;

    // Full 6x6 twist covariance from the message (row-major [vx,vy,vz,wx,wy,wz]).
    Info6d C_twist;
    for (int r = 0; r < 6; ++r) {
        for (int col = 0; col < 6; ++col) {
            C_twist(r, col) = c[static_cast<size_t>(r * 6 + col)];
        }
    }

    // Covariance propagation: sigma_out = J * C_in * J^T
    //
    // J is the Jacobian of the anchor-frame pose increment [dx,dy,dz,drx,dry,drz]
    // with respect to the body-frame twist [vx,vy,vz,wx,wy,wz].
    //
    // Linear block: body-frame velocity is rotated into the anchor frame before
    // integration (dp = R * v * dt), so uncertainty in v propagates through R.
    //   J_lin = R * dt
    //
    // Angular block: body-frame angular velocity integrates directly as a
    // rotation increment expressed in the anchor frame. The rotation matrix
    // maps body-frame angular uncertainty into anchor-frame axes, exactly as it
    // does for linear velocity.
    //   J_ang = R * dt
    Info6d J = Info6d::Zero();
    J.block<3, 3>(0, 0) = T_anchor_dr_.linear() * dt;
    J.block<3, 3>(3, 3) = T_anchor_dr_.linear() * dt;

    const Info6d dr_increment = J * C_twist * J.transpose();
    sigma_dr_      += dr_increment;
    sigma_dr_gate_ += dr_increment;

    // Integrate full 3D body-frame velocity
    T_anchor_dr_.translation() +=
        T_anchor_dr_.linear() * Eigen::Vector3d(vx * dt, vy * dt, vz * dt);
    const Eigen::Vector3d rvec(wx * dt, wy * dt, wz * dt);
    const double angle = rvec.norm();
    if (angle > 1e-10) {
        T_anchor_dr_.linear() =
            T_anchor_dr_.linear() *
            Eigen::AngleAxisd(angle, rvec / angle).toRotationMatrix();
    }
}

void GicpSlamNode::integrateTwist2d(const geometry_msgs::msg::Twist& twist,
                                    const std::array<double, 36>& covariance, double dt) {
    const auto& c = covariance;
    const double vx = twist.linear.x;
    const double vy = twist.linear.y;
    const double wz = twist.angular.z;

    // Heading before this integration step (from the current rotation matrix)
    const double cos_h = T_anchor_dr_.linear()(0, 0);
    const double sin_h = T_anchor_dr_.linear()(1, 0);

    // Covariance propagation: sigma_out = J * C_in * J^T
    //
    // J maps body-frame [vx, vy, wz] to anchor-frame [dx, dy, dtheta].
    // The 2D rotation R_2D([cos_h, -sin_h; sin_h, cos_h]) rotates body-frame
    // linear velocity into the anchor frame; wz maps directly to dtheta.
    //
    // Extract the 3x3 sub-covariance for [vx, vy, wz] from the 6x6 row-major
    // array. Layout [vx,vy,vz,wx,wy,wz]: row/col indices 0,1,5 -> [vx,vy,wz].
    Eigen::Matrix3d C_twist;
    C_twist << c[0],  c[1],  c[5],
               c[6],  c[7],  c[11],
               c[30], c[31], c[35];

    Eigen::Matrix3d J;
    J << cos_h * dt, -sin_h * dt, 0.0,
         sin_h * dt,  cos_h * dt, 0.0,
         0.0,         0.0,        dt;

    // Accumulate into the (x,y,rz) sub-block of sigma_dr_ and sigma_dr_gate_.
    const Eigen::Matrix3d block = J * C_twist * J.transpose();
    constexpr int idx[3] = {kPoseIdxX, kPoseIdxY, kPoseIdxRZ};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            sigma_dr_(idx[i], idx[j])      += block(i, j);
            sigma_dr_gate_(idx[i], idx[j]) += block(i, j);
        }
    }

    // Integrate body-frame velocity into anchor-frame dead-reckoning pose
    T_anchor_dr_.translation() +=
        T_anchor_dr_.linear() * Eigen::Vector3d(vx * dt, vy * dt, 0.0);
    T_anchor_dr_.linear() =
        T_anchor_dr_.linear() *
        Eigen::AngleAxisd(wz * dt, Eigen::Vector3d::UnitZ()).toRotationMatrix();
}

// ---------------------------------------------------------------------------
// Phase 0 instrumentation
// ---------------------------------------------------------------------------

void GicpSlamNode::onGroundTruth(const nav_msgs::msg::Odometry::ConstSharedPtr& msg) {
    Eigen::Isometry3d pose;
    tf2::fromMsg(msg->pose.pose, pose);
    std::lock_guard<std::mutex> lk(gt_mutex_);
    gt_buffer_.push(rclcpp::Time(msg->header.stamp), pose);
}

void GicpSlamNode::openDiagCsv() {
    if (diag_csv_path_.empty()) {
        return;
    }
    diag_csv_.open(diag_csv_path_, std::ios::out | std::ios::trunc);
    if (!diag_csv_.is_open()) {
        HB_WARN(this, "Could not open diagnostics CSV '{}'; per-scan diagnostics disabled.",
                diag_csv_path_);
        return;
    }
    diag_csv_ << "stamp,scan_dt_ms,drops,n_in,n_ds,t_gicp_ms,t_odom_ms,converged,iters,"
                 "num_inliers,inlier_pct,cond,buf_lag_ms,lookup_miss,innov_t,innov_r,"
                 "innov_x,innov_y,innov_yaw,dr_delta_t,dr_delta_r,mahal_d2,mahal_thr,passed,"
                 "gate_failed,fallback,consec_fail,anchor_reset,anchor_age,anchor_reason,"
                 "gt_valid,gt_dx,gt_dy,gt_dyaw,gt_dist,mo_x,mo_y,mo_yaw,init_state,"
                 "prov_x,prov_y,prov_yaw,lc_rejected,"
                 "reloc_cands,reloc_attempt,reloc_success,t_odom_cpu_ms,dr_wait_ms\n";
    diag_csv_.flush();
    HB_INFO(this, "Writing per-scan lidar-odometry diagnostics to {}", diag_csv_path_);
}

void GicpSlamNode::writeDiagRow(const rclcpp::Time& stamp, double scan_dt_ms, size_t drops,
                                double t_odom_ms) {
    if (!diag_csv_.is_open()) {
        return;
    }
    diag_csv_ << std::fixed << std::setprecision(6) << stamp.seconds() << ','
              << std::setprecision(3) << scan_dt_ms << ',' << drops << ','
              << diag_.n_in << ',' << diag_.n_ds << ','
              << diag_.t_gicp_ms << ',' << t_odom_ms << ','
              << (diag_.converged ? 1 : 0) << ',' << diag_.iterations << ','
              << diag_.num_inliers << ',' << diag_.inlier_pct << ',' << diag_.condition << ','
              << diag_.buf_lag_ms << ',' << (diag_.lookup_miss ? 1 : 0) << ','
              << diag_.innov_t << ',' << diag_.innov_r << ','
              << diag_.innov_x << ',' << diag_.innov_y << ',' << diag_.innov_yaw << ','
              << diag_.dr_delta_t << ',' << diag_.dr_delta_r << ','
              << diag_.mahal_d2 << ',' << diag_.mahal_thr << ','
              << (diag_.passed ? 1 : 0) << ',' << diag_.gate_failed << ','
              << diag_.fallback << ',' << diag_.consec_fail << ','
              << (diag_.anchor_reset ? 1 : 0) << ','
              << diag_.anchor_age << ',' << diag_.anchor_reason << ','
              << (diag_.gt_valid ? 1 : 0) << ',' << diag_.gt_dx << ',' << diag_.gt_dy << ','
              << diag_.gt_dyaw << ',' << diag_.gt_dist << ','
              << diag_.mo_x << ',' << diag_.mo_y << ',' << diag_.mo_yaw << ','
              << diag_.init_state << ','
              << diag_.prov_x << ',' << diag_.prov_y << ',' << diag_.prov_yaw << ','
              << diag_.lc_rejected << ','
              << diag_.reloc_cands << ',' << diag_.reloc_attempt << ','
              << diag_.reloc_success << ','
              << diag_.t_odom_cpu_ms << ',' << diag_.dr_wait_ms << '\n';
    diag_csv_.flush();
}

void GicpSlamNode::reportPipelineHealthIfDue() {
    constexpr double kPeriod = 5.0;  // wall-clock reporting window [s]

    const auto now = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(now - instr_window_start_).count();
    if (elapsed < kPeriod) {
        return;
    }

    // Cross-thread counters: twist stats live under dr_mutex_ (onTwist writes them);
    // scan drops under odom_mutex_ (onPointCloud writes them). Snapshot+reset each
    // under its own lock. The worker holds neither lock when it calls this.
    size_t twists;
    double twist_gap_max;
    {
        std::lock_guard<std::mutex> dr_lock(dr_mutex_);
        twists               = instr_twists_;
        twist_gap_max        = instr_twist_gap_max_;
        instr_twists_        = 0;
        instr_twist_gap_max_ = 0.0;
    }
    size_t scan_drops;
    {
        std::lock_guard<std::mutex> odom_lock(odom_mutex_);
        scan_drops        = instr_scan_drops_;
        instr_scan_drops_ = 0;
    }

    const double duty     = 100.0 * (instr_busy_ns_ * 1e-9) / elapsed;
    const double cpu_duty  = 100.0 * (instr_cpu_ns_ * 1e-9) / elapsed;
    const double scan_hz  = instr_scans_ / elapsed;
    const double twist_hz = twists / elapsed;
    const double lag_mean_ms =
        instr_scans_ ? 1000.0 * instr_lag_sum_ / static_cast<double>(instr_scans_) : 0.0;

    // wall duty >> cpu duty means the worker was stalled (off-CPU). graph-wait and
    // dr-wait attribute that stall to mutex blocking; whatever remains is preemption.
    HB_DEBUG(this,
        "Pipeline health [{:.1f}s]: scans {} ({:.1f} Hz, {} dropped), odom duty {:.0f}% "
        "(cpu {:.0f}%), graph-wait {:.0f}ms, dr-wait {:.0f}ms, buffer lag mean {:.0f}ms "
        "max {:.0f}ms, lookup misses {}, twists {} ({:.1f} Hz, max gap {:.0f}ms), "
        "odom failures {}, anchor resets {}",
        elapsed, instr_scans_, scan_hz, scan_drops, duty, cpu_duty,
        instr_graph_wait_ns_ * 1e-6, instr_dr_wait_ns_ * 1e-6,
        lag_mean_ms, 1000.0 * instr_lag_max_,
        instr_lookup_miss_, twists, twist_hz, 1000.0 * twist_gap_max,
        instr_odom_fail_, instr_anchor_reset_);

    instr_window_start_ = now;
    instr_busy_ns_      = 0.0;
    instr_cpu_ns_       = 0.0;
    instr_graph_wait_ns_ = 0.0;
    instr_dr_wait_ns_   = 0.0;
    instr_scans_        = 0;
    instr_lag_sum_      = 0.0;
    instr_lag_max_      = 0.0;
    instr_lookup_miss_  = 0;
    instr_odom_fail_    = 0;
    instr_anchor_reset_ = 0;
}

// ---------------------------------------------------------------------------
// Point cloud callback
// ---------------------------------------------------------------------------

void GicpSlamNode::onPointCloud(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg)
{
    // Thin producer: keep only the newest scan (depth-1, keep-latest) and hand it
    // to the odom worker, so the executor thread returns immediately and never
    // starves onTwist. Under load the worker sheds the backlog by always taking
    // the freshest scan.
    {
        std::lock_guard<std::mutex> lk(odom_mutex_);
        if (pending_scan_) {
            ++instr_scan_drops_;  // overwrote an unprocessed scan (load-shed)
            ++scan_drops_total_;  // monotonic, for the per-scan diagnostics delta
        }
        pending_scan_ = msg;
    }
    odom_cv_.notify_one();
}

// ---------------------------------------------------------------------------
// Odometry worker thread
// ---------------------------------------------------------------------------

void GicpSlamNode::odomThreadFunc() {
    while (true) {
        sensor_msgs::msg::PointCloud2::ConstSharedPtr msg;
        {
            std::unique_lock<std::mutex> lk(odom_mutex_);
            odom_cv_.wait(lk, [this] {
                return pending_scan_ != nullptr || !odom_running_;
            });
            if (!odom_running_ && pending_scan_ == nullptr) {
                return;
            }
            msg = std::move(pending_scan_);
            pending_scan_ = nullptr;
        }
        if (!msg) {
            continue;
        }

        // Drop scans until the first twist establishes the dead-reckoning frame.
        {
            std::lock_guard<std::mutex> dr_lock(dr_mutex_);
            if (!twist_initialized_) {
                HB_WARN_THROTTLE(this, get_clock(), 5000,
                                 "Waiting for twist — dropping point cloud.");
                continue;
            }
        }

        // Wall-clock and thread-CPU processing time feed the duty-cycle metrics:
        // wall >> cpu means the worker was stalled (descheduled or blocked) rather
        // than computing; the lock-wait accumulators say how much was mutex blocking.
        const auto t0 = std::chrono::steady_clock::now();
        const double cpu0 = threadCpuSeconds();
        processScan(msg);
        instr_busy_ns_ += std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now() - t0).count();
        instr_cpu_ns_ += (threadCpuSeconds() - cpu0) * 1e9;
        reportPipelineHealthIfDue();
    }
}

// ---------------------------------------------------------------------------
// Per-scan processing (odom worker thread)
// ---------------------------------------------------------------------------

void GicpSlamNode::processScan(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg)
{
    // Odom profiler: one frame per scan; finalized before createNewNode so the
    // node-creation profiler starts fresh on the same thread-local instance.
    profile::push();
    bool odom_prof_done = false;
    auto flush_odom_prof = [&]() {
        if (!odom_prof_done) {
            profile::pop();
            profile::finalize();
            odom_prof_done = true;
            if (++odom_scan_count_ % 50 == 0) {
                HB_INFO(this, "Odom profile (scan):{}", profile::get());
            }
        }
    };
    struct OdomProfGuard {
        decltype(flush_odom_prof)& f;
        ~OdomProfGuard() { f(); }
    } _opg{flush_odom_prof};

    const rclcpp::Time scan_stamp(msg->header.stamp);

    // Snapshot DR-shared state under dr_mutex_: the latest twist (for deskew) and
    // the buffer lag (scan stamp vs newest integrated twist). pose_buffer_ and
    // last_twist_ are written concurrently by onTwist. A growing lag means the
    // twist pipeline is falling behind.
    geometry_msgs::msg::Twist twist_now;
    {
        std::lock_guard<std::mutex> dr_lock(dr_mutex_);
        twist_now = last_twist_;
        ++instr_scans_;
        if (const auto latest = pose_buffer_.latestStamp()) {
            const double lag = (scan_stamp - *latest).seconds();
            instr_lag_sum_ += lag;
            instr_lag_max_  = std::max(instr_lag_max_, lag);
        }
    }

    profile_scope("tf_lookup");
    auto T_base_sensor = lookupBaseSensorTf(msg->header.frame_id, msg->header.stamp);
    if (!T_base_sensor) {
        HB_WARN_THROTTLE(this, get_clock(), 10000, "Failed TF lookup for sensor.");
        return;
    }

    profile_scope("deskew");
    sensor_msgs::msg::PointCloud2 cloud_base_msg;
    if (deskew_ && hatchbed_common::pointcloud::hasField<uint32_t>(*msg, "t")) {
        hatchbed_common::pointcloud::transformAndDeskewPointCloud(
            *msg,
            Eigen::Vector3d(
                twist_now.linear.x, twist_now.linear.y, twist_now.linear.z),
            Eigen::Vector3d(
                twist_now.angular.x, twist_now.angular.y, twist_now.angular.z),
            *T_base_sensor,
            cloud_base_msg);
    } else {
        if (deskew_) {
            HB_WARN_THROTTLE(this, get_clock(), 10000,
                "Deskewing enabled but no uint32 't' field found in point cloud; "
                "processing without deskewing.");
        }
        hatchbed_common::pointcloud::transformPointCloud(*msg, *T_base_sensor, cloud_base_msg);
    }

    profile_scope("convert");
    auto cloud_base = lidar_utils::fromRosMsg(cloud_base_msg);
    if (!cloud_base || cloud_base->empty()) {
        return;
    }

    // Bootstrap the anchor map on the very first scan (startup only).
    // Anchor reset sub-steps are timed inside buildAnchorMap.
    if (!anchor_gicp_map_) {
        profile_scope("anchor_reset");
        resetAnchor(scan_stamp, cloud_base, AnchorReason::STARTUP);
        return;
    }

    // Per-scan GICP for lidar odometry output. Internal profile_scope calls
    // (odom_downsample, odom_preprocess, odom_gicp, odom_quality) appear as
    // sequential siblings in this profiler frame.
    const auto t_odom0 = std::chrono::steady_clock::now();
    const double t_odom_cpu0 = threadCpuSeconds();
    // processLidarOdometry returns true only when 5 consecutive quality-gate
    // failures request a failure reset; the rebuild itself is handled below so it
    // can first decide whether to finalize the leaf into a seam node. The normal
    // distance-based node trigger is evaluated further down.
    const bool failure_reset_requested = processLidarOdometry(cloud_base, scan_stamp);
    // Thread-CPU time of the (graph-lock-free) odom path. If t_odom_ms (wall) far
    // exceeds this, the worker was stalled inside a lock-free section -> preemption
    // (or the dr_mutex_ wait captured in diag_.dr_wait_ms).
    diag_.t_odom_cpu_ms = (threadCpuSeconds() - t_odom_cpu0) * 1000.0;

    // Append one diagnostics row (no-op unless diag_csv_path is set). scan_dt and
    // drops are derived where the input-side counters are accessible; the
    // remaining fields were populated by processLidarOdometry into diag_.
    writeScanDiagnostics(scan_stamp, t_odom0);

    // Publish the registered lidar frame in odom frame if there are subscribers.
    // last_lidar_odom_pose_ is always current: GICP result on success, or
    // last-GICP + DR delta on failure (set inside processLidarOdometry).
    if (lidar_frame_pub_->get_subscription_count() > 0) {
        sensor_msgs::msg::PointCloud2 cloud_odom;
        hatchbed_common::pointcloud::transformPointCloud(
            cloud_base_msg, last_lidar_odom_pose_, cloud_odom);
        cloud_odom.header.stamp    = scan_stamp;
        cloud_odom.header.frame_id = odom_frame_;
        lidar_frame_pub_->publish(cloud_odom);
    }

    // Failure reset (5 consecutive quality-gate failures): the single-frame anchor
    // is stale. Before discarding the accumulated leaf, decide whether its
    // non-smeared travel (reset reference -> last good frame) is worth finalizing
    // into a seam node. This preserves a good submap across the seam and bounds how
    // much a failure poisons the graph; sub-min leaves are discarded as before.
    // Handled here (not in processScan's normal tail) so the frame-distance gate
    // below cannot drop it, and so node creation / resetAnchor live in one place.
    if (failure_reset_requested) {
        const double leaf_travel = (reset_travel_ref_.inverse() * leaf_extent_pose_)
                                       .translation().head<2>().norm();
        const bool make_seam =
            node_min_travel_distance_ > 0.0 &&
            leaf_travel >= node_min_travel_distance_ &&
            current_leaf_map_ && !current_leaf_map_->flat_voxels.empty();

        if (make_seam) {
            // enqueueNodeCreation hands the leaf to the graph writer and rebuilds
            // the anchor (resetAnchor with AnchorReason::FAILURE). It runs its own
            // profiler frame, so finalize the odom profiler first.
            flush_odom_prof();
            enqueueNodeCreation(scan_stamp, cloud_base, /*failure_triggered=*/true);
        } else {
            // Sub-min content: discard the leaf and rebuild the anchor (legacy
            // behavior). The profile_scope lands in the still-active odom frame.
            profile_scope("anchor_reset");
            resetAnchor(scan_stamp, cloud_base, AnchorReason::FAILURE);
        }

        std::lock_guard<std::mutex> dr_lock(dr_mutex_);
        pose_buffer_.expireBefore(scan_stamp - rclcpp::Duration::from_seconds(1.0));
        return;
    }

    // Frame accumulation gate: skip frames where the robot hasn't moved enough.
    // Snapshot T_anchor_dr_ once under dr_mutex_ and reuse it for the gate and the
    // re-anchor distance check below.
    Eigen::Isometry3d T_dr_now;
    {
        std::lock_guard<std::mutex> dr_lock(dr_mutex_);
        T_dr_now = T_anchor_dr_;
    }
    const Eigen::Isometry3d T_delta = T_anchor_dr_at_last_merge_.inverse() * T_dr_now;
    const double frame_dist  = T_delta.translation().head<2>().norm();
    const double frame_angle = Eigen::AngleAxisd(T_delta.linear()).angle();

    if (frame_dist < frame_min_distance_ && frame_angle < frame_min_angle_) {
        std::lock_guard<std::mutex> dr_lock(dr_mutex_);
        pose_buffer_.expireBefore(scan_stamp - rclcpp::Duration::from_seconds(1.0));
        return;
    }
    T_anchor_dr_at_last_merge_ = T_dr_now;

    // Insert frame into leaf voxelmap in anchor-local frame using the best pose
    // estimate. When leaf_require_registration_ the insert is gated on a passed
    // registration so the submap stays non-smeared (no dead-reckoned frames): on a
    // failure the leaf simply stops growing (coverage gap) rather than accumulating
    // a smeared frame, which also makes the seam-node min-travel test meaningful.
    // leaf_extent_pose_ tracks the odom pose of the last frame actually inserted.
    // Pre-voxelize to limit same-frame point density per cell, preserving per-cell
    // capacity for multi-frame viewpoint accumulation.
    if (!leaf_require_registration_ || last_scan_registered_) {
        profile_scope("slam_downsample");
        auto slam_frame = (num_threads_ > 1)
            ? small_gicp::voxelgrid_sampling_tbb(*cloud_base, slam_frame_voxel_size_)
            : small_gicp::voxelgrid_sampling(*cloud_base, slam_frame_voxel_size_);

        profile_scope("slam_insert");
        current_leaf_map_->insert(*slam_frame, T_odom_anchor_.inverse() * last_lidar_odom_pose_);
        leaf_extent_pose_ = last_lidar_odom_pose_;
    }

    // Bounded node spacing (see LOAD_ROBUSTNESS_FOLLOWUPS.md item 3). Cut a node
    // when travel since the last node reaches the max bound AND travel since the
    // last leaf reset reaches the min bound, so every node carries >= min content
    // and spacing is bounded near max regardless of anchor moves between nodes.
    // Both distances are net displacement in the continuous odom frame.
    bool trigger_reanchor = false;
    const double dist_from_node = (node_travel_ref_.inverse() * last_lidar_odom_pose_)
                                      .translation().head<2>().norm();
    const double dist_from_reset = (reset_travel_ref_.inverse() * last_lidar_odom_pose_)
                                       .translation().head<2>().norm();
    if (dist_from_node >= node_travel_distance_ &&
        dist_from_reset >= node_min_travel_distance_) {
        trigger_reanchor = true;
    }

    // In-place single-frame anchor refresh on accumulated rotation since the last
    // anchor build. Restores registration overlap during in-place / slow turning
    // (which never accrues the node travel distance) WITHOUT moving the anchor
    // origin or creating a node, so the leaf map keeps accumulating across it and
    // graph nodes stay distance-based with all rotation viewpoints. Done before
    // finalizing the profiler so its anchor_refresh scope is captured.
    if (!trigger_reanchor) {
        const double rot_since_refresh = Eigen::AngleAxisd(
            anchor_refresh_pose_.linear().transpose() *
            last_lidar_odom_pose_.linear()).angle();
        if (rot_since_refresh >= node_travel_angle_) {
            refreshAnchorInPlace(cloud_base);
        }
    }

    // Finalize the odom profiler before node creation so the worker's anchor-reset
    // profiler starts a clean frame on the same thread-local instance.
    flush_odom_prof();

    if (trigger_reanchor) {
        // Distance-triggered node; failure-triggered nodes are handled above.
        enqueueNodeCreation(scan_stamp, cloud_base, /*failure_triggered=*/false);
    }

    {
        std::lock_guard<std::mutex> dr_lock(dr_mutex_);
        pose_buffer_.expireBefore(scan_stamp - rclcpp::Duration::from_seconds(1.0));
    }
}

void GicpSlamNode::writeScanDiagnostics(const rclcpp::Time& scan_stamp,
                                        std::chrono::steady_clock::time_point t_odom_start) {
    if (!diag_csv_.is_open()) {
        return;
    }

    const double t_odom_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_odom_start).count();
    const double now_s   = scan_stamp.seconds();
    const double scan_dt = (diag_last_scan_stamp_ > 0.0)
        ? 1000.0 * (now_s - diag_last_scan_stamp_) : 0.0;
    diag_last_scan_stamp_ = now_s;
    size_t drops_now;
    {
        std::lock_guard<std::mutex> odom_lock(odom_mutex_);
        drops_now = scan_drops_total_;
    }
    const size_t drops = drops_now - diag_last_drops_;
    diag_last_drops_ = drops_now;

    // Cumulative count of loop closures blocked by the consistency gate (LC
    // thread). A step between rows marks a blocked closure near that scan.
    diag_.lc_rejected = lc_rejected_count_.load(std::memory_order_relaxed);

    // Map re-lock recovery counters (init/recovery thread). reloc_cands is the
    // warranted-candidate count at the last sweep pass; the attempt/success
    // counts are cumulative -- a step marks a BEV recovery attempt / re-anchor.
    diag_.reloc_cands   = reloc_cands_count_.load(std::memory_order_relaxed);
    diag_.reloc_attempt = reloc_attempt_count_.load(std::memory_order_relaxed);
    diag_.reloc_success = reloc_success_count_.load(std::memory_order_relaxed);

    // Ground-truth drift: compare the (final) lidar-odom pose against the
    // time-aligned truth pose. gt_align_ removes the constant offset between
    // the two origins (captured on the first sample) so this is pure drift.
    std::optional<Eigen::Isometry3d> gt_opt;
    {
        std::lock_guard<std::mutex> gt_lock(gt_mutex_);
        gt_opt = gt_buffer_.lookup(scan_stamp);
    }
    if (gt_opt) {
        if (!gt_aligned_) {
            gt_align_   = last_lidar_odom_pose_ * gt_opt->inverse();
            gt_aligned_ = true;
        }
        const Eigen::Isometry3d gt_in_odom = gt_align_ * (*gt_opt);
        const Eigen::Isometry3d T_err = gt_in_odom.inverse() * last_lidar_odom_pose_;
        diag_.gt_valid = true;
        diag_.gt_dx    = T_err.translation().x();
        diag_.gt_dy    = T_err.translation().y();
        diag_.gt_dyaw  = std::atan2(T_err.linear()(1, 0), T_err.linear()(0, 0));
        diag_.gt_dist  = T_err.translation().head<2>().norm();
    }

    // Map->odom correction (SLAM/localization layer) and init state. A healthy
    // map->odom drifts slowly; a step here is the localization "fails badly"
    // event, to be correlated with init-state / hypothesis changes.
    {
        std::lock_guard<std::mutex> tf_lock(tf_mutex_);
        diag_.mo_x   = T_map_odom_.translation().x();
        diag_.mo_y   = T_map_odom_.translation().y();
        diag_.mo_yaw = std::atan2(T_map_odom_.linear()(1, 0), T_map_odom_.linear()(0, 0));
        diag_.prov_x   = T_provisional_offset_.translation().x();
        diag_.prov_y   = T_provisional_offset_.translation().y();
        diag_.prov_yaw = std::atan2(T_provisional_offset_.linear()(1, 0),
                                    T_provisional_offset_.linear()(0, 0));
    }
    diag_.init_state = static_cast<int>(init_state_.load());

    writeDiagRow(scan_stamp, scan_dt, drops, t_odom_ms);
}

// ---------------------------------------------------------------------------
// Lidar odometry
// ---------------------------------------------------------------------------

GicpSlamNode::OdomGateResult GicpSlamNode::evaluateOdomGate(
    const RegistrationResult& gicp,
    const Eigen::Isometry3d& T_init,
    const Info6d& sigma_dr_gate) const
{
    OdomGateResult out;

    // Condition number of H (only valid when converged).
    if (gicp.converged && gicp.num_inliers > 0) {
        Eigen::SelfAdjointEigenSolver<Info6d> eigs(gicp.information,
                                                    Eigen::EigenvaluesOnly);
        const double min_eig = eigs.eigenvalues().minCoeff();
        const double max_eig = eigs.eigenvalues().maxCoeff();
        out.condition = (min_eig > 1e-10)
            ? (max_eig / min_eig)
            : std::numeric_limits<double>::infinity();
    }

    // --- Gate 1: convergence ---
    out.passed = gicp.converged;
    if (!out.passed) {
        out.gate_failed = 1;
        return out;
    }

    // --- Gate 2: minimum inliers ---
    if (gicp.inlier_percent < odom_min_inlier_percent_) {
        out.passed = false;
        out.gate_failed = 2;
        return out;
    }

    // --- Gate 3: H condition number ---
    if (out.condition > max_condition_number_) {
        out.passed = false;
        out.gate_failed = 3;
        return out;
    }

    // GICP covariance in anchor frame (no noise floor yet).
    out.cov_anchor = lidar_utils::computeGicpCovariance(gicp, cov_scale_);

    // --- Gate 4: Mahalanobis check vs dead-reckoning ---
    // sigma_dr_gate accumulates since the last successful registration, matching
    // the innovation window T_diff = T_init^-1 * T_gicp. Skip when near zero (the
    // very first scan in a new window).
    if (sigma_dr_gate.trace() > 1e-10) {
        const Eigen::Isometry3d T_diff = T_init.inverse() * gicp.T_target_source;
        const Pose6d delta = lidar_utils::isometryToPose(T_diff);

        Info6d cov_anchor_with_floor = out.cov_anchor;
        cov_anchor_with_floor += cov_noise_floor_.asDiagonal();

        double D2;
        if (mode_3d_) {
            const Info6d S = cov_anchor_with_floor + sigma_dr_gate;
            const Eigen::Map<const Eigen::Matrix<double, 6, 1>> d6(delta.data());
            D2 = d6.transpose() * S.ldlt().solve(d6);
        } else {
            const Eigen::Matrix3d cov_gicp_3 =
                lidar_utils::extractXYYawInfo(cov_anchor_with_floor);
            const Eigen::Matrix3d sigma_dr_3 =
                lidar_utils::extractXYYawInfo(sigma_dr_gate);
            const Eigen::Matrix3d S = cov_gicp_3 + sigma_dr_3;
            const Eigen::Vector3d d3(delta[kPoseIdxX], delta[kPoseIdxY], delta[kPoseIdxRZ]);
            D2 = d3.transpose() * S.ldlt().solve(d3);
        }

        out.mahal_d2 = D2;
        if (D2 > mahal_threshold_) {
            out.passed = false;
            out.gate_failed = 4;
        }
    }

    return out;
}

bool GicpSlamNode::processLidarOdometry(
    const small_gicp::PointCloud::Ptr& cloud_base,
    const rclcpp::Time& stamp)
{
    // profile_scope calls here are siblings in the odom profiler frame started by
    // onPointCloud (which calls profile::push() before invoking this function).

    small_gicp::PointCloud::Ptr source_cloud = cloud_base;

    diag_ = OdomDiag{};
    diag_.n_in = cloud_base->size();

    profile_scope("odom_downsample");
    if (odom_frame_voxel_size_ > 0.0) {
        source_cloud = (num_threads_ > 1)
            ? small_gicp::voxelgrid_sampling_tbb(*cloud_base, odom_frame_voxel_size_)
            : small_gicp::voxelgrid_sampling(*cloud_base, odom_frame_voxel_size_);
    }

    profile_scope("odom_preprocess");
    auto preprocessed = lidar_utils::preprocessCloud(
        *source_cloud, odom_frame_knn_, odom_frame_cov_floor_, num_threads_);
    if (preprocessed->empty()) {
        return false;
    }
    diag_.n_ds = preprocessed->size();

    // Snapshot the DR pose at the scan stamp and the gate covariance together
    // under dr_mutex_; the lock is released before GICP runs.
    const DrAtScan dr_snap = snapshotDrAtScan(stamp);
    const Eigen::Isometry3d T_dr_at_scan      = dr_snap.T_dr_at_scan;
    const Info6d            sigma_dr_gate_snap = dr_snap.sigma_dr_gate;

    // Initial guess: last known pose (GICP result or DR estimate) + DR delta
    // since that pose. On the first call after an anchor reset, last_lidar_odom_pose_
    // is T_odom_anchor_ and T_anchor_dr_at_last_odom_ is Identity, so this
    // naturally degenerates to T_dr_at_scan.
    const Eigen::Isometry3d T_anchor_base_last =
        T_odom_anchor_.inverse() * last_lidar_odom_pose_;
    const Eigen::Isometry3d T_dr_delta =
        T_anchor_dr_at_last_odom_.inverse() * T_dr_at_scan;
    const Eigen::Isometry3d T_init = T_anchor_base_last * T_dr_delta;
    diag_.dr_delta_t = T_dr_delta.translation().norm();
    diag_.dr_delta_r = Eigen::AngleAxisd(T_dr_delta.linear()).angle();

    profile_scope("odom_gicp");
    small_gicp::RegistrationSetting setting;
    setting.type = small_gicp::RegistrationSetting::VGICP;
    setting.max_correspondence_distance = gicp_max_correspondence_;
    setting.max_iterations = odom_max_iter_;
    setting.num_threads = num_threads_;

    const auto t_gicp0 = std::chrono::steady_clock::now();
    RegistrationResult gicp = lidar_utils::registerRaw(
        *anchor_gicp_map_, *preprocessed, T_init, setting);
    diag_.t_gicp_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_gicp0).count();

    profile_scope("odom_quality");
    OdomGateResult gate = evaluateOdomGate(gicp, T_init, sigma_dr_gate_snap);

    // Two-stage fallback: when the single-stage registration fails the quality
    // gate, retry with a coarse pass (larger cell map, wider correspondence
    // distance) to recover a better alignment, then refine against the normal
    // anchor map from the coarse result. Accept the refined result only if it
    // passes the same gates, so the fallback rescues marginal-overlap matches
    // without lowering the acceptance bar. Mirrors the loop-closure path.
    if (!gate.passed && odom_two_stage_fallback_ && anchor_coarse_gicp_map_) {
        small_gicp::RegistrationSetting coarse_setting;
        coarse_setting.type = small_gicp::RegistrationSetting::VGICP;
        coarse_setting.max_correspondence_distance = odom_coarse_corr_dist_;
        coarse_setting.max_iterations = odom_coarse_max_iter_;
        coarse_setting.num_threads = num_threads_;

        const auto t_fb0 = std::chrono::steady_clock::now();
        const auto coarse = lidar_utils::registerRaw(
            *anchor_coarse_gicp_map_, *preprocessed, T_init, coarse_setting);
        const auto refined = lidar_utils::registerRaw(
            *anchor_gicp_map_, *preprocessed, coarse.T_target_source, setting);
        diag_.t_gicp_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_fb0).count();

        const OdomGateResult refined_gate =
            evaluateOdomGate(refined, T_init, sigma_dr_gate_snap);
        diag_.fallback = refined_gate.passed ? 2 : 1;
        if (refined_gate.passed) {
            gicp = refined;
            gate = refined_gate;
        }
    }

    const double gicp_condition = gate.condition;
    const Info6d cov_anchor     = gate.cov_anchor;
    bool         passed         = gate.passed;
    diag_.gate_failed   = gate.gate_failed;
    diag_.mahal_d2      = gate.mahal_d2;
    diag_.mahal_thr     = mahal_threshold_;
    diag_.anchor_age    = anchor_age_;     // successful regs vs current anchor before this scan
    diag_.anchor_reason = anchor_reason_;

    // Diagnostics from the final (possibly fallback-refined) result. The
    // innovation is the per-scan correction the lidar applies on top of DR.
    {
        const Eigen::Isometry3d innov = T_init.inverse() * gicp.T_target_source;
        diag_.converged   = gicp.converged;
        diag_.iterations  = gicp.iterations;
        diag_.num_inliers = gicp.num_inliers;
        diag_.inlier_pct  = gicp.inlier_percent;
        diag_.condition   = gicp_condition;
        diag_.innov_t     = innov.translation().norm();
        diag_.innov_r     = Eigen::AngleAxisd(innov.linear()).angle();
        diag_.innov_x     = innov.translation().x();
        diag_.innov_y     = innov.translation().y();
        diag_.innov_yaw   = std::atan2(innov.linear()(1, 0), innov.linear()(0, 0));
    }

    if (!passed) {
        HB_DEBUG(this, "[odom] quality gate {} failed (inlier {:.1f}%, cond {:.1f}).",
                 gate.gate_failed, gicp.inlier_percent, gicp_condition);
    }

    T_anchor_dr_at_last_odom_ = T_dr_at_scan;
    diag_.passed = passed;
    last_scan_registered_ = passed;
    if (passed) {
        updateOdomStateOnSuccess(gicp, cov_anchor, sigma_dr_gate_snap, stamp);
    } else if (updateOdomStateOnFailure(gicp, T_init, stamp)) {
        // Consecutive-failure limit hit: request an anchor failure-reset. The
        // rebuild is deferred to processScan, which first decides whether the
        // accumulated (non-smeared) leaf is worth finalizing into a seam node.
        return true;
    }

    return false;
}

GicpSlamNode::DrAtScan GicpSlamNode::snapshotDrAtScan(const rclcpp::Time& stamp) {
    // Look up the dead-reckoning pose at the scan capture time, and snapshot the
    // gate covariance, under dr_mutex_ (pose_buffer_/T_anchor_dr_/sigma_dr_gate_ are
    // written concurrently by onTwist). Distinguishes two miss cases:
    //   - scan newer than buffer: twist not yet integrated; latest T_anchor_dr_ is closest.
    //   - scan older than buffer: trigger scan aged out under worker load; use the oldest
    //     surviving DR pose as a temporally closer proxy than the latest.
    DrAtScan out;

    // Time the acquisition: a large wait here means onTwist (executor thread)
    // was holding dr_mutex_ while descheduled -- mutex blocking, not preemption.
    const auto dr_wt0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);
    const double dr_wait_ns = std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now() - dr_wt0).count();
    diag_.dr_wait_ms += dr_wait_ns * 1e-6;
    instr_dr_wait_ns_ += dr_wait_ns;
    const auto T_dr_opt = pose_buffer_.lookup(stamp);
    if (T_dr_opt) {
        out.T_dr_at_scan = *T_dr_opt;
    } else {
        ++instr_lookup_miss_;
        diag_.lookup_miss = true;
        const auto earliest = pose_buffer_.earliestStamp();
        if (earliest && stamp < *earliest) {
            HB_WARN_THROTTLE(this, get_clock(), 5000,
                "Scan stamp {:.3f}s aged out of pose buffer [{:.3f}, {:.3f}]s "
                "({} entries); using earliest DR pose as initial-guess proxy.",
                stamp.seconds(), earliest->seconds(),
                pose_buffer_.latestStamp().value_or(stamp).seconds(),
                pose_buffer_.size());
            out.T_dr_at_scan = pose_buffer_.lookup(*earliest).value_or(T_anchor_dr_);
        } else {
            HB_WARN_THROTTLE(this, get_clock(), 5000,
                "Pose buffer does not cover scan stamp {:.3f}s; buffer [{:.3f}, {:.3f}]s "
                "({} entries); lidar odometry will use latest DR pose.",
                stamp.seconds(),
                pose_buffer_.earliestStamp().value_or(stamp).seconds(),
                pose_buffer_.latestStamp().value_or(stamp).seconds(),
                pose_buffer_.size());
            out.T_dr_at_scan = T_anchor_dr_;
        }
    }
    out.sigma_dr_gate = sigma_dr_gate_;
    if (const auto latest = pose_buffer_.latestStamp()) {
        diag_.buf_lag_ms = 1000.0 * (stamp - *latest).seconds();
    }
    return out;
}

void GicpSlamNode::updateOdomStateOnSuccess(const RegistrationResult& gicp,
                                            const Info6d& cov_anchor,
                                            const Info6d& sigma_dr_gate_snap,
                                            const rclcpp::Time& stamp) {
    consecutive_failures_      = 0;
    diag_.consec_fail          = 0;
    ++anchor_age_;  // one more successful registration against the current anchor

    // Lidar odom pose in odom frame: T_odom_anchor * T_anchor_base_gicp
    last_lidar_odom_pose_ = T_odom_anchor_ * gicp.T_target_source;
    last_lidar_odom_pose_.linear() =
        Eigen::Quaterniond(last_lidar_odom_pose_.linear()).normalized().toRotationMatrix();
    if (!mode_3d_) {
        // In 2D mode project to a pure-yaw pose so that rx/ry tilt from the 3D
        // GICP does not accumulate into T_odom_anchor_ across anchor resets and
        // cause leaf map frames to diverge from the zeroed node pose used by the
        // pose graph and visualization.
        last_lidar_odom_pose_ = lidar_utils::flatten2d(last_lidar_odom_pose_);
    }

    // Store covariance for the inter-node lidar odometry edge.
    last_lidar_odom_cov_anchor_ = cov_anchor;
    has_lidar_odom_cov_         = true;

    // Reset the gate window so the next scan's innovation is measured from
    // this successful registration, not from the anchor start. Subtract the
    // snapshot (rather than zeroing) under dr_mutex_ so DR covariance that
    // onTwist accumulated during the GICP computation is preserved.
    {
        std::lock_guard<std::mutex> dr_lock(dr_mutex_);
        sigma_dr_gate_ -= sigma_dr_gate_snap;
    }

    // Rotate covariance from anchor frame to odom frame, then add noise floor.
    // Cov_odom = J * cov_anchor * J^T + noise_floor,  J = diag(R, R), R = R_odom_anchor
    const Eigen::Matrix3d R = T_odom_anchor_.linear();
    Info6d J = Info6d::Zero();
    J.block<3, 3>(0, 0) = R;
    J.block<3, 3>(3, 3) = R;
    Info6d cov_odom = J * cov_anchor * J.transpose();
    cov_odom += cov_noise_floor_.asDiagonal();

    nav_msgs::msg::Odometry odom_msg;
    odom_msg.header.stamp    = stamp;
    odom_msg.header.frame_id = odom_frame_;
    odom_msg.child_frame_id  = base_frame_;
    odom_msg.pose.pose       = tf2::toMsg(last_lidar_odom_pose_);
    for (int r = 0; r < 6; r++) {
        for (int c = 0; c < 6; c++) {
            odom_msg.pose.covariance[static_cast<size_t>(r * 6 + c)] =
                cov_odom(r, c);
        }
    }
    lidar_odom_pub_->publish(odom_msg);
}

bool GicpSlamNode::updateOdomStateOnFailure(const RegistrationResult& gicp,
                                            const Eigen::Isometry3d& T_init,
                                            const rclcpp::Time& stamp) {
    consecutive_failures_++;
    ++instr_odom_fail_;
    diag_.consec_fail = consecutive_failures_;

    // Best estimate: last known pose + DR delta since then (same as T_init)
    last_lidar_odom_pose_ = T_odom_anchor_ * T_init;
    last_lidar_odom_pose_.linear() =
        Eigen::Quaterniond(last_lidar_odom_pose_.linear()).normalized().toRotationMatrix();
    if (!mode_3d_) {
        last_lidar_odom_pose_ = lidar_utils::flatten2d(last_lidar_odom_pose_);
    }

    // Phase 0 failure correlation: was the initial guess stale (buffer lag),
    // and how far did GICP move from it? A large innovation with low buffer
    // lag points to degenerate geometry; a large lag points to a stale guess.
    const Eigen::Isometry3d innov = T_init.inverse() * gicp.T_target_source;
    const double innov_t = innov.translation().norm();
    const double innov_r = Eigen::AngleAxisd(innov.linear()).angle();
    double buf_lag = 0.0;
    {
        std::lock_guard<std::mutex> dr_lock(dr_mutex_);
        if (const auto latest = pose_buffer_.latestStamp()) {
            buf_lag = (stamp - *latest).seconds();
        }
    }
    HB_WARN_THROTTLE(this, get_clock(), 1000,
                     "Lidar odom quality gate failed (failures: {} / {}, inlier %: {:.2f}, "
                     "cond: {:.2f}, buffer lag: {:.0f}ms, innovation: {:.3f}m {:.3f}rad)",
                     consecutive_failures_, max_consecutive_failures_, gicp.inlier_percent,
                     diag_.condition, 1000.0 * buf_lag, innov_t, innov_r);

    if (consecutive_failures_ >= max_consecutive_failures_) {
        ++instr_anchor_reset_;  // Phase 0: drift-seam-inducing failure reset
        diag_.anchor_reset = true;
        HB_WARN(this, "Anchor reset after {} consecutive failures.", consecutive_failures_);
        return true;
    }
    return false;
}

void GicpSlamNode::buildAnchorMap(const small_gicp::PointCloud& cloud_base,
                                  const Eigen::Isometry3d& T_place)
{
    profile_scope("anchor_downsample");
    auto downsampled = (num_threads_ > 1)
        ? small_gicp::voxelgrid_sampling_tbb(cloud_base, odom_anchor_voxel_size_)
        : small_gicp::voxelgrid_sampling(cloud_base, odom_anchor_voxel_size_);

    // Place the frame within the anchor frame (Identity at reset; the current
    // anchor-relative pose for an in-place refresh). Covariances are estimated
    // after the transform, so they are correct in the anchor frame.
    if (!T_place.isApprox(Eigen::Isometry3d::Identity())) {
        for (auto& p : downsampled->points) {
            p.head<3>() = T_place.linear() * p.head<3>() + T_place.translation();
        }
    }

    profile_scope("anchor_preprocess");
    auto preprocessed = lidar_utils::preprocessCloud(
        *downsampled, odom_anchor_knn_, 0.0, num_threads_);

    profile_scope("anchor_build_map");
    anchor_gicp_map_ = lidar_utils::buildGicpMap(*preprocessed, odom_anchor_cell_size_);

    // Coarse anchor map (larger cell) for the two-stage odom fallback. Built from
    // the same preprocessed cloud, so the only added cost is the voxelmap build.
    if (odom_two_stage_fallback_) {
        anchor_coarse_gicp_map_ =
            lidar_utils::buildGicpMap(*preprocessed, odom_coarse_cell_size_);
    }

    HB_INFO(this, "Anchor map built.");
}

void GicpSlamNode::refreshAnchorInPlace(const small_gicp::PointCloud::Ptr& cloud_base)
{
    profile_scope("anchor_refresh");
    // Rebuild the single-frame anchor from the current frame, placed at the
    // robot's current pose within the (unchanged) anchor frame so the next
    // registration's initial guess sits on the fresh frame. The anchor origin
    // T_odom_anchor_, the leaf map, and all DR / node bookkeeping are untouched,
    // so the graph node keeps accumulating across the refresh.
    const Eigen::Isometry3d T_anchor_base = T_odom_anchor_.inverse() * last_lidar_odom_pose_;
    buildAnchorMap(*cloud_base, T_anchor_base);

    anchor_refresh_pose_  = last_lidar_odom_pose_;
    consecutive_failures_ = 0;  // fresh target; do not carry stale failures
    anchor_age_           = 0;
    anchor_reason_        = static_cast<int>(AnchorReason::ROTATION);
}

void GicpSlamNode::resetAnchor(
    const rclcpp::Time& scan_stamp,
    const small_gicp::PointCloud::Ptr& cloud_base,
    AnchorReason reason)
{
    // Track the new anchor's lifetime and cause for diagnostics.
    anchor_age_    = 0;
    anchor_reason_ = static_cast<int>(reason);

    // Re-express the DR state in the new anchor frame under dr_mutex_, since
    // pose_buffer_/T_anchor_dr_/sigma_dr_* are written concurrently by onTwist.
    // Distinguishes two miss cases:
    //   - scan newer than buffer: twist not yet integrated; T_anchor_dr_ is closest.
    //   - scan older than buffer: trigger scan aged out under worker load; use the
    //     oldest surviving DR pose to avoid a full-window jump in the anchor origin.
    // The lock is released before the (heavy) buildAnchorMap below.
    Eigen::Isometry3d T_dr_at_scan;
    {
        std::lock_guard<std::mutex> dr_lock(dr_mutex_);
        const auto T_dr_opt = pose_buffer_.lookup(scan_stamp);
        if (T_dr_opt) {
            T_dr_at_scan = *T_dr_opt;
        } else {
            const auto earliest = pose_buffer_.earliestStamp();
            if (earliest && scan_stamp < *earliest) {
                HB_WARN_THROTTLE(this, get_clock(), 5000,
                    "Scan stamp {:.3f}s aged out of pose buffer [{:.3f}, {:.3f}]s "
                    "({} entries); anchor reset will use earliest DR pose as proxy.",
                    scan_stamp.seconds(), earliest->seconds(),
                    pose_buffer_.latestStamp().value_or(scan_stamp).seconds(),
                    pose_buffer_.size());
                T_dr_at_scan = pose_buffer_.lookup(*earliest).value_or(T_anchor_dr_);
            } else {
                HB_WARN_THROTTLE(this, get_clock(), 5000,
                    "Pose buffer does not cover scan stamp {:.3f}s; buffer [{:.3f}, {:.3f}]s "
                    "({} entries); anchor reset will use latest DR pose.",
                    scan_stamp.seconds(),
                    pose_buffer_.earliestStamp().value_or(scan_stamp).seconds(),
                    pose_buffer_.latestStamp().value_or(scan_stamp).seconds(),
                    pose_buffer_.size());
                T_dr_at_scan = T_anchor_dr_;
            }
        }

        // last_lidar_odom_pose_ is always current: GICP result on success, or
        // best estimate (last GICP + DR delta) on failure. Use it as the new anchor.
        T_odom_anchor_ = last_lidar_odom_pose_;

        // Re-express all buffered dead reckoning poses in the new anchor frame.
        pose_buffer_.applyTransform(T_dr_at_scan.inverse());

        // Chain the live DR pose into the new anchor frame rather than resetting to
        // Identity: twists newer than the scan stamp have already been integrated
        // into T_anchor_dr_, and zeroing it would silently drop that motion,
        // leaving subsequent integration (and the poses it pushes into the buffer)
        // offset from the re-expressed buffer entries by up to a scan period of
        // travel on every re-anchor.
        T_anchor_dr_               = T_dr_at_scan.inverse() * T_anchor_dr_;
        T_anchor_dr_at_last_merge_ = Eigen::Isometry3d::Identity();
        T_anchor_dr_at_last_odom_  = Eigen::Isometry3d::Identity();
        last_lidar_odom_pose_      = T_odom_anchor_;
        anchor_refresh_pose_       = T_odom_anchor_;  // rotation tracker starts here
        sigma_dr_                  = Info6d::Zero();
        sigma_dr_gate_             = Info6d::Zero();
    }

    has_lidar_odom_cov_         = false;
    last_lidar_odom_cov_anchor_ = Info6d::Zero();
    current_leaf_map_           = lidar_utils::makeVoxelMap(
        slam_map_voxel_size_, slam_frame_voxel_size_ * slam_frame_voxel_size_);
    anchor_gicp_map_.reset();
    anchor_coarse_gicp_map_.reset();
    consecutive_failures_ = 0;
    last_scan_registered_ = false;

    // The fresh leaf starts at the new anchor origin: the since-reset (min-distance)
    // reference and the leaf's non-smeared extent both begin here. The last-node
    // (max-distance) reference is only re-based when a node is actually created, so
    // a failure reset that creates no node does NOT reset it -- travel toward the
    // next node keeps accumulating across the seam. STARTUP has no prior node, so it
    // seeds both references. createNewNode re-bases node_travel_ref_ after its reset.
    reset_travel_ref_ = T_odom_anchor_;
    leaf_extent_pose_ = T_odom_anchor_;
    if (reason == AnchorReason::STARTUP) {
        node_travel_ref_ = T_odom_anchor_;
    }

    // Seed the leaf map with the first pre-voxelized frame for node accumulation.
    small_gicp::PointCloud::Ptr slam_frame;
    {
        profile_scope("slam_seed");
        slam_frame = (num_threads_ > 1)
            ? small_gicp::voxelgrid_sampling_tbb(*cloud_base, slam_frame_voxel_size_)
            : small_gicp::voxelgrid_sampling(*cloud_base, slam_frame_voxel_size_);
        current_leaf_map_->insert(*slam_frame, Eigen::Isometry3d::Identity());
    }

    // Build odom anchor directly from the raw frame, independent of the leaf map.
    // anchor_downsample, anchor_preprocess, anchor_build_map appear as siblings
    // in whichever profiler frame is currently active.
    buildAnchorMap(*cloud_base);

    if (init_state_ == InitState::STARTUP && graph_->nodeCount() > 0) {
        createStartupProvisionalNode(scan_stamp, slam_frame);
        init_state_ = InitState::SEARCHING;
    }

    HB_INFO(this, "Odometry anchor reset at {:.3f}", T_odom_anchor_);
}

// ---------------------------------------------------------------------------
// Node creation (re-anchor event)
// ---------------------------------------------------------------------------

// Apply one queued NodeCreateRequest to the graph. Runs on the graph-writer
// thread; this is where graph_mutex_ is taken, NOT on the odom worker.
void GicpSlamNode::writeNode(NodeCreateRequest& req) {
    if (!req.leaf_map || req.leaf_map->flat_voxels.empty()) {
        HB_WARN(this, "Graph writer: empty leaf map; skipping node.");
        return;
    }

    HB_DEBUG(this, "Writing new node ...");

    // Node-writer profiler: thread-local to this writer thread.
    profile::push();

    // Build source cloud and GICP maps outside the lock (CPU-intensive).
    profile_scope("extract_source");
    auto source_cloud = lidar_utils::extractSourceCloud(
        *req.leaf_map, slam_map_knn_, num_threads_);

    profile_scope("build_gicp_map");
    auto gicp_map = lidar_utils::buildGicpMap(*source_cloud, slam_map_cell_size_);

    profile_scope("build_coarse_gicp_map");
    auto coarse_gicp_map = lidar_utils::buildGicpMap(*source_cloud, lc_coarse_cell_size_);

    uint64_t new_id;
    {
        profile_scope("graph_update");
        std::lock_guard<std::mutex> lock(graph_mutex_);

        if (startup_provisional_id_) {
            uint64_t prov_id = *startup_provisional_id_;
            HB_INFO(this, "Removing startup provisional node {}.", prov_id);
            graph_->removeNode(prov_id);

            // Reset live tracking states back to startup clean-slate
            startup_provisional_id_   = std::nullopt;
            has_prev_node_lidar_odom_ = false;
        }

        // Node pose = T_graph_odom * T_odom_anchor (the anchor origin), where
        // T_graph_odom excludes the speculative provisional offset: live node
        // poses are always stored in the live-graph frame. During PARTIAL the
        // broadcast T_map_odom_ includes T_provisional_offset_, which
        // updateMapOdomTf() re-applies on top of the node pose; baking it into
        // the pose as well would apply it twice and make map->odom jump by the
        // full offset on every node creation and again on FOUND.
        Eigen::Isometry3d T_graph_odom = T_map_odom_;
        if (init_state_ == InitState::PARTIAL) {
            std::lock_guard<std::mutex> tf_lock(tf_mutex_);
            T_graph_odom = T_provisional_offset_.inverse() * T_map_odom_;
        }
        const Eigen::Isometry3d T_map_node = T_graph_odom * req.T_odom_anchor;
        Pose6d pose = lidar_utils::isometryToPose(T_map_node);

        const bool     has_prev = graph_->nodeCount() > 0;
        const uint64_t prev_id  = has_prev ? graph_->latestNodeId() : 0;

        // Odom-frame anchor origin of the previous node (before it is overwritten
        // below). The inter-node odometry edge delta is the displacement between
        // consecutive node origins, computed directly here so it stays consistent
        // with node placement even when T_odom_anchor_ moved between nodes (e.g. a
        // failure reset or an in-place rotation refresh). Also used for diagnostics.
        const Eigen::Isometry3d prev_node_anchor_odom = latest_node_anchor_odom_pose_;
        const bool diag_node = diag_csv_.is_open();
        Eigen::Isometry3d diag_prev_pose_pre = Eigen::Isometry3d::Identity();
        Eigen::Isometry3d diag_mo_pre        = Eigen::Isometry3d::Identity();
        if (diag_node) {
            if (has_prev) {
                diag_prev_pose_pre = lidar_utils::poseToIsometry(*graph_->getNode(prev_id).pose);
            }
            std::lock_guard<std::mutex> tf_lock(tf_mutex_);
            diag_mo_pre = T_map_odom_;
        }

        latest_node_anchor_odom_pose_ = req.T_odom_anchor;

        new_id          = graph_->addNode(
            pose, std::move(req.leaf_map), std::move(gicp_map));
        graph_->getNode(new_id).coarse_gicp_map = std::move(coarse_gicp_map);
        latest_node_id_ = new_id;
        has_any_node_   = true;

        const Eigen::Isometry3d diag_new_pose_pre =
            lidar_utils::poseToIsometry(*graph_->getNode(new_id).pose);
        double diag_edge_t = 0.0, diag_edge_r = 0.0;
        int    diag_edge_src = 0;  // 0 none, 1 GICP, 2 DR-fallback

        // Single lidar odometry edge from node_{N-1} to node_N. The delta is the
        // odom-frame displacement between the two node origins (previous node's
        // anchor pose to this node's anchor pose), so it matches where the node was
        // placed regardless of any anchor moves between creations. The covariance
        // provenance (GICP vs DR fallback) is saved at node_{N-1} creation.
        if (has_prev && has_prev_node_lidar_odom_) {
            const Eigen::Isometry3d edge_delta =
                prev_node_anchor_odom.inverse() * req.T_odom_anchor;
            Pose6d delta = lidar_utils::isometryToPose(edge_delta);
            if (!mode_3d_) {
                delta = lidar_utils::flatten2d(delta);
            }

            Info6d cov = prev_node_lidar_odom_cov_;
            cov += cov_noise_floor_.asDiagonal();

            Info6d information;
            if (mode_3d_) {
                information = (cov + 1e-6 * Info6d::Identity()).inverse();
            } else {
                const Eigen::Matrix3d cov_3 = lidar_utils::extractXYYawInfo(cov);
                information = lidar_utils::embedXYYawInfo(
                    (cov_3 + 1e-6 * Eigen::Matrix3d::Identity()).inverse().eval());
            }

            graph_->addOdometryEdge(prev_id, new_id, delta, information);

            diag_edge_t   = edge_delta.translation().head<2>().norm();
            diag_edge_r   = std::abs(Eigen::AngleAxisd(edge_delta.linear()).angle());
            diag_edge_src = prev_node_lidar_odom_from_gicp_ ? 1 : 2;

            // Phase 0: flag the provenance of this odometry constraint. A
            // DR-fallback edge marks an anchor period with no successful GICP --
            // a drift seam the live subgraph cannot internally correct.
            HB_DEBUG(this, "Odometry edge {} -> {} ({})", prev_id, new_id,
                    prev_node_lidar_odom_from_gicp_ ? "GICP" : "DR-fallback");
        }

        // Save the covariance (and its provenance) for the edge to the next node.
        // Precomputed on the worker (req) since sigma_dr_ has since been zeroed by
        // the worker's resetAnchor; the edge delta is computed from node origins.
        prev_node_lidar_odom_cov_       = req.edge_cov;
        prev_node_lidar_odom_from_gicp_ = req.edge_from_gicp;
        has_prev_node_lidar_odom_       = true;

        if (graph_->isLocalizationOnly()) {
            // Strict eviction (no BFS check) when the live graph has no real edges
            // to the loaded static subgraph yet; the BFS check would block all
            // evictions because no temp node is reachable from the loaded nodes.
            const bool strict = (init_state_ == InitState::SEARCHING ||
                                 init_state_ == InitState::PARTIAL);
            graph_->trimTempNodes(max_temp_nodes_, strict);
        }

        graph_->optimize(ceres_max_iterations_);

        updateMapOdomTf();
        publish_heavy_pending_ = true;
        const rclcpp::Time stamp = now();
        publishGraphMarkers(stamp);

        HB_INFO(this, "Node {} created  (nodes: {}  edges: {}  temp: {})",
                new_id, graph_->nodeCount(), graph_->edgeCount(), graph_->tempNodeCount());

        if (diag_node) {
            // optimize() shift of the new and previous nodes (how far the graph
            // moved them from where odometry placed them).
            const Eigen::Isometry3d new_post =
                lidar_utils::poseToIsometry(*graph_->getNode(new_id).pose);
            const double new_dt = (new_post.translation() - diag_new_pose_pre.translation())
                                      .head<2>().norm();
            const double new_dr = std::abs(Eigen::AngleAxisd(
                diag_new_pose_pre.linear().transpose() * new_post.linear()).angle());
            double prev_dt = 0.0, prev_dr = 0.0;
            if (has_prev && graph_->hasNode(prev_id)) {
                const Eigen::Isometry3d prev_post =
                    lidar_utils::poseToIsometry(*graph_->getNode(prev_id).pose);
                prev_dt = (prev_post.translation() - diag_prev_pose_pre.translation())
                              .head<2>().norm();
                prev_dr = std::abs(Eigen::AngleAxisd(
                    diag_prev_pose_pre.linear().transpose() * prev_post.linear()).angle());
            }
            // map->odom jump produced by this node creation.
            Eigen::Isometry3d mo_post;
            { std::lock_guard<std::mutex> tf_lock(tf_mutex_); mo_post = T_map_odom_; }
            const double mo_dt = (mo_post.translation() - diag_mo_pre.translation())
                                     .head<2>().norm();
            const double mo_dr = std::abs(Eigen::AngleAxisd(
                diag_mo_pre.linear().transpose() * mo_post.linear()).angle());
            // Anchor displacement since the previous node (a DR failure-seam moves
            // the anchor between nodes; should otherwise match the odom edge).
            const Eigen::Isometry3d anchor_delta =
                prev_node_anchor_odom.inverse() * req.T_odom_anchor;
            const double anchor_dt = anchor_delta.translation().head<2>().norm();
            const double anchor_dr = std::abs(Eigen::AngleAxisd(anchor_delta.linear()).angle());
            const char* src = diag_edge_src == 1 ? "GICP" : (diag_edge_src == 2 ? "DR" : "none");
            // Leaf non-smeared travel finalized into this node (snapshotted on the
            // worker). Confirms every node carries >= node_min_travel.
            const double leaf_travel = req.leaf_travel;

            HB_INFO(this,
                "Node {} diag: optimize shift new {:.3f}m/{:.3f}rad prev[{}] {:.3f}m/{:.3f}rad | "
                "odom edge {:.3f}m/{:.3f}rad ({}) | leaf travel {:.3f}m | anchor moved since "
                "prev node {:.3f}m/{:.3f}rad | map->odom jump {:.3f}m/{:.3f}rad | init_state {}",
                new_id, new_dt, new_dr, prev_id, prev_dt, prev_dr,
                diag_edge_t, diag_edge_r, src, leaf_travel, anchor_dt, anchor_dr, mo_dt, mo_dr,
                static_cast<int>(init_state_.load()));
        }
    }

    // Enqueue loop closure work. Done after optimization so the LC thread sees
    // post-optimization node poses when computing initial GICP guesses.
    {
        std::lock_guard<std::mutex> lock(lc_mutex_);
        lc_queue_.emplace(new_id, source_cloud);
    }
    lc_cv_.notify_one();

    // Enqueue for initialization if we haven't found our place yet
    if (init_state_ == InitState::SEARCHING || init_state_ == InitState::PARTIAL) {
        std::lock_guard<std::mutex> lock(init_mutex_);
        init_queue_.emplace(new_id, source_cloud);
        init_cv_.notify_one();
    }

    profile::pop();
    profile::finalize();
    HB_INFO(this, "Node {} write profile:{}", new_id, profile::get());
}

// Odom-worker side of node creation: snapshot the inputs, hand them to the graph
// writer, and immediately rebuild the worker-private anchor. Never takes
// graph_mutex_, so node-creation contention cannot stall scan processing.
void GicpSlamNode::enqueueNodeCreation(
    const rclcpp::Time& scan_stamp,
    const small_gicp::PointCloud::Ptr& cloud_base,
    bool failure_triggered)
{
    if (!current_leaf_map_ || current_leaf_map_->flat_voxels.empty()) {
        HB_WARN(this, "Skipping node creation: leaf map is empty.");
        return;
    }

    NodeCreateRequest req;
    req.T_odom_anchor     = T_odom_anchor_;
    req.leaf_travel       = (reset_travel_ref_.inverse() * leaf_extent_pose_)
                                .translation().head<2>().norm();

    // Covariance + provenance for this node's outgoing odometry edge. sigma_dr_ is
    // read under dr_mutex_ before the resetAnchor() below zeroes it; the rest is
    // worker-private state.
    Info6d sigma_dr_snapshot;
    {
        std::lock_guard<std::mutex> dr_lock(dr_mutex_);
        sigma_dr_snapshot = sigma_dr_;
    }
    req.edge_cov       = has_lidar_odom_cov_ ? last_lidar_odom_cov_anchor_ : sigma_dr_snapshot;
    req.edge_from_gicp = has_lidar_odom_cov_;
    req.leaf_map       = std::move(current_leaf_map_);  // fresh one allocated in resetAnchor

    {
        std::lock_guard<std::mutex> lock(node_mutex_);
        node_queue_.push(std::move(req));
    }
    node_cv_.notify_one();

    // Immediately rebuild the worker-private anchor so GICP resumes on the next
    // scan, then re-base the last-node travel reference. No graph lock involved.
    profile::push();
    profile_scope("anchor_reset");
    resetAnchor(scan_stamp, cloud_base,
                failure_triggered ? AnchorReason::FAILURE : AnchorReason::NODE);
    node_travel_ref_ = T_odom_anchor_;
    profile::pop();
    profile::finalize();
}

// Graph-writer thread loop: drain node_queue_ and apply each request.
void GicpSlamNode::nodeWriterFunc() {
    while (true) {
        NodeCreateRequest req;
        {
            std::unique_lock<std::mutex> lock(node_mutex_);
            node_cv_.wait(lock, [this] {
                return !node_queue_.empty() || node_shutdown_; });
            if (node_shutdown_ && node_queue_.empty()) {
                return;
            }
            req = std::move(node_queue_.front());
            node_queue_.pop();
        }
        writeNode(req);
    }
}

void GicpSlamNode::createStartupProvisionalNode(
    const rclcpp::Time& scan_stamp,
    const small_gicp::PointCloud::Ptr& slam_frame)
{
    // Build an independent leaf map from the pre-voxelized seed frame so the
    // provisional node has no aliasing with the live accumulator (current_leaf_map_).
    auto own_leaf_map = lidar_utils::makeVoxelMap(
        slam_map_voxel_size_, slam_frame_voxel_size_ * slam_frame_voxel_size_);
    own_leaf_map->insert(*slam_frame, Eigen::Isometry3d::Identity());

    auto source_cloud = lidar_utils::extractSourceCloud(*own_leaf_map, slam_map_knn_, num_threads_);
    auto gicp_map = lidar_utils::buildGicpMap(*source_cloud, slam_map_cell_size_);
    auto coarse_gicp_map = lidar_utils::buildGicpMap(*source_cloud, lc_coarse_cell_size_);

    uint64_t new_id;
    {
        std::lock_guard<std::mutex> lock(graph_mutex_);

        const Eigen::Isometry3d T_map_node = T_map_odom_ * T_odom_anchor_;
        Pose6d pose = lidar_utils::isometryToPose(T_map_node);

        new_id = graph_->addNode(pose, own_leaf_map, gicp_map);
        graph_->getNode(new_id).coarse_gicp_map = coarse_gicp_map;

        latest_node_id_ = new_id;
        latest_node_anchor_odom_pose_ = T_odom_anchor_;
        has_any_node_ = true;
        startup_provisional_id_ = new_id;

        if (graph_->isLocalizationOnly()) {
            graph_->trimTempNodes(max_temp_nodes_, /*strict=*/true);
        }

        graph_->optimize(ceres_max_iterations_);
        updateMapOdomTf();
        publish_heavy_pending_ = true;
        publishGraphMarkers(now());

        HB_INFO(this, "Created startup provisional node {} for instant localization.", new_id);
    }

    // Enqueue for background initialization thread
    {
        std::lock_guard<std::mutex> lock(init_mutex_);
        init_queue_.emplace(new_id, source_cloud);
        init_cv_.notify_one();
    }
}

bool GicpSlamNode::loopClosureCorrectionOk(const Eigen::Isometry3d& init_guess,
                                           const Eigen::Isometry3d& refined,
                                           double& rot_corr, double& trans_corr) const {
    // The correction the loop closure introduces relative to what the graph
    // already believes (init_guess and refined are both T_target_source for the
    // same candidate pair). AngleAxis angle equals the yaw magnitude in 2D mode.
    const Eigen::Isometry3d corr = init_guess.inverse() * refined;
    rot_corr   = Eigen::AngleAxisd(corr.rotation()).angle();
    trans_corr = corr.translation().head<2>().norm();

    if (lc_max_heading_correction_ > 0.0 && rot_corr > lc_max_heading_correction_) {
        return false;
    }
    if (lc_max_trans_correction_ > 0.0 && trans_corr > lc_max_trans_correction_) {
        return false;
    }
    return true;
}

void GicpSlamNode::lcThreadFunc() {
    applyBackgroundScheduling("LC", lc_thread_nice_);
    size_t lc_batch_count = 0;

    while (true) {
        uint64_t new_id;
        small_gicp::PointCloud::Ptr source;

        HB_DEBUG(this, "Waiting for work item ...");
        // Wait for a work item.
        {
            std::unique_lock<std::mutex> lock(lc_mutex_);
            lc_cv_.wait(lock, [this] {
                return !lc_queue_.empty() || !lc_running_;
            });
            if (!lc_running_ && lc_queue_.empty()) {
                HB_INFO(this, "Exiting processing loop ...");
                return;
            }
            new_id = lc_queue_.front().first;
            source = std::move(lc_queue_.front().second);
            lc_queue_.pop();
        }

        bool do_publish_heavy = publish_heavy_pending_.exchange(false);
        if (do_publish_heavy) {
            profile_scope("publish_heavy");
            publishHeavy(now());  // self-locking: snapshots, then builds/publishes unlocked
        }

        // LC profiler: one frame per candidate batch on the LC thread.
        profile::push();

        // Snapshot everything needed for GICP under a brief graph lock.
        // gicp_map shared_ptrs keep candidate maps alive even if the node is
        // later evicted by trimTempNodes.
        struct CandSnap {
            uint64_t              id;
            Eigen::Isometry3d     init_T;
            small_gicp::GaussianVoxelMap::Ptr gicp_map;
            small_gicp::GaussianVoxelMap::Ptr coarse_gicp_map;
        };
        std::vector<CandSnap> snaps;

        double search_radius, corr_dist, attempt_trans, attempt_rot;
        double coarse_corr_dist, min_inlier_percent, coarse_min_inlier_percent;
        int    max_iter, ceres_max_iter, coarse_max_iter;
        {
            profile_scope("graph_snapshot");
            std::lock_guard<std::mutex> lock(graph_mutex_);
            if (!graph_->hasNode(new_id)) {
                profile::pop();
                profile::finalize();
                continue;
            }

            search_radius             = lc_search_radius_;
            corr_dist                 = gicp_max_correspondence_;
            max_iter                  = gicp_max_iterations_;
            min_inlier_percent        = lc_min_inlier_percent_;
            attempt_trans             = lc_attempt_trans_threshold_;
            attempt_rot               = lc_attempt_rot_threshold_;
            ceres_max_iter            = ceres_max_iterations_;
            coarse_corr_dist          = lc_coarse_corr_dist_;
            coarse_max_iter           = lc_coarse_max_iter_;
            coarse_min_inlier_percent = lc_coarse_min_inlier_percent_;

            const Eigen::Isometry3d T_map_new =
                lidar_utils::poseToIsometry(*graph_->getNode(new_id).pose);

            for (uint64_t cand_id :
                 graph_->findLoopClosureCandidates(new_id, search_radius)) {
                if (!graph_->hasNode(cand_id)) continue;
                const MapNode& cand = graph_->getNode(cand_id);
                if (!cand.gicp_map) continue;

                const Eigen::Isometry3d T_map_cand =
                    lidar_utils::poseToIsometry(*cand.pose);
                const Eigen::Isometry3d init_T = T_map_cand.inverse() * T_map_new;

                if (graph_->wasAttempted(
                        new_id, cand_id, init_T, attempt_trans, attempt_rot)) {
                    continue;
                }

                snaps.push_back({cand_id, init_T, cand.gicp_map, cand.coarse_gicp_map});
            }
        }

        do_publish_heavy = publish_heavy_pending_.exchange(false);
        bool any_edge_added = false;

        // Run GICP registrations without the graph lock (the expensive part).
        // Multi-resolution strategy: coarse stage refines the initial guess, then
        // fine stage produces the accurate alignment and information matrix.
        // Candidates without a coarse map (e.g. loaded nodes) fall through directly
        // to the fine stage using the graph-pose initial guess.
        small_gicp::RegistrationSetting coarse_setting;
        coarse_setting.type = small_gicp::RegistrationSetting::VGICP;
        coarse_setting.max_correspondence_distance = coarse_corr_dist;
        coarse_setting.max_iterations              = coarse_max_iter;
        coarse_setting.num_threads                 = num_threads_;

        small_gicp::RegistrationSetting fine_setting;
        fine_setting.type = small_gicp::RegistrationSetting::VGICP;
        fine_setting.max_correspondence_distance = corr_dist;
        fine_setting.max_iterations              = max_iter;
        fine_setting.num_threads                 = num_threads_;

        for (const auto& snap : snaps) {
            // Stage 1: coarse alignment to improve initial guess.
            Eigen::Isometry3d fine_init_T = snap.init_T;
            if (snap.coarse_gicp_map) {
                profile_scope("lc_gicp_coarse");
                auto coarse_result = lidar_utils::registerClouds(
                    *snap.coarse_gicp_map, *source, snap.init_T, coarse_setting,
                    coarse_min_inlier_percent);
                if (!coarse_result) {
                    std::lock_guard<std::mutex> lock(graph_mutex_);
                    if (graph_->hasNode(new_id) && graph_->hasNode(snap.id)) {
                        graph_->recordLoopClosureAttempt(new_id, snap.id, snap.init_T);
                    }
                    continue;
                }
                fine_init_T = coarse_result->T_target_source;
            }

            // Stage 2: fine alignment using coarse result (or graph pose) as initial guess.
            profile_scope("lc_gicp_fine");
            auto result = lidar_utils::registerClouds(
                *snap.gicp_map, *source, fine_init_T, fine_setting, min_inlier_percent);

            // Add the edge (or record the attempt) under the graph lock.
            // optimize() is batched after the loop to avoid holding graph_mutex_
            // for 4-7 serial Ceres calls when a node matches multiple candidates.
            profile_scope("graph_update");
            std::lock_guard<std::mutex> lock(graph_mutex_);
            if (!graph_->hasNode(new_id) || !graph_->hasNode(snap.id)) {
                continue;
            }

            if (result) {
                // Consistency gate: reject a high-inlier match whose implied
                // correction is grossly inconsistent with the trusted live odom
                // (measured vs the original graph-pose guess snap.init_T, not the
                // coarse-refined fine_init_T, since the coarse stage can itself
                // introduce the bogus rotation). This guards against a wrong,
                // rotated match in repetitive geometry snapping the whole graph.
                double rot_corr = 0.0, trans_corr = 0.0;
                if (!loopClosureCorrectionOk(snap.init_T, result->T_target_source,
                                             rot_corr, trans_corr)) {
                    HB_WARN(this,
                            "Rejected loop closure node {} -> {}: correction rot {:.1f} deg / "
                            "trans {:.2f} m exceeds bound (rot<={:.1f} deg, trans<={:.2f} m) "
                            "despite {:.1f}% inliers -- likely a wrong match in repetitive "
                            "geometry",
                            new_id, snap.id, rot_corr * 180.0 / M_PI, trans_corr,
                            lc_max_heading_correction_ * 180.0 / M_PI, lc_max_trans_correction_,
                            result->inlier_percent);
                    lc_rejected_count_.fetch_add(1, std::memory_order_relaxed);
                    graph_->recordLoopClosureAttempt(new_id, snap.id, snap.init_T);
                    continue;
                }

                // T_target_source = T_cand_new; delta = T_new_cand (from=new, to=cand)
                Pose6d delta =
                    lidar_utils::isometryToPose(result->T_target_source.inverse());

                Info6d cov_lc = lidar_utils::computeGicpCovariance(*result, cov_scale_);
                cov_lc += cov_noise_floor_.asDiagonal();

                Info6d information;
                if (mode_3d_) {
                    information = cov_lc.inverse();
                } else {
                    const Eigen::Matrix3d cov_3 = lidar_utils::extractXYYawInfo(cov_lc);
                    information = lidar_utils::embedXYYawInfo(cov_3.inverse().eval());
                }
                graph_->addLoopClosureEdge(new_id, snap.id, delta, information);
                HB_INFO(this, "Loop closure: node {} -> {} (inliers %: {:.2f})", new_id, snap.id,
                        result->inlier_percent);
                any_edge_added  = true;
                do_publish_heavy = true;
            } else {
                graph_->recordLoopClosureAttempt(new_id, snap.id, snap.init_T);
            }
        }

        // One optimize() for the whole candidate batch — cuts 4-7 serial locked
        // Ceres calls (one per LC edge) down to one.
        if (any_edge_added) {
            profile_scope("graph_optimize");
            std::lock_guard<std::mutex> lock(graph_mutex_);
            graph_->optimize(ceres_max_iter);
            updateMapOdomTf();
            publishGraphMarkers(now());
        }

        if (do_publish_heavy) {
            profile_scope("publish_heavy");
            publishHeavy(now());  // self-locking: snapshots, then builds/publishes unlocked
        }

        profile::pop();
        profile::finalize();
        if (++lc_batch_count % 10 == 0) {
            HB_INFO(this, "LC profile (node {}, {} candidates):{}", new_id, snaps.size(),
                    profile::get());
        }
    }
}

void GicpSlamNode::initThreadFunc() {
    applyBackgroundScheduling("init/recovery", recovery_thread_nice_);
    HB_INFO(this, "Started initialization thread to register with existing map.");

    // Build the aggregate BEV map image from all loaded nodes under graph lock.
    {
        std::lock_guard<std::mutex> lock(graph_mutex_);
        std::vector<const MapNode*> loaded_nodes;
        for (const auto& [id, node] : graph_->nodes()) {
            if (node.is_loaded && node.leaf_map) {
                loaded_nodes.push_back(&node);
            }
        }
        aggregate_bev_ = buildAggregateBevImage(loaded_nodes, bev_params_, num_threads_);
    }

    if (aggregate_bev_.image.empty()) {
        // No loaded map (or no loaded clouds): there is nothing to globally
        // localize against, so skip the search phase and run the self-driven
        // map re-lock recovery sweep (which builds its own reference from older
        // live nodes in full-SLAM mode).
        HB_INFO(this, "Init thread: no loaded map BEV; running recovery sweep only.");
        runRecoverySweep();
        return;
    }
    HB_INFO(this, "Init thread: BEV map image built: {}x{} pixels at {:.3f}m/pixel.",
            aggregate_bev_.image.cols, aggregate_bev_.image.rows, aggregate_bev_.resolution);

    publishBevMap(now());

    // Self-evaluation: test sub-step yaw offsets to characterize localization accuracy.
    if (bev_eval_enabled_) {
        std::vector<const MapNode*> loaded_nodes;
        {
            std::lock_guard<std::mutex> lock(graph_mutex_);
            for (const auto& [id, node] : graph_->nodes()) {
                if (node.is_loaded && node.leaf_map) loaded_nodes.push_back(&node);
            }
        }
        evaluateBevLocalization(
            loaded_nodes, aggregate_bev_, bev_params_, init_top_m_gicp_, num_threads_);

        BevGicpEvalSettings gicp_eval;
        gicp_eval.coarse_corr_dist          = lc_coarse_corr_dist_;
        gicp_eval.coarse_max_iter           = lc_coarse_max_iter_;
        gicp_eval.coarse_min_inlier_percent = lc_coarse_min_inlier_percent_;
        gicp_eval.fine_corr_dist            = gicp_max_correspondence_;
        gicp_eval.fine_max_iter             = gicp_max_iterations_;
        gicp_eval.fine_min_inlier_percent   = init_min_inlier_percent_;
        gicp_eval.source_knn                = slam_map_knn_;
        gicp_eval.max_m                     = std::max(init_top_m_gicp_ + 3, 10);
        evaluateBevGicpTopM(
            loaded_nodes, aggregate_bev_, bev_params_, gicp_eval, num_threads_);
    }

    // GICP settings mirror the loop closure thread.
    small_gicp::RegistrationSetting coarse_setting;
    coarse_setting.type = small_gicp::RegistrationSetting::VGICP;
    coarse_setting.max_correspondence_distance = lc_coarse_corr_dist_;
    coarse_setting.max_iterations              = lc_coarse_max_iter_;
    coarse_setting.num_threads                 = num_threads_;

    small_gicp::RegistrationSetting fine_setting;
    fine_setting.type = small_gicp::RegistrationSetting::VGICP;
    fine_setting.max_correspondence_distance = gicp_max_correspondence_;
    fine_setting.max_iterations              = gicp_max_iterations_;
    fine_setting.num_threads                 = num_threads_;

    // Most recently announced PARTIAL anchor, used to log the initial PARTIAL
    // transition and subsequent anchor changes (new seed or moved transform).
    bool              partial_announced     = false;
    uint64_t          last_partial_seed_live = 0;
    uint64_t          last_partial_seed_map  = 0;
    Eigen::Isometry3d last_partial_T         = Eigen::Isometry3d::Identity();

    // Node-local source clouds, cached by node id and reused across hypotheses and
    // queue items. Leaf maps are static after node creation, so a node's extracted
    // cloud never changes; re-extracting it per (hypothesis, node) pass under
    // graph_mutex_ was the dominant init-thread cost and a major source of lock
    // contention with the scan worker. Init-thread-private: no lock needed.
    std::unordered_map<uint64_t, small_gicp::PointCloud::Ptr> cloud_cache;

    while (true) {
        uint64_t live_id;
        small_gicp::PointCloud::Ptr live_cloud;
        size_t   queue_depth_after_pop = 0;

        // 1. Wait for a new live node
        {
            std::unique_lock<std::mutex> lock(init_mutex_);
            init_cv_.wait(lock, [this] {
                return !init_queue_.empty() || !init_running_ || init_shutdown_; });
            if (init_shutdown_) return;  // node is being destroyed
            // Global-init phase is done (FOUND, or never started); fall through to
            // the recovery sweep rather than exiting the thread.
            if (!init_running_ && init_queue_.empty()) break;

            live_id = init_queue_.front().first;
            live_cloud = std::move(init_queue_.front().second);
            init_queue_.pop();
            queue_depth_after_pop = init_queue_.size();
        }

        // Wall-clock timing of the per-node init work. If processing one node takes
        // longer than the node-creation interval, the init thread falls behind: it
        // re-scores a stale snapshot while the robot drives on (the "not keeping up"
        // failure mode). A growing queue_depth_after_pop confirms the backlog.
        const auto t_item_start = std::chrono::steady_clock::now();
        if (queue_depth_after_pop > 0) {
            HB_WARN(this, "Init thread behind: {} node(s) queued behind node {}.",
                    queue_depth_after_pop, live_id);
        }

        // 2. Build query BEV from the live node cloud and run multi-angle NCC.
        cv::Mat query_bev = buildQueryBevImage(*live_cloud, bev_params_);
        auto debug = matchBevTemplatesDebug(aggregate_bev_, query_bev, bev_params_);
        const auto& matches = debug.matches;
        HB_DEBUG(this, "Init thread: BEV NCC produced {} candidates for node {}.",
                 matches.size(), live_id);
        publishBevDebug(debug, now());

        // 3. Snapshot current live node pose and IDs under graph lock.
        std::vector<uint64_t> current_live_ids;
        Eigen::Isometry3d T_live_node;
        {
            std::lock_guard<std::mutex> lock(graph_mutex_);

            // Purge hypotheses whose seed nodes have been removed (startup
            // provisional replacement, strict temp eviction). A stale seed
            // must not reach the FOUND/PARTIAL edge creation below.
            hypotheses_.erase(
                std::remove_if(hypotheses_.begin(), hypotheses_.end(),
                    [this](const InitHypothesis& h) {
                        return !graph_->hasNode(h.seed_live_id) ||
                               !graph_->hasNode(h.seed_map_id);
                    }),
                hypotheses_.end());

            if (!graph_->hasNode(live_id)) continue;
            T_live_node = lidar_utils::poseToIsometry(*graph_->getNode(live_id).pose);
            for (const auto& [id, node] : graph_->nodes()) {
                if (!node.is_loaded) current_live_ids.push_back(id);
            }
        }

        // 4. Attempt coarse + fine GICP on the top-M BEV candidates.
        size_t top_m = std::min<size_t>(static_cast<size_t>(init_top_m_gicp_), matches.size());
        for (size_t i = 0; i < top_m; ++i) {
            const auto& match = matches[i];
            HB_DEBUG(this, "  BEV candidate {}: score={:.3f} x={:.2f} y={:.2f} "
                           "theta={:.1f}deg",
                     i, match.score, match.x, match.y,
                     match.theta * 180.0f / static_cast<float>(M_PI));

            // Find the loaded map node nearest to the BEV-estimated position.
            uint64_t map_id = 0;
            double nearest_dist = std::numeric_limits<double>::max();
            Eigen::Isometry3d T_map_node;
            small_gicp::GaussianVoxelMap::Ptr coarse_map;
            small_gicp::GaussianVoxelMap::Ptr fine_map;
            {
                std::lock_guard<std::mutex> lock(graph_mutex_);
                for (const auto& [id, node] : graph_->nodes()) {
                    if (!node.is_loaded) continue;
                    Eigen::Isometry3d T = lidar_utils::poseToIsometry(*node.pose);
                    double d = std::hypot(T.translation().x() - static_cast<double>(match.x),
                                         T.translation().y() - static_cast<double>(match.y));
                    if (d < nearest_dist) {
                        nearest_dist = d;
                        map_id = id;
                        T_map_node = T;
                        coarse_map = node.coarse_gicp_map;
                        fine_map   = node.gicp_map;
                    }
                }
            }
            if (!fine_map) {
                HB_DEBUG(this, "  candidate {}: map node {} has no gicp_map, skipping.",
                         i, map_id);
                continue;
            }

            // Build initial transform from BEV estimate: position from NCC peak,
            // z from nearest map node, yaw from NCC rotation angle.
            double z_map = T_map_node.translation().z();
            Eigen::Isometry3d T_map_live = Eigen::Isometry3d::Identity();
            T_map_live.translation() = Eigen::Vector3d(
                static_cast<double>(match.x), static_cast<double>(match.y), z_map);
            T_map_live.linear() = Eigen::AngleAxisd(
                static_cast<double>(match.theta),
                Eigen::Vector3d::UnitZ()).toRotationMatrix();
            Eigen::Isometry3d T_init = T_map_node.inverse() * T_map_live;

            // Coarse GICP stage.
            Eigen::Isometry3d fine_init_T = T_init;
            if (coarse_map) {
                auto coarse_result = lidar_utils::registerClouds(
                    *coarse_map, *live_cloud, T_init, coarse_setting,
                    lc_coarse_min_inlier_percent_);
                if (!coarse_result) {
                    HB_DEBUG(this, "  candidate {}: {} -> {} coarse GICP failed, skipping.",
                             i, live_id, map_id);
                    continue;
                }
                fine_init_T = coarse_result->T_target_source;
            }

            // Fine GICP stage.
            auto fine_result = lidar_utils::registerClouds(
                *fine_map, *live_cloud, fine_init_T, fine_setting,
                static_cast<double>(init_min_inlier_percent_));
            HB_DEBUG(this, "  candidate {}: {} -> {} fine GICP: {}",
                     i, live_id, map_id, fine_result ? "PASS" : "FAIL");
            if (!fine_result) continue;

            Eigen::Isometry3d T_seed_verified = fine_result->T_target_source;
            Eigen::Isometry3d T_map_live_sub  =
                T_map_node * T_seed_verified * T_live_node.inverse();

            // Merge or add hypothesis.
            bool merged = false;
            for (auto& hyp : hypotheses_) {
                double t_diff = (hyp.T_map_live_subgraph.translation() -
                                 T_map_live_sub.translation()).norm();
                double r_diff = Eigen::AngleAxisd(
                    hyp.T_map_live_subgraph.linear().transpose() *
                    T_map_live_sub.linear()).angle();
                if (t_diff < init_merge_trans_threshold_ &&
                    std::abs(r_diff) < init_merge_rot_threshold_) {
                    merged = true;
                    if (fine_result->inlier_percent > hyp.seed_inlier_percent) {
                        HB_DEBUG(this, "  merging {} -> {} hypothesis to existing {} -> {}"
                                 " (replacing seed: {:.1f}% > {:.1f}%)",
                                 live_id, map_id, hyp.seed_live_id, hyp.seed_map_id,
                                 fine_result->inlier_percent, hyp.seed_inlier_percent);
                        hyp.seed_live_id        = live_id;
                        hyp.seed_map_id         = map_id;
                        hyp.T_seed_verified     = T_seed_verified;
                        hyp.seed_information    = fine_result->information;
                        hyp.seed_inlier_percent = fine_result->inlier_percent;
                    } else {
                        HB_DEBUG(this, "  merging {} -> {} hypothesis to existing {} -> {}"
                                 " (keeping seed: {:.1f}% >= {:.1f}%)",
                                 live_id, map_id, hyp.seed_live_id, hyp.seed_map_id,
                                 hyp.seed_inlier_percent, fine_result->inlier_percent);
                    }
                    break;
                }
            }
            if (!merged) {
                HB_DEBUG(this, "  creating {} -> {} hypothesis", live_id, map_id);
                InitHypothesis hyp;
                hyp.T_map_live_subgraph  = T_map_live_sub;
                hyp.seed_live_id         = live_id;
                hyp.seed_map_id          = map_id;
                hyp.T_seed_verified      = T_seed_verified;
                hyp.seed_information     = fine_result->information;
                hyp.seed_inlier_percent  = fine_result->inlier_percent;
                hypotheses_.push_back(hyp);
            }
        }

        // Refresh the node-local cloud cache for the current live set: extract any
        // missing node's cloud once (snapshot the leaf_map under the lock, extract
        // outside it), and evict caches for nodes no longer live.
        const std::unordered_set<uint64_t> live_set(
            current_live_ids.begin(), current_live_ids.end());
        for (auto it = cloud_cache.begin(); it != cloud_cache.end();) {
            if (live_set.count(it->first)) {
                ++it;
            } else {
                it = cloud_cache.erase(it);
            }
        }
        for (uint64_t k_id : current_live_ids) {
            if (cloud_cache.count(k_id)) {
                continue;
            }
            VoxelMap::Ptr leaf;
            {
                std::lock_guard<std::mutex> lock(graph_mutex_);
                if (!graph_->hasNode(k_id)) continue;
                leaf = graph_->getNode(k_id).leaf_map;
            }
            if (!leaf) continue;
            cloud_cache[k_id] = lidar_utils::extractSourceCloud(*leaf, 1, num_threads_);
        }

        // 7. Re-score all hypotheses using all live nodes
        for (auto& hyp : hypotheses_) {
            // The seed pair contributes an automatic positive vote: its GICP
            // registration already passed the inlier gate when the hypothesis
            // was created, so re-checking its own overlap would be redundant
            // self-confirmation. A seed-only hypothesis therefore scores 1.0
            // (one supporter, no contradictors), enough for PARTIAL; FOUND
            // additionally requires at least one corroborating supporter so the
            // score clears init_accept_threshold_ and opens a gap over rivals.
            hyp.supporters = 1;
            hyp.contradictors = 0;
            int neutral = 0;  // non-seed nodes with no map node in range (no vote)

            for (uint64_t k_id : current_live_ids) {
                if (k_id == hyp.seed_live_id) {
                    continue;
                }
                const auto cache_it = cloud_cache.find(k_id);
                if (cache_it == cloud_cache.end() || !cache_it->second) {
                    continue;
                }
                const small_gicp::PointCloud::Ptr& cloud_k = cache_it->second;

                Eigen::Isometry3d T_live_k;
                {
                    std::lock_guard<std::mutex> lock(graph_mutex_);
                    if (!graph_->hasNode(k_id)) continue;
                    T_live_k = lidar_utils::poseToIsometry(*graph_->getNode(k_id).pose);
                }

                Eigen::Isometry3d T_map_live_k = hyp.T_map_live_subgraph * T_live_k;

                // Find nearest map node
                uint64_t nearest_map_id = 0;
                double min_dist = lc_search_radius_ + 1.0;
                small_gicp::GaussianVoxelMap::Ptr nearest_gicp_map;
                Eigen::Isometry3d T_map_m;

                {
                    std::lock_guard<std::mutex> lock(graph_mutex_);
                    for (const auto& [m_id, m_node] : graph_->nodes()) {
                        if (!m_node.is_loaded) continue;
                        Eigen::Isometry3d T_map_m_cand = lidar_utils::poseToIsometry(*m_node.pose);
                        double dist = (T_map_m_cand.translation().head<2>() -
                                       T_map_live_k.translation().head<2>()).norm();

                        if (dist < min_dist) {
                            min_dist = dist;
                            nearest_map_id = m_id;
                            nearest_gicp_map = m_node.gicp_map;
                            T_map_m = T_map_m_cand;
                        }
                    }
                }

                if (min_dist <= lc_search_radius_ && nearest_gicp_map) {
                    // Transform live node k into the local frame of map node m
                    Eigen::Isometry3d T_m_k = T_map_m.inverse() * T_map_live_k;
                    size_t overlap_inliers = lidar_utils::countOverlapInliers(
                        *cloud_k, T_m_k, *nearest_gicp_map, gicp_max_correspondence_);
                    double overlap_inlier_percent =
                        100.0 * static_cast<double>(overlap_inliers) /
                        static_cast<double>(cloud_k->size());
                    const bool is_support =
                        overlap_inlier_percent >= init_min_inlier_percent_;
                    if (is_support) {
                        hyp.supporters++;
                    } else {
                        hyp.contradictors++;
                    }
                    // Per-node overlap is the key convergence signal: if correctly
                    // matched sequential nodes land just below init_min_inlier_percent_,
                    // the overlap gate (or this metric vs the GICP inlier_percent that
                    // admitted the seed) is what is blocking FOUND.
                    HB_DEBUG(this, "    rescore hyp({}->{}) node {}: map {} dist {:.2f}m "
                             "overlap {:.1f}% [thresh {:.1f}%] -> {}",
                             hyp.seed_live_id, hyp.seed_map_id, k_id, nearest_map_id,
                             min_dist, overlap_inlier_percent, init_min_inlier_percent_,
                             is_support ? "SUPPORT" : "CONTRADICT");
                } else {
                    neutral++;
                    HB_DEBUG(this, "    rescore hyp({}->{}) node {}: no map node within "
                             "{:.1f}m (nearest {:.2f}m) -> neutral",
                             hyp.seed_live_id, hyp.seed_map_id, k_id,
                             lc_search_radius_, min_dist);
                }
            }

            // Additive support score in live-node vote units, NOT normalized by
            // the number of evaluated nodes. Corroboration must raise the score so
            // a fully-supported correct hypothesis becomes decisively better than a
            // spurious seed-only one. Normalizing by the evaluated count would cap
            // every contradiction-free hypothesis at 1.0 (a seed-only match in
            // unmapped territory ties a corroborated correct match), collapsing the
            // FOUND gap and stranding the system in PARTIAL.
            hyp.aggregate_score = static_cast<float>(
                hyp.supporters - init_contradiction_penalty_ * hyp.contradictors);

            HB_DEBUG(this, "  hyp({}->{}) score {:.2f}: supporters {} contradictors {} "
                     "neutral {} (of {} live nodes)",
                     hyp.seed_live_id, hyp.seed_map_id, hyp.aggregate_score,
                     hyp.supporters, hyp.contradictors, neutral, current_live_ids.size());
        }

        // 8. Select Best and Transition
        // Lexicographic ordering: aggregate score, then raw supporter count, then
        // seed GICP inlier percent. The tiebreakers keep the PARTIAL anchor and the
        // FOUND seed stable when two hypotheses score equally (e.g. genuine
        // perceptual aliasing), so the speculative map->odom TF does not flip
        // between equally-scored placements on successive re-scores. Exact float
        // comparison preserves a valid strict-weak ordering for std::sort.
        std::sort(hypotheses_.begin(), hypotheses_.end(), [](const auto& a, const auto& b) {
            if (a.aggregate_score != b.aggregate_score) {
                return a.aggregate_score > b.aggregate_score;
            }
            if (a.supporters != b.supporters) {
                return a.supporters > b.supporters;
            }
            return a.seed_inlier_percent > b.seed_inlier_percent;
        });

        if (!hypotheses_.empty()) {
            const auto& best_hyp = hypotheses_[0];
            float score_best = best_hyp.aggregate_score;
            float score_second = hypotheses_.size() > 1 ? hypotheses_[1].aggregate_score : 0.0f;
            float gap = score_best - score_second;

            // IDs of live nodes (excluding the seed) to re-queue for LC after
            // the graph lock is released; populated only on FOUND transition.
            std::vector<uint64_t> live_ids_to_requeue;

            // Set inside the locked scope on the FOUND transition; checked after
            // the lock is released so init_state_ is not re-read unlocked.
            bool found = false;

            // Set inside the locked scope when a PARTIAL anchor is created or
            // changes; triggers a prompt map cloud republish after the lock.
            bool partial_anchor_changed = false;

            {
                std::lock_guard<std::mutex> lock(graph_mutex_);

                // The seed nodes can be removed between the snapshot purge and
                // this decision (e.g. createNewNode replacing the startup
                // provisional node); a stale hypothesis must not create edges.
                const bool seeds_exist = graph_->hasNode(best_hyp.seed_live_id) &&
                                         graph_->hasNode(best_hyp.seed_map_id);

                // FOUND requires the bridging loop closure to land on a true
                // (full) live node. The startup provisional node contains only a
                // single scan, so a hypothesis it seeds may anchor the speculative
                // PARTIAL state but never FOUND; it is removed at the first true
                // node creation, before any true-node hypothesis can exist.
                const bool seed_is_true_node =
                    seeds_exist &&
                    (!startup_provisional_id_ ||
                     best_hyp.seed_live_id != *startup_provisional_id_);

                // FOUND requires corroboration beyond the seed's own verified
                // match: at least one other live node must support the
                // hypothesis. A single-node match can only reach PARTIAL.
                const bool corroborated = best_hyp.supporters >= 2;
                const bool meets_accept = score_best >= init_accept_threshold_;
                const bool meets_gap    = gap >= init_gap_threshold_;

                // Diagnostic: report exactly which FOUND precondition is unmet each
                // cycle. This pinpoints whether the system is held in PARTIAL by lack
                // of corroboration (supporters < 2), score, gap, or a provisional seed.
                if (!(seed_is_true_node && corroborated && meets_accept && meets_gap)) {
                    HB_INFO_THROTTLE(this, get_clock(), 3000,
                        "FOUND blocked: best {}->{} score {:.2f} (supporters {}, "
                        "contradictors {}) gap {:.2f}; gates true_node={} "
                        "corroborated(>=2)={} accept(>={:.1f})={} gap(>={:.1f})={} "
                        "[{} hypotheses, {} live nodes]",
                        best_hyp.seed_live_id, best_hyp.seed_map_id, score_best,
                        best_hyp.supporters, best_hyp.contradictors, gap,
                        seed_is_true_node, corroborated, init_accept_threshold_,
                        meets_accept, init_gap_threshold_, meets_gap,
                        hypotheses_.size(), current_live_ids.size());
                }

                if (seed_is_true_node && corroborated && meets_accept && meets_gap) {
                    // FOUND Transition
                    found = true;
                    init_state_ = InitState::FOUND;

                    // 1. Rigidly snap the live graph to the global map frame
                    graph_->transformLiveNodes(best_hyp.T_map_live_subgraph);

                    // 2. Clear provisional logic entirely
                    graph_->clearProvisionalEdges();
                    {
                        std::lock_guard<std::mutex> tf_lock(tf_mutex_);
                        T_provisional_offset_ = Eigen::Isometry3d::Identity();
                    }

                    // 3. Add the REAL structural edge
                    Pose6d delta = lidar_utils::isometryToPose(best_hyp.T_seed_verified.inverse());
                    graph_->addLoopClosureEdge(best_hyp.seed_live_id, best_hyp.seed_map_id,
                                               delta, best_hyp.seed_information);

                    if (!graph_->isLocalizationOnly()) graph_->unlockLoadedNodes();

                    // 4. Optimize then bracket the published data with two TF
                    //    broadcasts: one at now() so RViz lookups for the current
                    //    timestamp immediately see the anchored transform, and one
                    //    at now() + 1.5*period so incoming sensor frames in the
                    //    next tick window are also covered.
                    graph_->optimize(ceres_max_iterations_);
                    updateMapOdomTf();
                    broadcastMapOdomTf(false);
                    broadcastMapOdomTf();
                    // Defer the heavy map-cloud publish to the LC thread (publishHeavy
                    // is no longer callable under graph_mutex_); the re-queue below
                    // wakes it. TF is already broadcast, which is the time-critical part.
                    publish_heavy_pending_ = true;

                    // 5. Collect non-seed live nodes to re-queue for loop closure.
                    // Now that the live graph is snapped into map frame, all live
                    // nodes may be within lc_search_radius_ of one or more map nodes.
                    // The seed node already has its LC edge; exclude it to avoid
                    // re-running GICP on a pair the graph already constrains.
                    for (const auto& [id, node] : graph_->nodes()) {
                        if (!node.is_loaded && id != best_hyp.seed_live_id) {
                            live_ids_to_requeue.push_back(id);
                        }
                    }

                    HB_INFO(this, "Global localization FOUND! Anchored live graph to map "
                            "node {}. Re-queuing {} pre-FOUND live nodes for LC.",
                            best_hyp.seed_map_id, live_ids_to_requeue.size());
                    slam_anchored_pub_->publish(std_msgs::msg::Bool{}.set__data(true));
                    init_running_ = false;
                } else if (seeds_exist && score_best >= init_partial_threshold_) {
                    // PARTIAL Transition
                    init_state_ = InitState::PARTIAL;

                    // We keep the provisional edge strictly for visualization/debugging
                    // in RViz, but Ceres will ignore it entirely.
                    graph_->clearProvisionalEdges();
                    Pose6d delta =
                        lidar_utils::isometryToPose(best_hyp.T_seed_verified.inverse());
                    graph_->addProvisionalEdge(best_hyp.seed_live_id, best_hyp.seed_map_id,
                                               delta, best_hyp.seed_information);

                    // Speculative TF Update: set T_provisional_offset_ and recompute
                    // T_map_odom_ atomically so broadcastMapOdomTf() never sees a
                    // T_map_odom_ computed from the stale offset.
                    updateMapOdomTf(best_hyp.T_map_live_subgraph);

                    // Log the initial PARTIAL transition and anchor changes at
                    // full rate; throttle re-scores of an unchanged anchor.
                    const double anchor_dt =
                        (best_hyp.T_map_live_subgraph.translation() -
                         last_partial_T.translation()).norm();
                    const double anchor_dr = std::abs(Eigen::AngleAxisd(
                        last_partial_T.linear().transpose() *
                        best_hyp.T_map_live_subgraph.linear()).angle());
                    const bool seed_changed =
                        best_hyp.seed_live_id != last_partial_seed_live ||
                        best_hyp.seed_map_id != last_partial_seed_map;
                    const bool anchor_moved =
                        anchor_dt > init_merge_trans_threshold_ ||
                        anchor_dr > init_merge_rot_threshold_;

                    if (!partial_announced) {
                        HB_INFO(this, "Initialization PARTIAL: anchored to map node {} via "
                                "live node {} (score {:.2f}, gap {:.2f}).",
                                best_hyp.seed_map_id, best_hyp.seed_live_id, score_best, gap);
                        partial_anchor_changed = true;
                    } else if (seed_changed || anchor_moved) {
                        HB_INFO(this, "PARTIAL anchor changed: map node {} -> {} (moved "
                                "{:.2f} m, {:.3f} rad, score {:.2f}, gap {:.2f}).",
                                last_partial_seed_map, best_hyp.seed_map_id,
                                anchor_dt, anchor_dr, score_best, gap);
                        partial_anchor_changed = true;
                    } else {
                        HB_INFO_THROTTLE(this, get_clock(), 5000,
                                         "Initialization PARTIAL: best score {:.2f} (gap {:.2f})",
                                         score_best, gap);
                    }

                    partial_announced      = true;
                    last_partial_seed_live = best_hyp.seed_live_id;
                    last_partial_seed_map  = best_hyp.seed_map_id;
                    last_partial_T         = best_hyp.T_map_live_subgraph;
                }
            }  // graph_mutex_ released

            // Re-queue pre-FOUND live nodes outside the graph lock so cloud
            // extraction doesn't block the main thread.
            if (found) {
                for (uint64_t live_id : live_ids_to_requeue) {
                    VoxelMap::Ptr leaf_map;
                    {
                        std::lock_guard<std::mutex> g(graph_mutex_);
                        if (!graph_->hasNode(live_id)) continue;
                        leaf_map = graph_->getNode(live_id).leaf_map;
                    }
                    if (!leaf_map) continue;
                    auto cloud = lidar_utils::extractSourceCloud(
                        *leaf_map, slam_map_knn_, num_threads_);
                    if (!cloud) continue;
                    {
                        std::lock_guard<std::mutex> g(lc_mutex_);
                        lc_queue_.emplace(live_id, std::move(cloud));
                    }
                    lc_cv_.notify_one();
                }
                break;  // global localization done; proceed to the recovery sweep
            }

            if (partial_anchor_changed) {
                // Republish the map cloud promptly so downstream consumers
                // (e.g. costmap snapshot layers) re-mark in the corrected map
                // frame instead of waiting for the publish timeout.
                publish_heavy_pending_ = true;
                {
                    std::lock_guard<std::mutex> lock(lc_mutex_);
                    lc_queue_.emplace(LC_WAKEUP_SENTINEL, nullptr);
                }
                lc_cv_.notify_one();
            }
        }

        // Per-node init timing. Compare against the node-creation interval: if
        // item_ms regularly exceeds it (or queue_depth_after_pop stays > 0), the
        // init thread cannot keep up and is always evaluating a stale snapshot.
        const double item_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_item_start).count();
        HB_INFO(this, "Init node {} done in {:.0f} ms (queue depth {}, {} hypotheses).",
                live_id, item_ms, queue_depth_after_pop, hypotheses_.size());
    }

    // Global localization is complete (or was never needed); spend the rest of
    // this thread's life running the self-driven map re-lock recovery sweep.
    runRecoverySweep();
}

// ---------------------------------------------------------------------------
// Map re-lock recovery sweep
// ---------------------------------------------------------------------------

void GicpSlamNode::runRecoverySweep() {
    HB_INFO(this, "Started map re-lock recovery sweep.");

    while (true) {
        // Idle between iterations; wake early on shutdown. The heavy BEV pass is
        // separately throttled by reloc_min_interval_sec_; the per-tick predicate
        // is cheap and skipped entirely once a full pass finds nothing (see below).
        {
            std::unique_lock<std::mutex> lock(init_mutex_);
            init_cv_.wait_for(lock, std::chrono::milliseconds(500),
                              [this] { return init_shutdown_; });
            if (init_shutdown_) return;
        }

        // Snapshot the ordered live ids and the graph state token under the lock.
        std::vector<uint64_t> live_ids;
        uint64_t gen = 0;
        size_t   ncount = 0;
        {
            std::lock_guard<std::mutex> lock(graph_mutex_);
            gen    = graph_->poseGeneration();
            ncount = graph_->nodeCount();
            for (const auto& [id, node] : graph_->nodes()) {
                if (!node.is_loaded && !node.is_static) live_ids.push_back(id);
            }
        }
        if (live_ids.empty()) continue;
        std::sort(live_ids.begin(), live_ids.end());

        // Drop the clean-node skip set whenever the graph changes (a new node or
        // any pose-mutating optimize/transform), so divergence introduced by the
        // change is re-evaluated.
        if (gen != recovery_clean_gen_ || ncount != recovery_clean_count_) {
            recovery_clean_gen_   = gen;
            recovery_clean_count_ = ncount;
            recovery_clean_ids_.clear();
        }

        // Advance the cursor to the next not-yet-clean live node, wrapping once.
        // If every live node is clean, the whole graph is settled -> idle.
        const size_t n = live_ids.size();
        size_t start = 0;
        while (start < n && live_ids[start] <= recovery_cursor_id_) ++start;
        uint64_t query_id = 0;
        bool have_query = false;
        for (size_t k = 0; k < n; ++k) {
            const uint64_t id = live_ids[(start + k) % n];
            if (!recovery_clean_ids_.count(id)) { query_id = id; have_query = true; break; }
        }
        if (!have_query) continue;  // all clean
        recovery_cursor_id_ = query_id;

        const RecoveryOutcome outcome = recoveryStep(query_id);
        if (outcome == RecoveryOutcome::kNoCandidate ||
            outcome == RecoveryOutcome::kGated) {
            recovery_clean_ids_.insert(query_id);
        }
    }
}

const BevImage& GicpSlamNode::recoveryReferenceBev(
    const std::vector<const MapNode*>& refs, uint64_t pose_gen) {
    std::vector<uint64_t> ids;
    ids.reserve(refs.size());
    for (const auto* n : refs) ids.push_back(n->id);
    std::sort(ids.begin(), ids.end());

    // Reuse the cache when neither the trusted membership nor the graph pose
    // generation has changed since the last build. Otherwise rebuild from scratch
    // (a rasterized aggregate cannot track pose shifts incrementally). The forward
    // sweep usually changes membership by a single appended node, so this is the
    // dominant (cheap) path only when poses are stable.
    if (pose_gen == recovery_ref_gen_ && ids == recovery_ref_ids_ &&
        !recovery_ref_bev_.image.empty()) {
        return recovery_ref_bev_;
    }
    // Single-threaded: a low-priority background rebuild must not spawn a worker
    // pool that competes with the odom worker.
    recovery_ref_bev_ = buildAggregateBevImage(refs, bev_params_, /*num_threads=*/1);
    recovery_ref_gen_ = pose_gen;
    recovery_ref_ids_ = std::move(ids);
    return recovery_ref_bev_;
}

GicpSlamNode::RecoveryOutcome GicpSlamNode::recoveryStep(uint64_t query_id) {
    using Outcome = RecoveryOutcome;
    // Snapshot structures filled under graph_mutex_, then used unlocked.
    struct RefSnap {
        uint64_t id;
        Eigen::Isometry3d pose;
        small_gicp::GaussianVoxelMap::Ptr gicp_map;
        small_gicp::GaussianVoxelMap::Ptr coarse_gicp_map;
    };
    struct ClusterSnap {
        uint64_t id;
        Eigen::Isometry3d pose;
        VoxelMap::Ptr leaf;                  // aliased under the lock; extracted unlocked
        small_gicp::PointCloud::Ptr cloud;   // filled after the lock is released
    };

    std::vector<MapNode>  ref_nodes_bev;   // deep-copied pose + aliased leaf for BEV build
    std::vector<RefSnap>  ref_nodes;       // for nearest-node GICP
    std::vector<uint64_t> ref_ids;         // reference membership (recorded on failure)
    std::unordered_set<uint64_t> distant_refs;  // refs topologically distant from the query
    std::vector<uint64_t> cluster_ids;     // diverged cluster (re-anchored together)
    std::vector<ClusterSnap> cluster_snaps;  // non-query cluster nodes for corroboration
    VoxelMap::Ptr query_leaf;              // aliased under the lock; extracted unlocked
    small_gicp::PointCloud::Ptr query_cloud;
    Eigen::Isometry3d T_live_query = Eigen::Isometry3d::Identity();
    uint64_t pose_gen = 0;

    {
        std::lock_guard<std::mutex> lock(graph_mutex_);
        if (!graph_->hasNode(query_id)) return Outcome::kNoCandidate;
        const MapNode& q = graph_->getNode(query_id);
        if (q.is_loaded || q.is_static || !q.leaf_map) return Outcome::kNoCandidate;
        T_live_query = lidar_utils::poseToIsometry(*q.pose);

        // One bounded BFS each for the topological (ALL_REAL) and cluster
        // (ODOMETRY_ONLY) tests, reused for every candidate/ref/cluster lookup
        // below -- far cheaper than a graphDistance() call per node, and it bounds
        // how long graph_mutex_ is held (which would otherwise block node creation).
        const auto near_all = graph_->graphDistancesFrom(
            query_id, reloc_topo_hops_, SlamGraph::EdgeSet::ALL_REAL);
        const auto cluster_dist = graph_->graphDistancesFrom(
            query_id, reloc_partition_hops_, SlamGraph::EdgeSet::ODOMETRY_ONLY);

        // Candidate predicate: a geometrically-near, topologically-distant older
        // node that standard loop closure has already attempted and failed. A node
        // absent from near_all is more than reloc_topo_hops_ away (distant).
        const auto& lc_attempts = graph_->loopClosureAttempts();
        const auto lc_outer = lc_attempts.find(query_id);
        int failed_distant = 0;
        for (uint64_t cid : graph_->findLoopClosureCandidates(query_id, lc_search_radius_)) {
            if (near_all.count(cid)) continue;  // topologically near -> already constrained
            // findLoopClosureCandidates already excludes LC-edge-bound nodes, so a
            // returned candidate present in lc_attempts_ is a failed (not closed) LC.
            if (lc_outer == lc_attempts.end() || lc_outer->second.count(cid) == 0) {
                continue;
            }
            ++failed_distant;
        }
        reloc_cands_count_.store(failed_distant, std::memory_order_relaxed);
        if (failed_distant == 0) return Outcome::kNoCandidate;

        // Reference set: all older nodes, minus the reloc_ref_buffer_nodes_ closest
        // in sequence (id) order, so the query cannot self-match its own recent,
        // drifted-together neighbors.
        std::vector<uint64_t> older;
        for (const auto& [id, node] : graph_->nodes()) {
            if (id < query_id) older.push_back(id);
        }
        std::sort(older.begin(), older.end());
        const size_t buf = static_cast<size_t>(reloc_ref_buffer_nodes_);
        const size_t keep = older.size() > buf ? older.size() - buf : 0;
        older.resize(keep);
        if (older.empty()) return Outcome::kNoCandidate;

        for (uint64_t rid : older) {
            const MapNode& rn = graph_->getNode(rid);
            if (!rn.leaf_map || !rn.gicp_map) continue;
            MapNode copy;
            copy.id       = rid;
            copy.pose     = std::make_shared<Pose6d>(*rn.pose);  // deep copy (stable)
            copy.leaf_map = rn.leaf_map;                          // alias keeps cloud alive
            ref_nodes_bev.push_back(std::move(copy));
            ref_nodes.push_back({rid, lidar_utils::poseToIsometry(*rn.pose),
                                 rn.gicp_map, rn.coarse_gicp_map});
            ref_ids.push_back(rid);
            if (!near_all.count(rid)) distant_refs.insert(rid);  // topologically distant
        }
        if (ref_nodes.empty() || distant_refs.empty()) return Outcome::kNoCandidate;

        // Re-attempt gate (pose-aware): skip when this exact reference set has
        // already been tried for this query and none of it is new or has moved.
        // Gated on ref_ids (the set actually recorded on failure) so the gate and
        // the record stay consistent and a failed query cannot re-fire forever.
        if (!graph_->bevAttemptAllowed(query_id, ref_ids,
                                       reloc_attempt_trans_, reloc_attempt_rot_)) {
            return Outcome::kGated;
        }

        query_leaf = q.leaf_map;  // alias; extracted below outside the lock

        // Diverged cluster: the query plus its odometry-connected neighborhood
        // (keys of cluster_dist), re-anchored together. Alias non-query members'
        // leaf maps for corroboration (extraction happens after the lock).
        for (const auto& [id, d] : cluster_dist) {
            (void)d;
            if (!graph_->hasNode(id)) continue;
            const MapNode& node = graph_->getNode(id);
            if (node.is_loaded || node.is_static) continue;
            cluster_ids.push_back(id);
            if (id == query_id || !node.leaf_map) continue;
            cluster_snaps.push_back(
                {id, lidar_utils::poseToIsometry(*node.pose), node.leaf_map, nullptr});
        }
        pose_gen = graph_->poseGeneration();
    }

    // Min-interval floor: throttle the heavy BEV pass before paying any extraction
    // or rasterization cost. A throttled query is left unmarked so it is
    // reconsidered once the interval elapses.
    const double now_s = now().seconds();
    if (now_s - last_recovery_attempt_s_ < reloc_min_interval_sec_) {
        return Outcome::kThrottled;
    }
    last_recovery_attempt_s_ = now_s;

    // The recovery pass runs single-threaded: it is a low-priority background task
    // and its multi-threaded primitives (extraction, BEV rasterization, GICP) would
    // otherwise spawn normal-priority worker pools that oversubscribe the CPU and
    // starve the latency-critical odom worker.
    const int kRecoveryThreads = 1;

    // Extract point clouds outside graph_mutex_ (leaf maps are immutable after node
    // creation and kept alive by the aliased shared_ptrs above).
    query_cloud = lidar_utils::extractSourceCloud(*query_leaf, slam_map_knn_, kRecoveryThreads);
    if (!query_cloud || query_cloud->empty()) return Outcome::kGated;
    for (auto& cs : cluster_snaps) {
        cs.cloud = lidar_utils::extractSourceCloud(*cs.leaf, slam_map_knn_, kRecoveryThreads);
    }
    cluster_snaps.erase(
        std::remove_if(cluster_snaps.begin(), cluster_snaps.end(),
            [](const ClusterSnap& c) { return !c.cloud || c.cloud->empty(); }),
        cluster_snaps.end());

    // ---- Heavy, unlocked: reference BEV + query BEV NCC + GICP top-M ----
    std::vector<const MapNode*> ref_ptrs;
    ref_ptrs.reserve(ref_nodes_bev.size());
    for (const auto& n : ref_nodes_bev) ref_ptrs.push_back(&n);
    const BevImage ref_bev = recoveryReferenceBev(ref_ptrs, pose_gen);
    if (ref_bev.image.empty()) return Outcome::kGated;

    reloc_attempt_count_.fetch_add(1, std::memory_order_relaxed);

    cv::Mat query_bev = buildQueryBevImage(*query_cloud, bev_params_);
    auto debug = matchBevTemplatesDebug(ref_bev, query_bev, bev_params_);
    const auto& matches = debug.matches;
    publishBevDebug(debug, now());

    bool ncc_ambiguous = reloc_ncc_margin_ > 0.0 && matches.size() >= 2 &&
                         (matches[0].score - matches[1].score) < reloc_ncc_margin_;

    small_gicp::RegistrationSetting coarse_setting;
    coarse_setting.type = small_gicp::RegistrationSetting::VGICP;
    coarse_setting.max_correspondence_distance = lc_coarse_corr_dist_;
    coarse_setting.max_iterations              = lc_coarse_max_iter_;
    coarse_setting.num_threads                 = kRecoveryThreads;
    small_gicp::RegistrationSetting fine_setting;
    fine_setting.type = small_gicp::RegistrationSetting::VGICP;
    fine_setting.max_correspondence_distance = gicp_max_correspondence_;
    fine_setting.max_iterations              = gicp_max_iterations_;
    fine_setting.num_threads                 = kRecoveryThreads;

    // Nearest reference node (with a gicp_map) to a map-frame position.
    auto nearest_ref = [&](double x, double y) -> const RefSnap* {
        const RefSnap* best = nullptr;
        double best_d = std::numeric_limits<double>::max();
        for (const auto& r : ref_nodes) {
            const double d = std::hypot(r.pose.translation().x() - x,
                                        r.pose.translation().y() - y);
            if (d < best_d) { best_d = d; best = &r; }
        }
        return best;
    };

    bool have_hyp = false;
    uint64_t seed_ref_id = 0;
    double best_inlier = -1.0;
    Eigen::Isometry3d T_seed_verified = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d T_map_live_sub  = Eigen::Isometry3d::Identity();
    Info6d seed_info = Info6d::Zero();
    double seed_ncc = 0.0;

    const size_t top_m = ncc_ambiguous ? 0 :
        std::min<size_t>(static_cast<size_t>(init_top_m_gicp_), matches.size());
    for (size_t i = 0; i < top_m; ++i) {
        const auto& match = matches[i];
        const RefSnap* ref = nearest_ref(static_cast<double>(match.x),
                                         static_cast<double>(match.y));
        if (!ref || !ref->gicp_map) continue;
        if (!distant_refs.count(ref->id)) continue;  // must be a genuine revisit target

        const double z_map = ref->pose.translation().z();
        Eigen::Isometry3d T_map_live = Eigen::Isometry3d::Identity();
        T_map_live.translation() = Eigen::Vector3d(
            static_cast<double>(match.x), static_cast<double>(match.y), z_map);
        T_map_live.linear() = Eigen::AngleAxisd(
            static_cast<double>(match.theta), Eigen::Vector3d::UnitZ()).toRotationMatrix();
        Eigen::Isometry3d T_init = ref->pose.inverse() * T_map_live;

        Eigen::Isometry3d fine_init = T_init;
        if (ref->coarse_gicp_map) {
            auto coarse = lidar_utils::registerClouds(
                *ref->coarse_gicp_map, *query_cloud, T_init, coarse_setting,
                lc_coarse_min_inlier_percent_);
            if (!coarse) continue;
            fine_init = coarse->T_target_source;
        }
        auto fine = lidar_utils::registerClouds(
            *ref->gicp_map, *query_cloud, fine_init, fine_setting,
            static_cast<double>(init_min_inlier_percent_));
        if (!fine) continue;

        // Consistency gate vs the current graph-pose relative guess (item 2): a
        // large heading correction means a wrong, rotated match in repetitive
        // geometry.
        const Eigen::Isometry3d init_guess = ref->pose.inverse() * T_live_query;
        double rot_corr = 0.0, trans_corr = 0.0;
        if (!loopClosureCorrectionOk(init_guess, fine->T_target_source, rot_corr, trans_corr)) {
            continue;
        }

        if (fine->inlier_percent > best_inlier) {
            best_inlier     = fine->inlier_percent;
            seed_ref_id     = ref->id;
            T_seed_verified = fine->T_target_source;
            seed_info       = fine->information;
            seed_ncc        = static_cast<double>(match.score);
            T_map_live_sub  = ref->pose * T_seed_verified * T_live_query.inverse();
            have_hyp        = true;
        }
    }

    // Corroboration: count diverged-cluster nodes that also verify against the
    // reference under the hypothesis (the seed/query counts as one supporter).
    // Mirrors the FOUND supporters>=2 bar so a single confident-but-wrong match in
    // repetitive geometry cannot relock the graph.
    int supporters = 0;
    if (have_hyp) {
        supporters = 1;
        for (const auto& cs : cluster_snaps) {
            const Eigen::Isometry3d pred = T_map_live_sub * cs.pose;
            const RefSnap* ref = nearest_ref(pred.translation().x(), pred.translation().y());
            if (!ref || !ref->gicp_map) continue;
            const Eigen::Isometry3d c_init = ref->pose.inverse() * pred;
            Eigen::Isometry3d c_fine_init = c_init;
            if (ref->coarse_gicp_map) {
                auto coarse = lidar_utils::registerClouds(
                    *ref->coarse_gicp_map, *cs.cloud, c_init, coarse_setting,
                    lc_coarse_min_inlier_percent_);
                if (!coarse) continue;
                c_fine_init = coarse->T_target_source;
            }
            auto fine = lidar_utils::registerClouds(
                *ref->gicp_map, *cs.cloud, c_fine_init, fine_setting,
                static_cast<double>(init_min_inlier_percent_));
            if (fine) ++supporters;
        }
    }

    const bool accept = have_hyp && supporters >= reloc_min_supporters_;

    // ---- Commit (accept) or record the failed attempt, under graph_mutex_ ----
    bool committed = false;
    {
        std::lock_guard<std::mutex> lock(graph_mutex_);
        if (!graph_->hasNode(query_id)) return Outcome::kAttempted;  // evicted mid-pass

        if (accept && graph_->hasNode(seed_ref_id)) {
            std::vector<uint64_t> valid_cluster;
            for (uint64_t id : cluster_ids) {
                if (graph_->hasNode(id)) valid_cluster.push_back(id);
            }
            graph_->transformNodes(valid_cluster, T_map_live_sub);
            const Pose6d delta = lidar_utils::isometryToPose(T_seed_verified.inverse());
            graph_->addLoopClosureEdge(query_id, seed_ref_id, delta, seed_info);
            graph_->optimize(ceres_max_iterations_);
            graph_->clearLoopClosureAttempts(valid_cluster);
            graph_->clearBevAttempts(valid_cluster);
            updateMapOdomTf();
            reloc_success_count_.fetch_add(1, std::memory_order_relaxed);
            committed = true;
            HB_INFO(this,
                    "Map re-lock SUCCESS: query {} -> ref {} (NCC {:.2f}, inliers {:.1f}%, "
                    "supporters {}); re-anchored {} nodes by {:.2f} m / {:.1f} deg.",
                    query_id, seed_ref_id, seed_ncc, best_inlier, supporters,
                    valid_cluster.size(), T_map_live_sub.translation().head<2>().norm(),
                    Eigen::AngleAxisd(T_map_live_sub.linear()).angle() * 180.0 / M_PI);
        } else {
            graph_->recordBevAttempt(query_id, ref_ids);
            HB_INFO(this,
                    "Map re-lock attempt for query {}: no accepted hypothesis "
                    "(have_hyp {}, supporters {}/{}, ncc_ambiguous {}); reference marked.",
                    query_id, have_hyp, supporters, reloc_min_supporters_, ncc_ambiguous);
        }
    }

    if (committed) {
        broadcastMapOdomTf(false);
        broadcastMapOdomTf();
        publishHeavy(now());  // self-locking
    }
    return Outcome::kAttempted;
}

// ---------------------------------------------------------------------------
// Publishing
// ---------------------------------------------------------------------------

void GicpSlamNode::updateMapOdomTf(std::optional<Eigen::Isometry3d> new_provisional_offset) {
    if (!has_any_node_ || !graph_->hasNode(latest_node_id_)) {
        return;
    }

    // T_map_odom = T_map_node_opt * inv(T_odom_anchor_at_creation)
    const Eigen::Isometry3d T_map_node_opt =
        lidar_utils::poseToIsometry(*graph_->getNode(latest_node_id_).pose);

    std::lock_guard<std::mutex> lock(tf_mutex_);
    if (new_provisional_offset) {
        T_provisional_offset_ = *new_provisional_offset;
    }
    if (init_state_ == InitState::PARTIAL) {
        // T_node_opt is relative to live graph origin. Apply speculative global offset.
        T_map_odom_ = T_provisional_offset_ * T_map_node_opt *
                      latest_node_anchor_odom_pose_.inverse();
    } else {
        T_map_odom_ = T_map_node_opt * latest_node_anchor_odom_pose_.inverse();
    }
}

void GicpSlamNode::broadcastMapOdomTf(bool future_stamp) {
    std::lock_guard<std::mutex> lock(tf_mutex_);

    const rclcpp::Duration period = rclcpp::Duration::from_seconds(1.0 / tf_publish_rate_);
    geometry_msgs::msg::TransformStamped ts = tf2::eigenToTransform(T_map_odom_);
    ts.header.stamp    = future_stamp ? now() + period * 1.5 : now();
    ts.header.frame_id = map_frame_;
    ts.child_frame_id  = odom_frame_;
    tf_broadcaster_->sendTransform(ts);
}

void GicpSlamNode::checkPubTimeout() {
    double elapsed = now().seconds() - last_pub_stamp_;
    if (elapsed > 5.0) {
        publish_heavy_pending_ = true;
        last_pub_stamp_ = now().seconds();

        {
            std::lock_guard<std::mutex> lock(lc_mutex_);
            lc_queue_.emplace(LC_WAKEUP_SENTINEL, nullptr);
        }
        lc_cv_.notify_one();
    }
}

std::unordered_map<uint64_t, MapNode> GicpSlamNode::displayNodes() {
    std::unordered_map<uint64_t, MapNode> display = graph_->nodes();
    if (init_state_ != InitState::PARTIAL) {
        return display;
    }

    // Live node poses are stored in the live-graph frame. During PARTIAL the
    // broadcast map->odom TF includes the speculative provisional offset, so
    // apply the same offset here or published clouds and markers land
    // displaced from the robot by the full offset.
    Eigen::Isometry3d offset;
    {
        std::lock_guard<std::mutex> tf_lock(tf_mutex_);
        offset = T_provisional_offset_;
    }
    for (auto& [id, node] : display) {
        if (!node.is_loaded) {
            // Deep-copy the pose: MapNode::pose is a shared_ptr and the graph's
            // pose must not be modified.
            node.pose = std::make_shared<Pose6d>(lidar_utils::isometryToPose(
                offset * lidar_utils::poseToIsometry(*node.pose)));
        }
    }
    return display;
}

void GicpSlamNode::publishGraphMarkers(const rclcpp::Time& stamp) {
    // Called with graph_mutex_ held. Gate by graph version (under pub_mutex_) so this
    // and publishHeavy never publish graph markers out of version order. pub_mutex_
    // is always taken after graph_mutex_ (or standalone in publishHeavy), never the
    // reverse, so there is no lock-order inversion.
    if (graph_pub_->get_subscription_count() == 0) return;
    auto markers = visualization::buildGraphMarkers(
        displayNodes(), graph_->edges(), map_frame_, stamp);
    const uint64_t version = graph_->graphVersion();
    std::lock_guard<std::mutex> pub_lock(pub_mutex_);
    if (version > last_pub_graph_ver_) {
        last_pub_graph_ver_ = version;
        graph_pub_->publish(markers);
    }
}

void GicpSlamNode::publishHeavy(const rclcpp::Time& stamp) {
    // Call WITHOUT graph_mutex_ held. graph_mutex_ is taken only to snapshot the
    // node poses (provisional-offset-adjusted) and edges; the heavy map-cloud and
    // colored-marker construction then runs unlocked off the copy, so node creation
    // and loop closure are not blocked for the duration of the build/publish.
    std::unordered_map<uint64_t, MapNode> display;
    std::vector<MapEdge> edges;
    uint64_t version = 0;
    {
        std::lock_guard<std::mutex> lock(graph_mutex_);
        display = displayNodes();
        edges   = graph_->edges();
        version = graph_->graphVersion();
    }

    const bool want_cloud  = map_pub_->get_subscription_count() > 0;
    const bool want_colored = map_markers_pub_->get_subscription_count() > 0;
    const bool want_graph  = graph_pub_->get_subscription_count() > 0;

    // Build the (heavy) artifacts off the snapshot, unlocked.
    sensor_msgs::msg::PointCloud2 cloud_msg;
    if (want_cloud) {
        // Until at least a provisional anchor to the loaded map exists, publish only
        // live nodes so the costmap does not mark obstacles from a prebuilt map that
        // has no alignment to the robot's position. Once PARTIAL, the speculative
        // alignment is broadcast on TF and the loaded nodes are included; downstream
        // costmap layers self-correct if the hypothesis later changes.
        const bool live_only = (init_state_ == InitState::STARTUP ||
                                init_state_ == InitState::SEARCHING);
        if (live_only) {
            std::unordered_map<uint64_t, MapNode> live_nodes;
            for (const auto& [id, node] : display) {
                if (!node.is_loaded) live_nodes.emplace(id, node);
            }
            cloud_msg = visualization::buildMapCloud(
                live_nodes, map_frame_, stamp, map_publish_voxel_size_);
        } else {
            cloud_msg = visualization::buildMapCloud(
                display, map_frame_, stamp, map_publish_voxel_size_);
        }
    }
    if (want_colored) {
        visualization::buildNodeColoredMapMarkers(node_colored_map_markers_, display, map_frame_,
                                                  stamp);
    }
    visualization_msgs::msg::MarkerArray graph_msg;
    if (want_graph) {
        graph_msg = visualization::buildGraphMarkers(display, edges, map_frame_, stamp);
    }

    // Publish under pub_mutex_, gated by graph version so a snapshot older than what
    // has already been published is dropped (no marker/cloud reverts), and so the
    // publish() calls themselves are serialized in version order.
    std::lock_guard<std::mutex> pub_lock(pub_mutex_);
    if (want_graph && version > last_pub_graph_ver_) {
        last_pub_graph_ver_ = version;
        graph_pub_->publish(graph_msg);
    }
    if ((want_cloud || want_colored) && version > last_pub_cloud_ver_) {
        last_pub_cloud_ver_ = version;
        if (want_cloud)   map_pub_->publish(cloud_msg);
        if (want_colored) map_markers_pub_->publish(node_colored_map_markers_);
    }

    last_pub_stamp_ = stamp.seconds();
}

void GicpSlamNode::publishBevMap(const rclcpp::Time& stamp) {
    if (aggregate_bev_.image.empty() || bev_map_pub_->get_subscription_count() == 0) return;
    bev_map_pub_->publish(visualization::buildBevMapImage(aggregate_bev_, map_frame_, stamp));
}

void GicpSlamNode::publishBevDebug(
    const BevMatchDebug& debug, const rclcpp::Time& stamp)
{
    if (bev_ncc_pub_->get_subscription_count() > 0 && !debug.best_ncc_heatmap.empty()) {
        bev_ncc_pub_->publish(
            visualization::buildBevNccHeatmapImage(debug.best_ncc_heatmap, map_frame_, stamp));
    }
    if (bev_candidates_pub_->get_subscription_count() > 0 && !debug.matches.empty()) {
        bev_candidates_pub_->publish(
            visualization::buildBevCandidateMarkers(debug.matches, map_frame_, stamp));
    }
}

// ---------------------------------------------------------------------------
// Services
// ---------------------------------------------------------------------------

void GicpSlamNode::onSaveMap(
    const std_srvs::srv::Trigger::Request::SharedPtr /*req*/,
    std_srvs::srv::Trigger::Response::SharedPtr res) {
    std::lock_guard<std::mutex> lock(graph_mutex_);
    res->success = saveToFile(map_path_, *graph_);
    res->message = res->success ? "Map saved to " + map_path_ : "Save failed";
}

void GicpSlamNode::onSetLocalizationOnly(
    const std_srvs::srv::SetBool::Request::SharedPtr req,
    std_srvs::srv::SetBool::Response::SharedPtr res) {
    std::lock_guard<std::mutex> lock(graph_mutex_);
    if (req->data && !graph_->isLocalizationOnly()) {
        graph_->lockMap();
        graph_->setLocalizationOnly(true);
        res->message = "Localization-only mode enabled; " +
            std::to_string(graph_->nodeCount()) + " static map nodes.";
    } else if (!req->data && graph_->isLocalizationOnly()) {
        graph_->setLocalizationOnly(false);
        res->message = "Localization-only mode disabled.";
    } else {
        res->message = "No state change.";
    }
    res->success = true;
    HB_INFO(this, "{}", res->message);
}

// ---------------------------------------------------------------------------
// TF helpers
// ---------------------------------------------------------------------------

std::optional<Eigen::Isometry3d> GicpSlamNode::lookupBaseSensorTf(
    const std::string& sensor_frame, const rclcpp::Time& stamp) {
    try {
        auto ts = tf_buffer_->lookupTransform(
            base_frame_, sensor_frame, stamp,
            rclcpp::Duration::from_seconds(0.1));
        return tf2::transformToEigen(ts);
    }
    catch (const tf2::TransformException& ex) {
        HB_WARN_THROTTLE(this, get_clock(), 5000, "TF lookup {} -> {} failed: {}", sensor_frame,
                         base_frame_, ex.what());
        return std::nullopt;
    }
}

}  // namespace gicp_slam

RCLCPP_COMPONENTS_REGISTER_NODE(gicp_slam::GicpSlamNode)
