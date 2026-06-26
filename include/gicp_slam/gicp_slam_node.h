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

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <hatchbed_common/transforms/pose_buffer.h>
#include <hatchbed_common/param_handler.h>
#include <hatchbed_common/pointcloud/point_cloud2_util.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <small_gicp/ann/gaussian_voxelmap.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/msg/marker_array.hpp>

#include <gicp_slam/bev_image.h>
#include <gicp_slam/slam_graph.h>
#include <gicp_slam/types.h>

namespace gicp_slam {

class GicpSlamNode : public rclcpp::Node {
public:
    explicit GicpSlamNode(const rclcpp::NodeOptions& options);
    ~GicpSlamNode();

private:
    void onInit();

    // Parameter declaration helpers, split out of onInit() by concern. Each
    // declares one contiguous group of parameters on params_. All are called
    // once at the top of onInit(), before any parameter value is read.
    // declareGeneralParams() also resolves mode_3d_ from the 'mode' parameter.
    void declareGeneralParams();
    void declareOdometryParams();
    void declareSlamParams();
    void declareBevParams();
    void declareRecoveryParams();

    // -------------------------------------------------------------------------
    // ROS callbacks
    // -------------------------------------------------------------------------

    // Thin producer: stores the latest scan in pending_scan_ and returns so the
    // executor thread is never blocked by heavy processing.
    void onPointCloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg);

    // Odometry worker loop: drains pending_scan_ (depth-1, keep-latest) and runs
    // processScan on its own thread, so the executor stays free to integrate twists.
    void odomThreadFunc();

    // Heavy per-scan processing (GICP odometry, frame accumulation, node creation).
    // Runs on the odom worker thread; was formerly the body of onPointCloud.
    void processScan(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg);

    // Populate the per-scan diagnostics that depend on post-odometry state (drift
    // vs ground truth, map->odom correction, init state, recovery counters) and
    // append one CSV row. No-op when the diagnostics CSV is closed. Called by
    // processScan after processLidarOdometry; t_odom_start is the wall-clock start
    // of the odom path, used for the per-scan timing column.
    void writeScanDiagnostics(const rclcpp::Time& scan_stamp,
                              std::chrono::steady_clock::time_point t_odom_start);

    // Set the calling (background) thread's scheduling: SCHED_BATCH + nice_level.
    // SCHED_BATCH avoids preempting the odom worker / executor on wakeup; nice
    // sets a fair-share weight below the worker's, so the thread makes steady
    // progress under load instead of being starved like SCHED_IDLE. Privilege-free
    // to lower; warns and continues on failure. Called from within the thread.
    void applyBackgroundScheduling(const char* name, int nice_level);

    // Body-frame twist with covariance. Integrates into T_dr_ and sigma_dr_.
    // A helper node is expected to fuse wheel odometry and IMU upstream.
    void onTwist(
        const geometry_msgs::msg::TwistWithCovarianceStamped::ConstSharedPtr& msg);

    // Integrate one body-frame twist sample into the dead-reckoning pose
    // (T_anchor_dr_) and accumulate its covariance into sigma_dr_ / sigma_dr_gate_.
    // The caller (onTwist) holds dr_mutex_ and has already validated dt > 0. Split
    // by SLAM mode because the covariance Jacobian and pose integration differ.
    void integrateTwist3d(const geometry_msgs::msg::Twist& twist,
                          const std::array<double, 36>& covariance, double dt);
    void integrateTwist2d(const geometry_msgs::msg::Twist& twist,
                          const std::array<double, 36>& covariance, double dt);

    // Ground-truth odometry (e.g. Gazebo OdometryPublisher /sim/odom), buffered
    // for time-aligned lookup. Used only for diagnostics: comparing the lidar
    // odometry pose against truth to measure accumulated drift. Subscribed only
    // when the diagnostics CSV is enabled.
    void onGroundTruth(const nav_msgs::msg::Odometry::ConstSharedPtr& msg);

    // -------------------------------------------------------------------------
    // Service handlers
    // -------------------------------------------------------------------------

    void onSaveMap(
        const std_srvs::srv::Trigger::Request::SharedPtr req,
        std_srvs::srv::Trigger::Response::SharedPtr res);
    void onSetLocalizationOnly(
        const std_srvs::srv::SetBool::Request::SharedPtr req,
        std_srvs::srv::SetBool::Response::SharedPtr res);

    // -------------------------------------------------------------------------
    // Lidar odometry
    // -------------------------------------------------------------------------

    // Run per-scan GICP against the anchor map, apply quality gates, and publish
    // lidar odometry. Returns true if a re-anchor (createNewNode) should be
    // triggered based on overlap or geometry failure.
    bool processLidarOdometry(
        const small_gicp::PointCloud::Ptr& cloud_base,
        const rclcpp::Time& stamp);

    // Outcome of evaluating the lidar-odometry quality gates against one GICP
    // registration result. Pure function of the result and the inputs; touches
    // no member state, so it can be reused for the primary and fallback passes.
    struct OdomGateResult {
        bool   passed      = false;
        int    gate_failed = 0;     // 0 none, 1 converge, 2 inlier, 3 cond, 4 mahal
        double condition   = 0.0;   // GICP Hessian condition number
        double mahal_d2    = -1.0;  // Mahalanobis D^2 vs DR; -1 if not evaluated
        Info6d cov_anchor  = Info6d::Identity();  // GICP covariance (no noise floor)
    };

    // Run the four lidar-odometry quality gates (convergence, inlier percent,
    // condition number, Mahalanobis vs dead-reckoning) on a registration result.
    // T_init is the DR initial guess (innovation reference); sigma_dr_gate is the
    // DR covariance accumulated since the last successful registration.
    OdomGateResult evaluateOdomGate(const RegistrationResult& gicp,
                                    const Eigen::Isometry3d& T_init,
                                    const Info6d& sigma_dr_gate) const;

    // Dead-reckoning pose at a scan's capture time plus the gate covariance
    // accumulated since the last successful registration, snapshotted together
    // under dr_mutex_ so they are mutually consistent.
    struct DrAtScan {
        Eigen::Isometry3d T_dr_at_scan  = Eigen::Isometry3d::Identity();
        Info6d            sigma_dr_gate = Info6d::Zero();
    };

    // Look up the DR pose at the scan stamp and snapshot sigma_dr_gate_ under
    // dr_mutex_, handling the two pose-buffer miss cases (scan newer than buffer /
    // scan aged out). Updates the dr-wait, lookup-miss, and buffer-lag diagnostics.
    // The lock is released before the caller runs GICP.
    DrAtScan snapshotDrAtScan(const rclcpp::Time& stamp);

    // Apply a passing GICP registration: advance the anchor age, update the lidar
    // odom pose and its covariance, reset the Mahalanobis gate window, and publish
    // the odometry message. Worker-thread state only; takes no graph lock.
    void updateOdomStateOnSuccess(const RegistrationResult& gicp,
                                  const Info6d& cov_anchor,
                                  const Info6d& sigma_dr_gate_snap,
                                  const rclcpp::Time& stamp);

    // Apply a failed GICP registration: fall back to the DR-propagated pose and
    // count the failure. Returns true when the consecutive-failure limit is reached
    // and the caller should request an anchor failure-reset.
    bool updateOdomStateOnFailure(const RegistrationResult& gicp,
                                  const Eigen::Isometry3d& T_init,
                                  const rclcpp::Time& stamp);

    // Build odom anchor GaussianVoxelMap(s) directly from a raw point cloud frame.
    // T_place positions the frame within the anchor frame; pass the current
    // anchor-relative pose for an in-place refresh, or Identity at anchor reset
    // (when the robot is at the anchor origin).
    void buildAnchorMap(const small_gicp::PointCloud& cloud_base,
                        const Eigen::Isometry3d& T_place = Eigen::Isometry3d::Identity());

    // Rebuild the single-frame odom anchor from the current frame WITHOUT moving
    // the anchor origin or creating a graph node. Used on accumulated rotation to
    // restore registration overlap during in-place turning; the node's leaf map
    // keeps accumulating across the refresh.
    void refreshAnchorInPlace(const small_gicp::PointCloud::Ptr& cloud_base);

    // Why the current odom anchor was (re)built. Recorded per scan in the
    // diagnostics to distinguish the anchor's useful lifetime by cause.
    enum class AnchorReason { STARTUP = 0, NODE = 1, FAILURE = 2, ROTATION = 3 };

    // Reset the anchor without creating a new SLAM node (failure recovery).
    // Sets the new anchor origin from dead-reckoning (T_odom_anchor_ chained
    // through the current T_dr_) and clears all anchor state. Immediately
    // bootstraps the new anchor from cloud_base so GICP resumes on the next scan.
    void resetAnchor(
        const rclcpp::Time& scan_stamp,
        const small_gicp::PointCloud::Ptr& cloud_base,
        AnchorReason reason);

    // -------------------------------------------------------------------------
    // SLAM logic
    // -------------------------------------------------------------------------

    // failure_triggered: true when the node is being created because the odom
    // anchor failed (5 consecutive quality-gate failures) rather than from the
    // normal travel-distance trigger; forwarded to resetAnchor for diagnostics.
    // Payload handed from the odom worker to the graph-writer thread to create one
    // node. All fields are snapshots taken on the worker so it can move on without
    // holding any graph state.
    struct NodeCreateRequest {
        VoxelMap::Ptr     leaf_map;          // finalized accumulator (moved from worker)
        Eigen::Isometry3d T_odom_anchor;     // odom-frame anchor origin of this node
        Info6d            edge_cov;          // covariance for this node's outgoing odom edge
        bool              edge_from_gicp = false;  // provenance of edge_cov (GICP vs DR)
        double            leaf_travel = 0.0;  // non-smeared leaf travel (diagnostics)
    };

    // Finalize the accumulated leaf into a graph node. Runs on the odom worker but
    // does NOT touch graph_mutex_: it snapshots the inputs (leaf map, anchor odom
    // pose, edge covariance), posts a NodeCreateRequest to the graph-writer thread,
    // and immediately rebuilds the worker-private anchor so scan processing resumes
    // without ever blocking on the graph lock. failure_triggered: true when the
    // node is created because the odom anchor failed (5 consecutive gate failures)
    // rather than from the travel-distance trigger.
    void enqueueNodeCreation(
        const rclcpp::Time& scan_stamp,
        const small_gicp::PointCloud::Ptr& cloud_base,
        bool failure_triggered);

    // Graph-writer thread: drains node_queue_ and applies each NodeCreateRequest
    // to the graph (build maps, add node + odometry edge, optimize, update
    // map->odom), then enqueues loop-closure / init work. The only writer of the
    // node-bookkeeping members (latest_node_*, prev_node_lidar_odom_*).
    void nodeWriterFunc();
    void writeNode(NodeCreateRequest& req);

    // Diagnostic metrics returned by createOdomEdge for captureNodeDiagnostics.
    struct OdomEdgeDiag {
        double t   = 0.0;  // translation norm of the edge delta [m]
        double r   = 0.0;  // rotation of the edge delta [rad]
        int    src = 0;    // 0 = none, 1 = GICP, 2 = DR-fallback
    };

    // Create and record the odometry edge from the previous node to new_id, save the
    // new covariance for the next edge. Caller must hold graph_mutex_.
    OdomEdgeDiag createOdomEdge(uint64_t new_id, uint64_t prev_id, bool has_prev,
        const Eigen::Isometry3d& prev_anchor_odom, const NodeCreateRequest& req);

    // Log per-node diagnostics after optimize(). Assumes diag_csv_ is open.
    // Caller must hold graph_mutex_.
    void captureNodeDiagnostics(uint64_t new_id, uint64_t prev_id, bool has_prev,
        const Eigen::Isometry3d& diag_prev_pre, const Eigen::Isometry3d& diag_mo_pre,
        const Eigen::Isometry3d& diag_new_pre, const OdomEdgeDiag& edge_diag,
        const Eigen::Isometry3d& prev_anchor_odom, const NodeCreateRequest& req);

    void createStartupProvisionalNode(const rclcpp::Time& scan_stamp,
                                       const small_gicp::PointCloud::Ptr& slam_frame);

    // Background loop closure thread. Dequeues (node_id, source_cloud) work
    // items, snapshots candidate data under graph_mutex_, runs GICP without the
    // lock, then re-acquires graph_mutex_ to write results.
    void lcThreadFunc();

    // Candidate snapshot for one loop closure GICP attempt.
    struct LcCandSnap {
        uint64_t id;
        Eigen::Isometry3d init_T;
        small_gicp::GaussianVoxelMap::Ptr gicp_map;
        small_gicp::GaussianVoxelMap::Ptr coarse_gicp_map;
    };

    // Run GICP registrations for all loop closure candidates (no lock held).
    // source is the new node's point cloud. Reads GICP settings from members.
    // do_publish_heavy is set to true when a publish should happen.
    // Returns true if at least one LC edge was added.
    bool runLoopClosureGicp(uint64_t new_id, const std::vector<LcCandSnap>& snaps,
                            const small_gicp::PointCloud& source,
                            bool& do_publish_heavy);

    // Loop-closure consistency gate. Given the graph-pose initial guess and the
    // refined registration result for a candidate pair, returns true if the
    // implied correction is acceptable. Rejects a correction whose relative
    // heading (or, if enabled, translation) change exceeds the trusted-drift
    // bound -- a high-inlier match to a wrong, rotated place in repetitive
    // geometry. Writes the measured rotation/translation correction to the out
    // params so the caller can log a rejection. Shared by the incremental LC
    // path and (future) BEV re-lock recovery.
    bool loopClosureCorrectionOk(const Eigen::Isometry3d& init_guess,
                                 const Eigen::Isometry3d& refined,
                                 double& rot_corr, double& trans_corr) const;

    // Background initialization thread. Active when a loaded map is present and
    // init_state_ != FOUND. Builds the aggregate BEV map image at startup, then
    // dequeues live nodes, generates and scores hypotheses via BEV NCC + two-stage
    // coarse+fine GICP, and dispatches results to the main thread. After the
    // startup global-init phase completes (or immediately when no map was loaded)
    // it runs the self-driven map re-lock recovery sweep until shutdown.
    void initThreadFunc();

    // Run coarse+fine GICP on the top-M BEV candidates for live_id, merging
    // passing results into hypotheses_. Reads GICP/BEV settings from members.
    // Does NOT hold graph_mutex_; takes it briefly per candidate for graph lookups.
    void runBevGicpHypotheses(uint64_t live_id, const small_gicp::PointCloud& live_cloud,
        const std::vector<BevMatchResult>& matches, const Eigen::Isometry3d& T_live_node);

    // Re-score all hypotheses against all current live nodes, updating
    // aggregate_score, supporters, and contradictors on each. Takes graph_mutex_
    // briefly per node for pose lookups.
    void rescoreHypotheses(const std::vector<uint64_t>& live_ids,
        const std::unordered_map<uint64_t, small_gicp::PointCloud::Ptr>& cloud_cache);

    // Self-driven map re-lock recovery sweep. Walks live nodes in sequence order,
    // and for each one that failed standard loop closure to a geometrically-near
    // but topologically-distant older subgraph, re-runs prior-free BEV global
    // relocalization and re-anchors the diverged cluster. See
    // LOAD_ROBUSTNESS_FOLLOWUPS.md item 4. Runs on the init thread post-init.
    void runRecoverySweep();

    // Outcome of one recovery iteration, used by the sweep to decide whether the
    // query node can be marked clean (skipped) until the graph next changes.
    //   kNoCandidate -- no divergence signal at this node
    //   kGated       -- a candidate exists but this reference set was already tried
    //                   (stable until the graph changes, which clears the clean set)
    //   kThrottled   -- a candidate exists but the min-interval floor deferred it
    //   kAttempted   -- a heavy BEV pass ran
    // kNoCandidate and kGated mark the node clean; kThrottled/kAttempted do not.
    enum class RecoveryOutcome { kNoCandidate, kGated, kThrottled, kAttempted };

    // One recovery iteration for query node Q: evaluate the candidate predicate,
    // and if warranted run the BEV recovery pass.
    RecoveryOutcome recoveryStep(uint64_t query_id);

    // Reference node snapshot for recovery GICP (pointer-stable after graph lock released).
    struct RecoveryRefSnap {
        uint64_t id = 0;
        Eigen::Isometry3d pose;
        small_gicp::GaussianVoxelMap::Ptr gicp_map;
        small_gicp::GaussianVoxelMap::Ptr coarse_gicp_map;
    };

    // Cluster member snapshot for corroboration in the recovery sweep.
    struct RecoveryClusterSnap {
        uint64_t id = 0;
        Eigen::Isometry3d pose;
        VoxelMap::Ptr leaf;
        small_gicp::PointCloud::Ptr cloud;
    };

    // Output of the recovery GICP+corroboration pass.
    struct RecoveryGicpResult {
        bool              valid          = true;   // false when ref BEV could not be built
        bool              have_hyp       = false;
        bool              ncc_ambiguous  = false;
        uint64_t          seed_ref_id    = 0;
        double            best_inlier    = -1.0;
        int               supporters     = 0;
        double            seed_ncc       = 0.0;
        Eigen::Isometry3d T_seed_verified;
        Eigen::Isometry3d T_map_live_sub;
        Info6d            seed_info      = Info6d::Zero();
    };

    // Run BEV-NCC + top-M GICP + cluster corroboration for the recovery sweep.
    // Reads GICP/BEV settings from members. Caller holds no lock.
    // Returns valid=false when the reference BEV could not be built (caller should
    // return kGated). ref_nodes_bev are deep-copied MapNodes used for BEV building.
    RecoveryGicpResult runRecoveryGicp(
        uint64_t query_id,
        const std::vector<MapNode>& ref_nodes_bev,
        const std::vector<RecoveryRefSnap>& ref_nodes,
        const std::vector<RecoveryClusterSnap>& cluster_snaps,
        const std::unordered_set<uint64_t>& distant_refs,
        const Eigen::Isometry3d& T_live_query,
        const small_gicp::PointCloud& query_cloud,
        uint64_t pose_gen);

    // Rebuild-or-reuse the cached reference BEV for the given trusted/older node
    // set. Rebuilds from scratch when the membership or graph pose generation
    // changed since the last build; otherwise returns the cache. Caller holds no
    // lock (poses were snapshotted by the caller).
    const BevImage& recoveryReferenceBev(
        const std::vector<const MapNode*>& refs, uint64_t pose_gen);

    // Recompute T_map_odom_ from the latest optimized node. Must be called
    // with graph_mutex_ already held.
    // If new_provisional_offset is provided, T_provisional_offset_ is updated
    // atomically with T_map_odom_ under tf_mutex_, eliminating the window where
    // broadcastMapOdomTf() could publish T_map_odom_ computed from the stale offset.
    void updateMapOdomTf(
        std::optional<Eigen::Isometry3d> new_provisional_offset = std::nullopt);

    // Timer callback: broadcast the cached T_map_odom_ as the map->odom TF.
    // Acquires tf_mutex_ internally.
    void broadcastMapOdomTf(bool future_stamp = true);

    void checkPubTimeout();

    void rebuildCovScale(double pos_scale, double rot_scale);
    void rebuildCovNoiseFloor(double floor_m, double floor_deg);

    // Copy of the graph nodes for publishing, with live node poses shifted by
    // the provisional offset during PARTIAL so published clouds and markers
    // match the broadcast map->odom TF. Shifted poses are deep copies; the
    // graph itself is never modified. Must be called with graph_mutex_ held.
    std::unordered_map<uint64_t, MapNode> displayNodes();

    // Publish graph node/edge markers. Called with graph_mutex_ held.
    void publishGraphMarkers(const rclcpp::Time& stamp);

    // Publish map cloud and per-node colored/graph markers. Expensive. Must be
    // called WITHOUT graph_mutex_ held: it snapshots the graph under the lock, then
    // builds and publishes unlocked so it does not block node creation / LC.
    void publishHeavy(const rclcpp::Time& stamp);

    // Publish the aggregate BEV map image (normalized to mono8) on bev_map_pub_.
    // Called once from the init thread after aggregate_bev_ is built.
    void publishBevMap(const rclcpp::Time& stamp);

    // Publish the NCC heatmap and candidate pose markers from a debug match result.
    // Called from the init thread after each matchBevTemplatesDebug call.
    void publishBevDebug(const BevMatchDebug& debug, const rclcpp::Time& stamp);

    // -------------------------------------------------------------------------
    // TF helpers
    // -------------------------------------------------------------------------

    std::optional<Eigen::Isometry3d> lookupBaseSensorTf(
        const std::string& sensor_frame, const rclcpp::Time& stamp);

    // -------------------------------------------------------------------------
    // ROS infrastructure
    // -------------------------------------------------------------------------

    rclcpp::TimerBase::SharedPtr init_timer_;
    rclcpp::TimerBase::SharedPtr tf_timer_;
    rclcpp::TimerBase::SharedPtr pub_timer_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
    rclcpp::Subscription<
        geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr twist_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr gt_sub_;

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr map_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr graph_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr map_markers_pub_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr lidar_odom_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_frame_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr bev_map_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr bev_ncc_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr bev_candidates_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr slam_anchored_pub_;

    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr save_srv_;
    rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr localization_only_srv_;

    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

    std::shared_ptr<hatchbed_common::ParamHandler> params_;

    // -------------------------------------------------------------------------
    // Parameters
    // -------------------------------------------------------------------------

    bool mode_3d_          = false;
    bool deskew_           = false;
    bool localization_only_ = false;
    std::string base_frame_ = "base_link";
    std::string map_frame_ = "map";
    std::string odom_frame_ = "odom";
    std::string map_path_ = "/tmp/gicp_slam_map";

    double frame_min_distance_   = 0.1;    // min XY travel between accumulated frames [m]
    double frame_min_angle_      = 0.524;  // min rotation between accumulated frames [rad]
    double node_travel_distance_ = 3.0;    // max XY travel from last node to create a node [m]
    double node_min_travel_distance_ = 1.0;  // min XY travel for a node to be worth creating [m]
    double node_travel_angle_    = 0.5;    // rotation since anchor build -> in-place refresh [rad]
    bool   leaf_require_registration_ = true;  // only insert passed-GICP frames into the leaf
    int    num_threads_ = 4;

    // Odom path: anchor GaussianVoxelMap built once per reset directly from raw frame
    double odom_anchor_cell_size_  = 0.3;  // GaussianVoxelMap cell size for odom registration [m]
    double odom_anchor_voxel_size_ = 0.1;  // downsample of raw frame before building anchor [m]
    int    odom_anchor_knn_        = 20;   // KNN for anchor covariance estimation

    // Odom path: current frame preprocessing before GICP
    double odom_frame_voxel_size_ = 0.0;   // source downsample [m], 0 = disabled
    int    odom_frame_knn_        = 10;    // KNN for source cov estimation, 0 = floor only
    double odom_frame_cov_floor_  = 0.01;  // isotropic cov floor [m^2] when odom_frame_knn=0

    // SLAM node path: leaf voxelmap accumulation and finalization
    double slam_map_voxel_size_   = 0.1;   // leaf voxelmap cell size [m]
    double slam_map_cell_size_    = 0.3;   // GaussianVoxelMap cell size for node registration [m]
    double slam_frame_voxel_size_ = 0.05;  // pre-voxel downsample before leaf map insertion [m]
    int    slam_map_knn_          = 10;    // KNN for node covariance estimation

    int    gicp_max_iterations_    = 20;
    int    odom_max_iter_          = 10;
    double gicp_max_correspondence_ = 1.0;

    // Odom two-stage fallback: when the single-stage registration fails the
    // quality gate, retry with a coarse pass (larger cell map, wider
    // correspondence distance) to recover a better alignment, then refine
    // against the normal anchor map. Mirrors the loop-closure coarse-to-fine
    // path. Only the refined result is accepted, and only if it passes the same
    // gates -- the fallback recovers marginal-overlap matches without lowering
    // the acceptance bar.
    bool   odom_two_stage_fallback_ = true;
    double odom_coarse_cell_size_   = 2.0;  // coarse anchor GaussianVoxelMap cell [m]
    double odom_coarse_corr_dist_   = 3.0;  // coarse correspondence distance [m]
    int    odom_coarse_max_iter_    = 15;   // coarse-stage max GICP iterations

    // Lidar odometry quality gates
    double odom_min_inlier_percent_  = 80.0;    // min GICP inlier percent
    double max_condition_number_     = 1000.0;  // max H condition number
    double odom_mahal_confidence_    = 0.99;    // confidence level[0.0, 1.0] for the Mahalanobis
                                                // distance gate to reject bad GICP matches.
    int    max_consecutive_failures_ = 5;       // GICP failures before anchor reset

    double cov_scale_position_         = 100.0;
    double cov_scale_rotation_         = 10.0;
    double cov_noise_floor_m_          = 0.01;
    double cov_noise_floor_deg_        = 0.05;
    double lc_search_radius_           = 10.0;
    double lc_min_inlier_percent_      = 80.0;
    double lc_attempt_trans_threshold_ = 1.0;  // [m]
    double lc_attempt_rot_threshold_   = 0.5;  // [rad]
    // Consistency gate: reject a loop closure whose implied correction (refined
    // pose vs the graph-pose initial guess) is grossly inconsistent with the
    // trusted live odometry. Heading is observable and accurate here, so a
    // correct incremental LC never needs a large relative-heading correction; a
    // large one indicates a high-inlier match to a wrong, rotated place in
    // repetitive geometry. <= 0 disables the corresponding check.
    double lc_max_heading_correction_  = 0.26;  // [rad] ~15 deg
    double lc_max_trans_correction_    = 0.0;   // [m], 0 = disabled

    // Multi-resolution loop closure: coarse stage parameters.
    // The coarse stage runs first with a larger cell map and wider correspondence
    // distance to improve the initial guess before the fine-stage registration.
    double lc_coarse_cell_size_           = 1.0;   // [m] GaussianVoxelMap cell size
    double lc_coarse_corr_dist_           = 3.0;   // [m] max correspondence distance
    int    lc_coarse_max_iter_            = 15;    // max GICP iterations
    double lc_coarse_min_inlier_percent_  = 80.0;

    int    ceres_max_iterations_   = 100;
    int    max_temp_nodes_         = 20;
    double tf_publish_rate_        = 10.0;
    double map_publish_voxel_size_ = 0.0;

    // BEV initialization parameters
    BevParams bev_params_;

    // Initialization against a loaded map
    bool   bev_eval_enabled_           = false;  // run sub-step self-eval after building BEV map
    int    init_top_m_gicp_            = 5;     // top-M NCC peaks to attempt coarse+fine GICP
    double init_merge_trans_threshold_ = 1.0;   // [m] max translation diff to merge hypotheses
    double init_merge_rot_threshold_   = 0.2;   // [rad] max rotation diff to merge hypotheses
    double init_min_inlier_percent_    = 80.0;  // min inlier percent for positive overlap vote
    double init_contradiction_penalty_ = 2.0;   // weight applied to contradicting live nodes
    double init_partial_threshold_     = 1.0;   // support score (vote units) to enter PARTIAL
    double init_accept_threshold_      = 2.0;   // support score (vote units) to attempt FOUND
    double init_gap_threshold_         = 1.0;   // min support-score gap best vs second (vote units)

    // Map re-lock recovery (self-driven BEV sweep). See LOAD_ROBUSTNESS_FOLLOWUPS
    // item 4. The sweep walks live nodes and, for each that failed standard loop
    // closure to a geometrically-near but topologically-distant older subgraph,
    // re-runs prior-free BEV relocalization to re-anchor the diverged cluster.
    int    reloc_ref_buffer_nodes_ = 5;    // sequential buffer behind the query kept out
                                           // of the reference template (no self-match)
    int    reloc_topo_hops_        = 4;    // a candidate is a genuine revisit only if its
                                           // ALL_REAL graph hop distance exceeds this
    int    reloc_partition_hops_   = 3;    // diverged cluster radius (ODOMETRY_ONLY hops)
    double reloc_min_interval_sec_ = 5.0;  // floor between heavy BEV passes [s, node clock]
    double reloc_attempt_trans_    = 1.0;  // [m] reference move that re-permits a BEV attempt
    double reloc_attempt_rot_      = 0.5;  // [rad] reference rotation that re-permits an attempt
    int    reloc_min_supporters_   = 2;    // diverged-cluster nodes that must corroborate a
                                           // hypothesis (incl. the query) to accept a re-anchor
    double reloc_ncc_margin_       = 0.0;  // min NCC best-vs-second margin; 0 = disabled

    // Background-thread nice levels (SCHED_BATCH). Higher = lower priority / smaller
    // CFS share. The odom worker and executor run at nice 0; these stay below them
    // but, unlike SCHED_IDLE, get a guaranteed fair share so loop closure and
    // recovery make steady progress and release graph_mutex_ promptly under load.
    int    lc_thread_nice_       = 10;  // loop-closure thread
    int    recovery_thread_nice_ = 15;  // init / map re-lock recovery thread (heavier, less urgent)

    // -------------------------------------------------------------------------
    // State
    // -------------------------------------------------------------------------

    SlamGraph::Ptr graph_;

    // Initialization state; NONE when no map was loaded at startup.
    // Atomic because it is written by the init thread and read from the main
    // and LC threads under varying locks. State transitions that must stay
    // consistent with graph contents are additionally made under graph_mutex_.
    std::atomic<InitState> init_state_{InitState::NONE};

    // Aggregate BEV elevation image built from all loaded nodes at init-thread startup.
    BevImage aggregate_bev_;

    std::optional<uint64_t> startup_provisional_id_;

    // Live candidate alignments accumulated by the init thread.
    // Persists across queue items until FOUND or a manual reset.
    std::vector<InitHypothesis> hypotheses_;

    Eigen::Isometry3d T_provisional_offset_ = Eigen::Isometry3d::Identity();

    // Current map -> odom correction; updated after each graph optimization and
    // broadcast as the map -> odom TF.
    Eigen::Isometry3d T_map_odom_ = Eigen::Isometry3d::Identity();

    // Anchor origin in the odom frame.
    // Set to Identity at startup (robot starts at the odom origin).
    // Updated to last_lidar_odom_pose_ on normal re-anchor, or chained through
    // T_anchor_dr_ on failure reset (when lidar odom has not been active).
    Eigen::Isometry3d T_odom_anchor_ = Eigen::Isometry3d::Identity();

    // Dead-reckoning pose relative to the current anchor start, integrated from
    // the twist input. On every anchor reset it is re-expressed in the new
    // anchor frame (chained through the scan-time DR pose) so that motion
    // integrated past the scan stamp is preserved rather than dropped.
    // Used directly as the GICP initial guess and for the frame gate.
    Eigen::Isometry3d T_anchor_dr_ = Eigen::Isometry3d::Identity();

    // Value of T_anchor_dr_ at the time the last frame was merged into the leaf
    // map. Used to gate incoming frames by minimum travel distance / rotation.
    Eigen::Isometry3d T_anchor_dr_at_last_merge_ = Eigen::Isometry3d::Identity();

    // Accumulated pose covariance since the current anchor start, propagated
    // from the twist covariance at each onTwist call.  Resets to zero on
    // every anchor reset or node creation.  Used as the inter-node covariance
    // for SLAM odometry edges and as the DR-covariance fallback in createNewNode.
    // In 2D mode only the (x, y, rz) sub-block is populated; in 3D mode the
    // full 6x6 is used.  Resets only on anchor reset.
    Info6d sigma_dr_ = Info6d::Zero();

    // DR covariance accumulated since the last successful GICP registration (or
    // since the last anchor reset, whichever is more recent).  Accumulates in
    // sync with sigma_dr_ but resets on every successful registration so the
    // Mahalanobis gate window always matches the innovation window (T_diff).
    Info6d sigma_dr_gate_ = Info6d::Zero();

    // Inter-node lidar odom edge covariance saved at each node creation for the edge
    // to the next node. Covariance = GICP covariance when registration succeeded, or
    // accumulated DR covariance as fallback. Captured before resetAnchor() runs at the
    // end of createNewNode(). The edge delta is NOT saved here -- it is computed at the
    // next node creation as the displacement between consecutive node anchor origins.
    Info6d            prev_node_lidar_odom_cov_   = Info6d::Zero();
    bool              has_prev_node_lidar_odom_   = false;
    // Provenance of prev_node_lidar_odom_cov_: true if at least one GICP
    // registration passed during the anchor period, false if it is the DR
    // fallback. Logged at edge creation to flag drift seams in the graph.
    bool              prev_node_lidar_odom_from_gicp_ = false;

    // Most recent successful GICP covariance in anchor frame (scaled, no noise floor).
    // Updated on each passing GICP registration; used for inter-node lidar odom edges.
    Info6d last_lidar_odom_cov_anchor_ = Info6d::Zero();
    bool   has_lidar_odom_cov_         = false;

    double mahal_threshold_ = 16.0;

    // Per-DOF scale factors applied to the GICP covariance as diag(s)*C*diag(s).
    // Elements are sqrt(cov_scale_position_) for x/y/z and sqrt(cov_scale_rotation_) for r/p/y,
    // so diagonal variances are multiplied by the respective scale parameter.
    Eigen::Matrix<double, 6, 1> cov_scale_ = Eigen::Matrix<double, 6, 1>::Constant(1.0);

    // Per-DOF variance floor added to the covariance after scaling.
    // Elements are [sx^2, sy^2, sz^2, srx^2, sry^2, srz^2] in SI units (m^2, rad^2).
    Eigen::Matrix<double, 6, 1> cov_noise_floor_ = Eigen::Matrix<double, 6, 1>::Zero();

    // Leaf voxelmap accumulating frames for the node currently being built.
    // Points are stored in anchor-local frame (T_anchor_dr_ applied at insertion
    // time).
    VoxelMap::Ptr current_leaf_map_;

    // GaussianVoxelMap snapshot of the current anchor, built from current_leaf_map_
    // after the first frame accumulates. Held fixed for the anchor period.
    small_gicp::GaussianVoxelMap::Ptr anchor_gicp_map_;
    // Coarse anchor map (larger cell) for the odom two-stage fallback. Built
    // alongside anchor_gicp_map_ from the same preprocessed cloud on each reset.
    small_gicp::GaussianVoxelMap::Ptr anchor_coarse_gicp_map_;

    // Lifetime tracking for the current odom anchor (diagnostics): successful
    // registrations against it and why it was last built. Reset in resetAnchor.
    size_t anchor_age_    = 0;
    int    anchor_reason_ = 0;  // AnchorReason

    // Lidar-odom pose (odom frame) when the anchor map was last (re)built. Used to
    // measure accumulated rotation since the last refresh for the in-place
    // rotation re-anchor trigger. Set in resetAnchor and refreshAnchorInPlace.
    Eigen::Isometry3d anchor_refresh_pose_ = Eigen::Isometry3d::Identity();

    int    consecutive_failures_ = 0;
    size_t odom_scan_count_     = 0;  // for odom profiler print interval

    // --- Pipeline health instrumentation ---
    // Accumulated over a wall-clock window and reported by reportPipelineHealthIfDue().
    // The worker-thread fields below are touched only by odomThreadFunc/processScan
    // and need no lock. instr_twists_/instr_twist_gap_max_ are written by onTwist
    // under dr_mutex_; instr_scan_drops_ is written by onPointCloud under odom_mutex_;
    // the report reads/resets each under the corresponding lock.
    std::chrono::steady_clock::time_point instr_window_start_{};
    double instr_busy_ns_       = 0.0;  // wall-clock ns inside processScan this window
    double instr_cpu_ns_        = 0.0;  // worker thread-CPU ns inside processScan this window
    double instr_graph_wait_ns_ = 0.0;  // worker wait to acquire graph_mutex_ this window
    double instr_dr_wait_ns_    = 0.0;  // worker wait to acquire dr_mutex_ this window
    size_t instr_scans_         = 0;    // scans processed this window
    double instr_lag_sum_       = 0.0;  // sum of scan-stamp - newest-twist lag [s]
    double instr_lag_max_       = 0.0;  // max lag this window [s]
    size_t instr_lookup_miss_   = 0;    // pose-buffer lookup misses this window
    size_t instr_odom_fail_     = 0;    // odom quality-gate failures this window
    size_t instr_anchor_reset_  = 0;    // failure-triggered re-anchors (drift seams)
    size_t instr_scan_drops_    = 0;    // scans dropped at the input (keep-latest shed)
    size_t scan_drops_total_    = 0;    // monotonic drop count (for per-scan diag delta)
    size_t instr_twists_        = 0;    // twist msgs this window
    double instr_twist_gap_max_ = 0.0;  // max twist inter-arrival this window [s]

    // Emit a periodic pipeline-health summary (worker duty cycle, buffer lag,
    // twist/scan rates, drops, failures) and reset the window. Called by the worker.
    void reportPipelineHealthIfDue();

    // --- Per-scan odometry diagnostics (CSV) ---
    // Disabled unless diag_csv_path_ is non-empty. The CSV is opened once at
    // startup and one row is appended per scan that runs the odometry quality
    // gate. All access is from the odom worker thread, so no lock is needed.
    // Captures per-scan timing, point counts, GICP quality, the innovation
    // (GICP result vs DR initial guess) and DR motion since the last GICP, and
    // the quality-gate outcome -- enough to separate DR-bias accumulation,
    // degenerate geometry, and CPU-load starvation as failure causes offline.
    struct OdomDiag {
        bool   converged    = false;
        size_t iterations   = 0;
        size_t num_inliers  = 0;
        double inlier_pct   = 0.0;
        double condition    = 0.0;    // GICP Hessian condition number
        double buf_lag_ms   = 0.0;    // scan stamp behind newest integrated twist
        bool   lookup_miss  = false;  // scan stamp not covered by the pose buffer
        double innov_t      = 0.0;    // |GICP - initial guess| translation [m]
        double innov_r      = 0.0;    // |GICP - initial guess| rotation [rad]
        double innov_x      = 0.0;    // signed innovation x in base frame [m]
        double innov_y      = 0.0;    // signed innovation y in base frame [m]
        double innov_yaw    = 0.0;    // signed innovation yaw [rad]
        bool   gt_valid     = false;  // ground-truth pose available at this scan
        double gt_dx        = 0.0;    // lidar-odom drift vs truth, x [m]
        double gt_dy        = 0.0;    // lidar-odom drift vs truth, y [m]
        double gt_dyaw      = 0.0;    // lidar-odom drift vs truth, yaw [rad]
        double gt_dist      = 0.0;    // lidar-odom drift vs truth, |xy| [m]
        double mo_x         = 0.0;    // map->odom correction translation x [m]
        double mo_y         = 0.0;    // map->odom correction translation y [m]
        double mo_yaw       = 0.0;    // map->odom correction yaw [rad]
        int    init_state   = 0;      // localization init state (NONE..FOUND)
        double prov_x       = 0.0;    // provisional offset translation x [m] (PARTIAL)
        double prov_y       = 0.0;    // provisional offset translation y [m] (PARTIAL)
        double prov_yaw     = 0.0;    // provisional offset yaw [rad] (PARTIAL)
        double dr_delta_t   = 0.0;    // DR translation since last GICP guess [m]
        double dr_delta_r   = 0.0;    // DR rotation since last GICP guess [rad]
        double mahal_d2     = -1.0;   // Mahalanobis D^2 vs DR; -1 if not evaluated
        double mahal_thr    = 0.0;
        bool   passed       = false;
        int    gate_failed  = 0;      // 0 none, 1 converge, 2 inlier, 3 cond, 4 mahal
        int    fallback     = 0;      // 0 not used, 1 used+failed, 2 used+rescued
        int    consec_fail  = 0;
        bool   anchor_reset = false;  // this scan triggered a failure-reset
        size_t anchor_age   = 0;      // successful regs against current anchor before this scan
        int    anchor_reason = 0;     // why current anchor was built: 0 startup, 1 node, 2 failure
        size_t n_in         = 0;      // input points (base frame, pre-downsample)
        size_t n_ds         = 0;      // points after frame voxel downsample
        double t_gicp_ms    = 0.0;    // GICP registration time (wall)
        double t_odom_cpu_ms = 0.0;   // worker thread-CPU time inside processLidarOdometry
        double dr_wait_ms    = 0.0;   // worker wait to acquire dr_mutex_ this scan
        uint64_t lc_rejected = 0;     // cumulative loop closures blocked by consistency gate
        int      reloc_cands   = 0;   // warranted map re-lock candidates at last sweep pass
        uint64_t reloc_attempt = 0;   // cumulative BEV re-lock attempts
        uint64_t reloc_success = 0;   // cumulative successful re-lock re-anchors
    } diag_;

    std::string   diag_csv_path_;  // CSV output path; empty = disabled
    std::ofstream diag_csv_;       // open only when diagnostics enabled
    double        diag_last_scan_stamp_ = 0.0;  // previous logged scan stamp [s]
    size_t        diag_last_drops_      = 0;    // scan_drops_total_ at previous row

    // Open the diagnostics CSV and write the header (no-op if path is empty).
    void openDiagCsv();
    // Append one row from diag_ plus the per-scan timing/count fields. Called by
    // processScan after processLidarOdometry; no-op when the CSV is closed.
    void writeDiagRow(const rclcpp::Time& stamp, double scan_dt_ms, size_t drops,
                      double t_odom_ms);

    // Best available lidar odom pose in odom frame. Updated by processLidarOdometry
    // on every scan: GICP result on success, last-GICP + DR delta on failure.
    // Seeded to T_odom_anchor_ on each anchor reset so that the anchor-frame
    // expression (T_odom_anchor_.inverse() * last_lidar_odom_pose_) is Identity
    // before the first GICP call in a new anchor period.
    Eigen::Isometry3d last_lidar_odom_pose_ = Eigen::Isometry3d::Identity();

    // Dead-reckoning pose at the time of the last successful GICP registration,
    // in the current anchor frame. Used to compute the DR delta since last
    // success for the GICP initial guess. Reset to Identity on anchor reset.
    Eigen::Isometry3d T_anchor_dr_at_last_odom_ = Eigen::Isometry3d::Identity();

    // True when the most recent scan passed the odom quality gate. Set by
    // processLidarOdometry; gates leaf insertion when leaf_require_registration_.
    bool last_scan_registered_ = false;

    // Bounded node-spacing references, both in the continuous odom frame so they are
    // robust to anchor moves (failure resets, in-place rotation refreshes) between
    // nodes. See LOAD_ROBUSTNESS_FOLLOWUPS.md item 3.
    //   node_travel_ref_  -- odom pose at the last node creation; reset only on node
    //                        creation. Drives the max-distance term (node_travel_distance_).
    //   reset_travel_ref_ -- odom pose at the last leaf reset (failure OR node); reset
    //                        on every anchor reset. Drives the min-distance term
    //                        (node_min_travel_distance_) during travel.
    //   leaf_extent_pose_ -- odom pose of the most recent frame inserted into the leaf
    //                        (the leaf's non-smeared extent when leaf_require_registration_).
    //                        Used to test whether a failure-reset leaf is worth a seam node.
    Eigen::Isometry3d node_travel_ref_  = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d reset_travel_ref_ = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d leaf_extent_pose_ = Eigen::Isometry3d::Identity();

    // Anchor odom pose stored at the most recent SLAM node creation.
    // Used with the optimized node pose to recover T_map_odom_ after optimization.
    Eigen::Isometry3d latest_node_anchor_odom_pose_ = Eigen::Isometry3d::Identity();
    uint64_t latest_node_id_ = 0;
    bool     has_any_node_   = false;

    // Twist input state.
    // onTwist runs on the executor thread; the odometry worker (odomThreadFunc)
    // processes scans on its own thread. Both touch the shared dead-reckoning state
    // (last_twist_*, twist_initialized_, T_anchor_dr_, sigma_dr_, sigma_dr_gate_,
    // pose_buffer_), so every access to it from either thread MUST hold dr_mutex_.
    // dr_mutex_ is a leaf lock: never held across GICP/buildAnchorMap, and never
    // held while acquiring graph_mutex_. Worker-private odom state (T_odom_anchor_,
    // last_lidar_odom_pose_, current_leaf_map_, anchor_gicp_map_,
    // consecutive_failures_, last_scan_registered_, node_travel_ref_,
    // reset_travel_ref_, leaf_extent_pose_, the *_at_last_* poses) is touched only by
    // the worker and needs no lock.
    std::mutex                dr_mutex_;
    geometry_msgs::msg::Twist last_twist_;
    rclcpp::Time              last_twist_stamp_;
    bool                      twist_initialized_ = false;

    // Pose buffer: dead-reckoning poses in the current anchor frame, keyed by
    // ROS time.  Used for per-point deskewing.  All entries are re-expressed in
    // the new anchor frame whenever the anchor resets (applyTransform).
    // Window size is configured via pose_buffer_max_age (default 30 s) in onInit().
    double                                   pose_buffer_max_age_ = 30.0;
    hatchbed_common::transforms::PoseBuffer  pose_buffer_;

    // Ground-truth pose buffer (diagnostics only). Written by onGroundTruth on
    // the executor thread, read by the odom worker, so guarded by gt_mutex_.
    // gt_align_ removes the constant offset between the lidar-odom and truth
    // origins (captured on the first sample) so the logged error is pure drift.
    std::mutex                               gt_mutex_;
    hatchbed_common::transforms::PoseBuffer  gt_buffer_;
    Eigen::Isometry3d                        gt_align_   = Eigen::Isometry3d::Identity();
    bool                                     gt_aligned_ = false;

    // -------------------------------------------------------------------------
    // Odometry worker thread
    // -------------------------------------------------------------------------

    // onPointCloud drops the newest scan here (depth-1, keep-latest) and returns;
    // odomThreadFunc() consumes it and runs processScan(). Keep-latest means that
    // under CPU pressure the worker always processes the freshest scan and sheds
    // the backlog, rather than falling behind chewing through stale scans.
    std::mutex                                    odom_mutex_;
    std::condition_variable                       odom_cv_;
    sensor_msgs::msg::PointCloud2::ConstSharedPtr pending_scan_;
    std::atomic<bool>                             odom_running_{false};
    std::thread                                   odom_thread_;

    // -------------------------------------------------------------------------
    // Loop closure background thread
    // -------------------------------------------------------------------------

    // Protects all SlamGraph accesses shared between the ROS callbacks and the
    // LC thread. updateMapOdomTf(), publishGraphMarkers(), and publishHeavy()
    // are always called with this lock already held by the caller.
    // broadcastMapOdomTf() acquires it directly (timer callback).
    std::mutex graph_mutex_;
    std::mutex tf_mutex_;

    // Serializes visualization publishing and gates it by graph version so a stale
    // snapshot (built from an older graph) is never published after a newer one.
    // last_pub_*_ver_ are the highest graph versions yet published on each channel;
    // a publish whose snapshot version is not newer is dropped. Guarded by pub_mutex_.
    std::mutex pub_mutex_;
    uint64_t   last_pub_graph_ver_ = 0;  // graph (node/edge) markers
    uint64_t   last_pub_cloud_ver_ = 0;  // map cloud + colored map markers

    // Sentinel node ID pushed to lc_queue_ to wake the LC thread without new work.
    static constexpr uint64_t LC_WAKEUP_SENTINEL = std::numeric_limits<uint64_t>::max();

    // Work queue fed by createNewNode() and drained by lcThreadFunc().
    // Each item is (new_node_id, preprocessed_source_cloud).
    std::mutex              lc_mutex_;
    std::condition_variable lc_cv_;
    std::queue<std::pair<uint64_t, small_gicp::PointCloud::Ptr>> lc_queue_;
    std::atomic<bool>       lc_running_{false};
    // Cumulative count of loop closures blocked by the consistency gate
    // (loopClosureCorrectionOk). Incremented on the LC thread, sampled into the
    // per-scan diag CSV (lc_rejected column); a step marks a blocked closure.
    std::atomic<uint64_t>   lc_rejected_count_{0};
    std::atomic<bool>       publish_heavy_pending_{false};
    std::atomic<double>     last_pub_stamp_ = 0;
    std::thread             lc_thread_;

    // -------------------------------------------------------------------------
    // Graph-writer thread (node creation)
    // -------------------------------------------------------------------------
    // The odom worker posts NodeCreateRequests here and never takes graph_mutex_
    // itself; this thread applies them to the graph. Decouples odometry latency
    // from graph-lock contention (a SCHED_IDLE LC/init/recovery thread starved
    // while holding graph_mutex_ no longer stalls scan processing). Runs at normal
    // priority (NOT SCHED_IDLE) so node creation keeps up.
    std::mutex                  node_mutex_;
    std::condition_variable     node_cv_;
    std::queue<NodeCreateRequest> node_queue_;
    bool                        node_shutdown_ = false;  // node_mutex_
    std::thread                 node_thread_;

    // -------------------------------------------------------------------------
    // Initialization background thread
    // -------------------------------------------------------------------------

    // Work queue fed by createNewNode() while init_state_ is SEARCHING or PARTIAL.
    // Each item is (live_node_id, preprocessed_source_cloud).
    std::mutex              init_mutex_;
    std::condition_variable init_cv_;
    std::queue<std::pair<uint64_t, small_gicp::PointCloud::Ptr>> init_queue_;
    std::atomic<bool>       init_running_{false};
    std::thread             init_thread_;

    // Set true by the destructor (under init_mutex_) to terminate the init thread.
    // Distinct from init_running_, which only ends the pre-FOUND search phase: the
    // thread now lives past FOUND to run the recovery sweep and exits only on this.
    bool                    init_shutdown_ = false;

    // -------------------------------------------------------------------------
    // Map re-lock recovery sweep state (init-thread-private unless noted)
    // -------------------------------------------------------------------------

    // Cursor over live nodes in sequence order; the last query id considered.
    uint64_t recovery_cursor_id_ = 0;

    // Cached reference BEV (older trusted nodes). Rebuilt when membership or the
    // graph pose generation changes; otherwise reused across queries in a sweep.
    BevImage              recovery_ref_bev_;
    uint64_t              recovery_ref_gen_ = std::numeric_limits<uint64_t>::max();
    std::vector<uint64_t> recovery_ref_ids_;

    // Node-clock time [s] of the last heavy BEV attempt, for the min-interval floor.
    double                last_recovery_attempt_s_ = -1.0e9;

    // Clean-node skip set: query nodes found to have no divergence signal, valid
    // while the graph is unchanged. Lets the sweep idle once a full pass finds
    // nothing rather than re-evaluating the predicate every tick. Invalidated when
    // the graph pose generation or node count changes.
    uint64_t              recovery_clean_gen_   = std::numeric_limits<uint64_t>::max();
    size_t                recovery_clean_count_ = 0;
    std::unordered_set<uint64_t> recovery_clean_ids_;

    // Cumulative recovery counters, written by the init thread and sampled into
    // the per-scan diag CSV by the odom worker.
    std::atomic<int>      reloc_cands_count_{0};
    std::atomic<uint64_t> reloc_attempt_count_{0};
    std::atomic<uint64_t> reloc_success_count_{0};

    visualization_msgs::msg::MarkerArray node_colored_map_markers_;
};

}  // namespace gicp_slam
