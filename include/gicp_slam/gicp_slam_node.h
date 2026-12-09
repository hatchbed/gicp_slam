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
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <deque>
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
#include <tbb/global_control.h>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/msg/marker_array.hpp>

#include <gicp_slam/bev_image.h>
#include <gicp_slam/bev_relocalizer.h>
#include <gicp_slam/diagnostics.h>
#include <gicp_slam/lidar_odometry.h>
#include <gicp_slam/parameters.h>
#include <gicp_slam/slam_graph.h>
#include <gicp_slam/types.h>

namespace gicp_slam {

class GicpSlamNode : public rclcpp::Node {
public:
    explicit GicpSlamNode(const rclcpp::NodeOptions& options);
    ~GicpSlamNode();

private:
    void onInit();

    // -------------------------------------------------------------------------
    // ROS callbacks
    // -------------------------------------------------------------------------

    // Thin producer: stores the latest scan in pending_scan_ and returns so the
    // executor thread is never blocked by heavy processing.
    void onPointCloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg);

    // Odometry worker loop: drains pending_scan_ (depth-1, keep-latest) and runs
    // processScan on its own thread, so the executor stays free to integrate twists.
    void odomThreadFunc();

    // Node-side per-scan wrapper (odom worker thread): look up the sensor TF, run
    // the odometry engine (odom_->processScan), and carry out the resulting I/O --
    // publish odometry / frame, create the startup provisional node, enqueue
    // node-creation requests, and write diagnostics.
    void processScan(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg);

    // Populate the per-scan diagnostics that depend on post-odometry state (drift
    // vs ground truth, map->odom correction, init state, recovery counters) and
    // append one CSV row. No-op when the diagnostics CSV is closed. Called by
    // processScan with the engine's registration-path timing and final odom pose.
    void writeScanDiagnostics(const rclcpp::Time& scan_stamp, double t_odom_ms,
                              const Eigen::Isometry3d& last_lidar_odom_pose);

    // Set the calling (background) thread's scheduling: SCHED_BATCH + nice_level.
    // SCHED_BATCH avoids preempting the odom worker / executor on wakeup; nice
    // sets a fair-share weight below the worker's, so the thread makes steady
    // progress under load instead of being starved like SCHED_IDLE. Privilege-free
    // to lower; warns and continues on failure. Called from within the thread.
    void applyBackgroundScheduling(const char* name, int nice_level);

    // Body-frame twist with covariance. Forwarded to the odometry engine, which
    // integrates the dead-reckoning pose. A helper node is expected to fuse wheel
    // odometry and IMU upstream.
    void onTwist(
        const geometry_msgs::msg::TwistWithCovarianceStamped::ConstSharedPtr& msg);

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
    // SLAM logic
    // -------------------------------------------------------------------------

    // NodeCreateRequest (the odom-engine -> graph-writer payload) is defined in
    // lidar_odometry.h. The engine produces one in ScanOutcome::node_request; the
    // node worker pushes it to node_queue_ for the graph-writer thread below.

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
                                       const small_gicp::PointCloud::Ptr& slam_frame,
                                       const Eigen::Isometry3d& T_odom_anchor);

    // Background loop closure thread. Dequeues (node_id, source_cloud) work
    // items, alternating strictly between the oldest (front) and newest (back)
    // end of lc_queue_; sentinel and evicted-node pops do not consume a turn.
    // Snapshots candidate data under graph_mutex_, runs GICP without the lock,
    // then re-acquires graph_mutex_ to write results.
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

    // Run BEV-NCC + coarse+fine GICP on the top-M candidates for live_id via
    // bev_reloc_, merging passing results into hypotheses_. Caller holds no lock;
    // ref_nodes must be pre-snapshotted by the caller under graph_mutex_.
    void runBevGicpHypotheses(uint64_t live_id, const small_gicp::PointCloud& live_cloud,
        const BevImage& ref_bev, const Eigen::Isometry3d& T_live_node,
        const std::vector<BevRelocalizer::RefNode>& ref_nodes);

    // Re-score all hypotheses against all current live nodes, updating
    // aggregate_score, supporters, and contradictors on each. Caller holds no lock;
    // live_poses and ref_nodes must be pre-snapshotted by the caller under graph_mutex_.
    void rescoreHypotheses(
        const std::vector<uint64_t>& live_ids,
        const std::unordered_map<uint64_t, Eigen::Isometry3d>& live_poses,
        const std::unordered_map<uint64_t, small_gicp::PointCloud::Ptr>& cloud_cache,
        const std::vector<BevRelocalizer::RefNode>& ref_nodes);

    // Persistent PARTIAL-transition logging state, carried across loop iterations
    // in initThreadFunc to detect anchor changes and throttle repeated messages.
    struct PartialLogState {
        bool              announced      = false;
        uint64_t          last_seed_live = 0;
        uint64_t          last_seed_map  = 0;
        Eigen::Isometry3d last_T         = Eigen::Isometry3d::Identity();
    };

    // Return value of applyFoundTransition().
    struct FoundResult {
        bool applied = false;            // true if FOUND state was entered
        std::vector<uint64_t> requeue;   // live node ids to re-queue for LC
    };

    // Attempt the FOUND state transition for the best-scoring hypothesis.
    // Acquires graph_mutex_ internally. result.applied is true iff all gates
    // passed and the transition was executed. num_live_ids is used only for
    // diagnostic logging.
    FoundResult applyFoundTransition(
        const InitHypothesis& best, float score_best, float gap, size_t num_live_ids);

    // Attempt the PARTIAL state transition for the best-scoring hypothesis.
    // Acquires graph_mutex_ internally. Returns true if the speculative anchor
    // changed position (caller should trigger a map cloud republish). No-op if
    // score_best is below cfg_.init.partial_threshold_.
    bool applyPartialTransition(
        const InitHypothesis& best, float score_best, float gap, PartialLogState& state);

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
    // Delegates candidate generation and corroboration to bev_reloc_. Caller holds
    // no lock. Returns valid=false when the reference BEV could not be built (caller
    // should return kGated). ref_nodes_bev are deep-copied MapNodes used for BEV.
    RecoveryGicpResult runRecoveryGicp(
        uint64_t query_id,
        const std::vector<MapNode>& ref_nodes_bev,
        const std::vector<BevRelocalizer::RefNode>& ref_nodes,
        const std::vector<RecoveryClusterSnap>& cluster_snaps,
        const std::unordered_set<uint64_t>& distant_refs,
        const Eigen::Isometry3d& T_live_query,
        const small_gicp::PointCloud& query_cloud,
        uint64_t pose_gen);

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
    // Called once from the init thread after the reference BEV is built.
    void publishBevMap(const BevImage& bev, const rclcpp::Time& stamp);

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
    // Parameters (see include/gicp_slam/parameters.h for struct definitions)
    // -------------------------------------------------------------------------

    GicpSlamParams cfg_;

    // -------------------------------------------------------------------------
    // State
    // -------------------------------------------------------------------------

    SlamGraph::Ptr graph_;

    // Initialization state; NONE when no map was loaded at startup.
    // Atomic because it is written by the init thread and read from the main
    // and LC threads under varying locks. State transitions that must stay
    // consistent with graph contents are additionally made under graph_mutex_.
    std::atomic<InitState> init_state_{InitState::NONE};

    std::optional<uint64_t> startup_provisional_id_;

    // Live candidate alignments accumulated by the init thread.
    // Persists across queue items until FOUND or a manual reset.
    std::vector<InitHypothesis> hypotheses_;

    Eigen::Isometry3d T_provisional_offset_ = Eigen::Isometry3d::Identity();

    // Current map -> odom correction; updated after each graph optimization and
    // broadcast as the map -> odom TF.
    Eigen::Isometry3d T_map_odom_ = Eigen::Isometry3d::Identity();

    // The lidar-odometry engine (odom_, declared below) owns all per-scan odometry
    // and anchor state: the DR pose / covariance / pose buffer, the anchor origin
    // (T_odom_anchor), the rolling anchor maps, the leaf accumulator, and the
    // node-spacing references. The node keeps only the graph-side state below.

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

    // --- Diagnostics (pipeline health + per-scan CSV) ---
    DiagnosticsLog diag_log_;

    // Snapshot cross-thread counters under their locks, then delegate to diag_log_.
    void reportPipelineHealthIfDue();

    // Anchor odom pose stored at the most recent SLAM node creation.
    // Used with the optimized node pose to recover T_map_odom_ after optimization.
    Eigen::Isometry3d latest_node_anchor_odom_pose_ = Eigen::Isometry3d::Identity();
    uint64_t latest_node_id_ = 0;
    bool     has_any_node_   = false;

    // Dead-reckoning subsystem. onTwist (executor thread) forwards to
    // odom_->handleTwist(); the odom worker (odomThreadFunc) reads DR state through
    // odom_'s accessors. The engine owns the dr_mutex_ that serializes the two.
    // Worker-private odom state (T_odom_anchor_, last_lidar_odom_pose_,
    // current_leaf_map_, anchor_gicp_map_, consecutive_failures_,
    // last_scan_registered_, node_travel_ref_, reset_travel_ref_, leaf_extent_pose_,
    // the *_at_last_* poses) is touched only by the worker and needs no lock.
    // Constructed in onInit() after the parameters are declared (the engine sizes
    // its pose buffer from cfg_.odom.pose_buffer_max_age_). Declared after cfg_ and
    // diag_log_ so it is destroyed before the state it references.
    std::unique_ptr<LidarOdometry> odom_;

    // BEV-NCC + GICP candidate generation engine (init and recovery). Passive:
    // no graph access, no locks. Owns the BEV reference image cache used by
    // both initThreadFunc (loaded-node aggregate) and runRecoverySweep
    // (older live-node aggregate). Constructed in onInit() after params are
    // declared. Declared after odom_ so it is destroyed before shared state.
    std::unique_ptr<BevRelocalizer> bev_reloc_;

    // Process-wide TBB thread count cap. Constructed in onInit() after params are
    // declared; destroyed in the destructor, releasing the cap.
    std::unique_ptr<tbb::global_control> tbb_thread_cap_;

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

    // Diagnostics for the periodic map->odom broadcast (guarded by tf_mutex_).
    // Used to tell executor/lock starvation, a blocking publish, and late timer
    // firing apart when downstream consumers report stale map->odom.
    rclcpp::Time last_tf_tick_ros_{0, 0, RCL_ROS_TIME};
    std::chrono::steady_clock::time_point last_tf_warn_wall_{};

    // Serializes visualization publishing and gates it by graph version so a stale
    // snapshot (built from an older graph) is never published after a newer one.
    // last_pub_*_ver_ are the highest graph versions yet published on each channel;
    // a publish whose snapshot version is not newer is dropped. Guarded by pub_mutex_.
    std::mutex pub_mutex_;
    uint64_t   last_pub_graph_ver_ = 0;  // graph (node/edge) markers
    uint64_t   last_pub_cloud_ver_ = 0;  // map cloud + colored map markers

    // Sentinel node ID pushed to lc_queue_ to wake the LC thread without new work.
    static constexpr uint64_t LC_WAKEUP_SENTINEL = std::numeric_limits<uint64_t>::max();

    // Work deque fed by createNewNode() (push_back, so node ids increase from
    // front to back) and drained by lcThreadFunc(), which alternates popping the
    // oldest (front) and newest (back) items. The newest node yields the freshest
    // map->odom correction when it closes; the oldest has the least accumulated
    // drift in its initial guess, and each of its successes improves the guesses
    // of everything still queued. The FOUND requeue batch-inserts at the front
    // (oldest nodes in flight), preserving the ordering invariant.
    // Each item is (new_node_id, preprocessed_source_cloud).
    std::mutex              lc_mutex_;
    std::condition_variable lc_cv_;
    std::deque<std::pair<uint64_t, small_gicp::PointCloud::Ptr>> lc_queue_;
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

    // Work deque fed by createNewNode() (push_back) while init_state_ is
    // SEARCHING or PARTIAL. The worker pops the newest item (back): BEV-NCC
    // relocalization is a global search that needs no initial guess from prior
    // results, so the freshest scan at the robot's current location is always
    // the most valuable. Older entries are reached only if the thread catches up.
    // Each item is (live_node_id, preprocessed_source_cloud).
    std::mutex              init_mutex_;
    std::condition_variable init_cv_;
    std::deque<std::pair<uint64_t, small_gicp::PointCloud::Ptr>> init_queue_;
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
