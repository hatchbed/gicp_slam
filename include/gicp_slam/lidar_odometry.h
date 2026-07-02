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
#include <mutex>
#include <optional>

#include <Eigen/Geometry>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <hatchbed_common/transforms/pose_buffer.h>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <small_gicp/ann/gaussian_voxelmap.hpp>
#include <small_gicp/points/point_cloud.hpp>

#include <gicp_slam/diagnostics.h>
#include <gicp_slam/parameters.h>
#include <gicp_slam/types.h>

namespace gicp_slam {

// Payload handed from the odom worker to the graph-writer thread to create one
// node. All fields are snapshots taken on the worker so it can move on without
// holding any graph state. failure_triggered context (whether the node arose
// from a quality-gate failure vs the normal travel-distance trigger) is carried
// by the producer separately; this struct holds only the node's data.
struct NodeCreateRequest {
    VoxelMap::Ptr     leaf_map;          // finalized accumulator (moved from worker)
    Eigen::Isometry3d T_odom_anchor;     // odom-frame anchor origin of this node

    // Origin to use for this node's incoming odometry edge delta. Equals
    // T_odom_anchor except when a seam repair corrected the origin at the failure
    // reset that started this node's period: the edge then uses the repaired
    // origin, while the node pose and map->odom recovery keep the continuous
    // odom-frame origin so the correction lands in map->odom.
    Eigen::Isometry3d T_odom_anchor_for_edge = Eigen::Isometry3d::Identity();
    bool              seam_repaired  = false;  // T_odom_anchor_for_edge was repaired

    Info6d            edge_cov;          // covariance for this node's outgoing odom edge
    bool              edge_from_gicp = false;  // provenance of edge_cov (GICP vs DR)
    double            leaf_travel = 0.0;  // non-smeared leaf travel (diagnostics)
};

// What the node must do with the result of one processScan() call. The engine
// produces this plain struct and performs no I/O itself: the node publishes the
// odometry message and lidar frame, creates the startup provisional graph node,
// pushes the node-creation request to the graph-writer queue, and writes the
// per-scan diagnostics row. See docs/lidar_odometry_split_design.md.
struct ScanOutcome {
    enum class Status {
        kDropped,    // TF/cloud issue: nothing to publish, no diagnostics row
        kBootstrap,  // first scan / anchor bootstrapped: no odometry this scan
        kProcessed   // registration ran: publish + diagnostics
    };
    Status status = Status::kDropped;

    // Wall-clock duration of the registration path [ms] (diagnostics column).
    double t_odom_ms = 0.0;

    // Best lidar-odom pose in the odom frame: GICP result on success, or last-GICP
    // + DR delta on failure. Always current after a kProcessed scan; used by the
    // node for the lidar_frame publish and the ground-truth drift diagnostic.
    Eigen::Isometry3d last_lidar_odom_pose = Eigen::Isometry3d::Identity();

    // Set on a passing registration: the node publishes this on lidar_odom.
    std::optional<nav_msgs::msg::Odometry> odom_msg;

    // Registered frame in the odom frame, set only when the node requested it
    // (there are lidar_frame subscribers); the node publishes it as-is.
    std::optional<sensor_msgs::msg::PointCloud2> lidar_frame;

    // Distance- or failure-triggered node: the node pushes it to the graph-writer
    // queue. The engine has already rebuilt its anchor, so the next scan registers.
    std::optional<NodeCreateRequest> node_request;

    // Startup instant-localization node against a loaded map. The node creates the
    // graph node from the seed cloud at T_odom_anchor and advances init state.
    struct ProvisionalRequest {
        Eigen::Isometry3d           T_odom_anchor;
        small_gicp::PointCloud::Ptr seed_cloud;
    };
    std::optional<ProvisionalRequest> provisional_request;
};

// Lidar-odometry engine: owns the dead-reckoning (DR) state integrated from the
// twist input, the per-scan GICP registration against a rolling anchor map, the
// anchor lifecycle (reset / in-place refresh), and the leaf-map accumulation that
// feeds graph node creation.
//
// Threading: handleTwist() runs on the executor thread; processScan() runs on the
// odom worker thread. Both touch the DR state, serialized by the engine's own
// dr_mutex_ (a leaf lock: never held across GICP or while taking the node's
// graph_mutex_). All other engine state (anchor maps, leaf map, odom pose,
// node-spacing references) is worker-private and touched only from processScan.
//
// The engine performs no ROS I/O and never touches the graph: processScan returns
// a ScanOutcome describing the publishes / node-creation / provisional-node work
// for the owning node to carry out. See docs/lidar_odometry_split_design.md.
class LidarOdometry {
public:
    LidarOdometry(const GicpSlamParams& cfg, DiagnosticsLog& diag,
                  rclcpp::Logger logger, rclcpp::Clock::SharedPtr clock);

    // --- Executor thread ---

    // Integrate one body-frame twist into the DR pose and accumulate its
    // covariance. The first call establishes the DR frame. A helper node is
    // expected to fuse wheel odometry and IMU upstream.
    void handleTwist(const geometry_msgs::msg::TwistWithCovarianceStamped& msg);

    // True once the first twist has established the DR frame; the worker drops
    // scans until then.
    bool ready() const;

    // Snapshot-and-reset the twist throughput counters (twists, max inter-arrival
    // gap) under dr_mutex_, for the node's pipeline-health report.
    void snapshotTwistDiag(size_t& twists, double& twist_gap_max);

    // --- Odom worker thread ---

    // Run the full per-scan path on a raw cloud: deskew + convert to base frame
    // (using the latest twist and the node-provided base<-sensor transform), GICP
    // odometry against the anchor map with quality gates and two-stage fallback,
    // anchor lifecycle, and leaf accumulation / node-spacing triggers. Returns the
    // ScanOutcome for the node to act on. want_provisional: the node has a loaded
    // map and no live node yet (init_state STARTUP && graph non-empty), so a
    // bootstrap should surface a provisional-node request. want_frame: there are
    // lidar_frame subscribers, so build the registered frame in the outcome.
    ScanOutcome processScan(const sensor_msgs::msg::PointCloud2& msg,
                            const Eigen::Isometry3d& T_base_sensor,
                            bool want_provisional, bool want_frame);

    // --- Introspection (thread-safe snapshots; for consumers and unit tests) ---

    // Current dead-reckoning pose relative to the active anchor (snapshot of
    // T_anchor_dr_).
    Eigen::Isometry3d anchorDrPose() const;

    // Accumulated DR covariance since the current anchor start (snapshot of
    // sigma_dr_).
    Info6d sigmaDr() const;

private:
    // Why the current odom anchor was (re)built. Recorded per scan in the
    // diagnostics to distinguish the anchor's useful lifetime by cause.
    enum class AnchorReason { STARTUP = 0, NODE = 1, FAILURE = 2, ROTATION = 3 };

    // Dead-reckoning pose at a scan's capture time plus the gate covariance
    // accumulated since the last successful registration, snapshotted together
    // under dr_mutex_ so they are mutually consistent.
    struct DrAtScan {
        Eigen::Isometry3d T_dr_at_scan  = Eigen::Isometry3d::Identity();
        Info6d            sigma_dr_gate = Info6d::Zero();
    };

    // Result of a successful seam-repair registration at a failure reset: the
    // current scan registered against the retained last-good frame, recovering
    // the drift dead-reckoned over the failure window.
    struct SeamRepair {
        Eigen::Isometry3d T_odom_corrected;  // corrected current pose, odom frame
        Info6d            cov_anchor;        // repair GICP covariance, last-good frame
        double            corr_t = 0.0;      // correction vs DR pose [m]
        double            corr_r = 0.0;      // correction vs DR pose [rad]
    };

    // Outcome of evaluating the lidar-odometry quality gates against one GICP
    // registration result. Pure function of the result and the inputs.
    struct OdomGateResult {
        bool   passed      = false;
        int    gate_failed = 0;     // 0 none, 1 converge, 2 inlier, 3 cond, 4 mahal
        double condition   = 0.0;   // GICP Hessian condition number
        double mahal_d2    = -1.0;  // Mahalanobis D^2 vs DR; -1 if not evaluated
        Info6d cov_anchor  = Info6d::Identity();  // GICP covariance (no noise floor)
    };

    // --- Dead-reckoning helpers (touch DR state under dr_mutex_) ---
    void integrateTwist3d(const geometry_msgs::msg::Twist& twist,
                          const std::array<double, 36>& covariance, double dt);
    void integrateTwist2d(const geometry_msgs::msg::Twist& twist,
                          const std::array<double, 36>& covariance, double dt);
    geometry_msgs::msg::Twist beginScan(const rclcpp::Time& scan_stamp);
    DrAtScan snapshotDrAtScan(const rclcpp::Time& stamp);
    void subtractGateWindow(const Info6d& sigma_dr_gate_snap);
    std::optional<rclcpp::Time> poseBufferLatestStamp() const;
    void expirePoseBuffer(const rclcpp::Time& cutoff);
    void reexpressAnchorFrame(const rclcpp::Time& scan_stamp);
    Info6d sigmaDrGate() const;  // snapshot of sigma_dr_gate_ under dr_mutex_

    // --- Registration / anchor / node-creation helpers (worker-private state) ---

    // Run per-scan GICP against the anchor map and apply the quality gates. Fills
    // the odom diagnostics and odom_msg (into out). Returns true when the
    // consecutive-failure limit is reached and the caller should failure-reset.
    bool processLidarOdometry(const small_gicp::PointCloud::Ptr& cloud_base,
                              const rclcpp::Time& stamp, ScanOutcome& out);
    OdomGateResult evaluateOdomGate(const RegistrationResult& gicp,
                                    const Eigen::Isometry3d& T_init,
                                    const Info6d& sigma_dr_gate) const;
    void updateOdomStateOnSuccess(const RegistrationResult& gicp,
                                  const Info6d& cov_anchor,
                                  const Info6d& sigma_dr_gate_snap,
                                  const rclcpp::Time& stamp, ScanOutcome& out);
    bool updateOdomStateOnFailure(const RegistrationResult& gicp,
                                  const Eigen::Isometry3d& T_init,
                                  const rclcpp::Time& stamp);
    void buildAnchorMap(const small_gicp::PointCloud& cloud_base,
                        const Eigen::Isometry3d& T_place = Eigen::Isometry3d::Identity());
    void refreshAnchorInPlace(const small_gicp::PointCloud::Ptr& cloud_base);

    // Failure-reset seam repair: register the current scan against the retained
    // last-good frame (coarse+fine, DR initial guess, normal odom quality gates)
    // to recover the drift accumulated over the failure window. Corrects the
    // graph edge only; the odom output and anchor placement stay continuous.
    // Returns nullopt when disabled, no frame is retained, or the gates fail.
    std::optional<SeamRepair> trySeamRepair();

    // Reset the anchor (origin <- current odom pose, DR re-expressed, leaf reseeded,
    // anchor map rebuilt). Returns the pre-voxelized seed frame, which the caller
    // uses to populate a provisional-node request on bootstrap. repair, when set,
    // supplies the seam-corrected origin recorded for the next node's edge.
    small_gicp::PointCloud::Ptr resetAnchor(const rclcpp::Time& scan_stamp,
                                            const small_gicp::PointCloud::Ptr& cloud_base,
                                            AnchorReason reason,
                                            const SeamRepair* repair = nullptr);

    // Snapshot the current leaf into a NodeCreateRequest, then reset the anchor and
    // re-base the last-node travel reference. Returns nullopt if the leaf is empty.
    // repair, when set, provides the edge covariance for the failure-triggered node
    // and is forwarded to resetAnchor for the corrected-origin carry.
    std::optional<NodeCreateRequest> makeNodeAndReset(
        const rclcpp::Time& scan_stamp,
        const small_gicp::PointCloud::Ptr& cloud_base, bool failure_triggered,
        const SeamRepair* repair = nullptr);

    const GicpSlamParams&    cfg_;
    DiagnosticsLog&          diag_;
    rclcpp::Logger           logger_;
    rclcpp::Clock::SharedPtr clock_;

    // --- DR state (guarded by dr_mutex_) ---
    mutable std::mutex        dr_mutex_;
    geometry_msgs::msg::Twist last_twist_;
    rclcpp::Time              last_twist_stamp_;
    bool                      twist_initialized_ = false;

    // Dead-reckoning pose relative to the current anchor start, integrated from
    // the twist input. Re-expressed in the new anchor frame on every reset.
    Eigen::Isometry3d T_anchor_dr_ = Eigen::Isometry3d::Identity();

    // Accumulated pose covariance since the current anchor start (sigma_dr_) and
    // since the last successful registration (sigma_dr_gate_). In 2D mode only the
    // (x, y, rz) sub-block is populated. Both zero on every anchor reset; the gate
    // window additionally resets on each successful registration.
    Info6d sigma_dr_      = Info6d::Zero();
    Info6d sigma_dr_gate_ = Info6d::Zero();

    // Pose buffer: dead-reckoning poses in the current anchor frame, keyed by ROS
    // time. Used for per-point deskewing and scan-time pose lookup. All entries
    // are re-expressed in the new anchor frame whenever the anchor resets.
    hatchbed_common::transforms::PoseBuffer pose_buffer_;

    // --- Worker-private anchor / odom state (no lock; touched only in processScan) ---

    // Anchor origin in the odom frame, and the best lidar-odom pose in the odom
    // frame (GICP result on success, last-GICP + DR delta on failure).
    Eigen::Isometry3d T_odom_anchor_        = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d last_lidar_odom_pose_ = Eigen::Isometry3d::Identity();

    // DR pose when the last frame was merged into the leaf (frame gate) and when the
    // last successful registration ran (initial-guess DR delta). Reset on anchor reset.
    Eigen::Isometry3d T_anchor_dr_at_last_merge_ = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d T_anchor_dr_at_last_odom_  = Eigen::Isometry3d::Identity();

    // Lidar-odom pose when the anchor map was last (re)built; drives the in-place
    // rotation-refresh trigger.
    Eigen::Isometry3d anchor_refresh_pose_ = Eigen::Isometry3d::Identity();

    // Leaf voxelmap accumulating frames for the node currently being built (points
    // in anchor-local frame), and the fixed GICP anchor maps for the anchor period.
    VoxelMap::Ptr                     current_leaf_map_;
    small_gicp::GaussianVoxelMap::Ptr anchor_gicp_map_;
    small_gicp::GaussianVoxelMap::Ptr anchor_coarse_gicp_map_;  // coarse fallback target

    // Most recent successful GICP covariance in anchor frame (scaled, no floor),
    // used for the inter-node lidar odom edge.
    Info6d last_lidar_odom_cov_anchor_ = Info6d::Zero();
    bool   has_lidar_odom_cov_         = false;

    // Seam-repair state. last_good_frame_ is the most recent preprocessed frame
    // that passed the odometry quality gates, with its odom-frame pose; valid iff
    // has_lidar_odom_cov_. last_preprocessed_frame_ is the current scan's
    // preprocessed cloud, retained so a failure reset can reuse it as the repair
    // source without re-preprocessing.
    small_gicp::PointCloud::Ptr last_good_frame_;
    Eigen::Isometry3d           T_odom_last_good_ = Eigen::Isometry3d::Identity();
    small_gicp::PointCloud::Ptr last_preprocessed_frame_;

    // Corrected odom-frame origin of the current anchor period: equals
    // T_odom_anchor_ unless the reset that started this period was seam-repaired.
    // Emitted as T_odom_anchor_for_edge in the next node request.
    Eigen::Isometry3d T_odom_anchor_corrected_ = Eigen::Isometry3d::Identity();
    bool              anchor_origin_repaired_  = false;

    // Anchor lifetime diagnostics and failure tracking.
    size_t anchor_age_           = 0;
    int    anchor_reason_        = 0;  // AnchorReason
    int    consecutive_failures_ = 0;
    bool   last_scan_registered_ = false;
    size_t odom_scan_count_      = 0;  // odom profiler print interval

    // Bounded node-spacing references, both in the continuous odom frame so they are
    // robust to anchor moves between nodes. node_travel_ref_ resets only on node
    // creation (max-distance term); reset_travel_ref_ resets on every anchor reset
    // (min-distance term); leaf_extent_pose_ tracks the last frame inserted.
    Eigen::Isometry3d node_travel_ref_  = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d reset_travel_ref_ = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d leaf_extent_pose_ = Eigen::Isometry3d::Identity();
};

}  // namespace gicp_slam
