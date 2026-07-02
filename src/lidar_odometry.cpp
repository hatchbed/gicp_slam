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

#include <gicp_slam/lidar_odometry.h>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <limits>
#include <utility>

#include <Eigen/Eigenvalues>
#include <hatchbed_common/logging.h>
#include <hatchbed_common/logging/message_formatting.h>
#include <hatchbed_common/pointcloud/point_cloud2_util.hpp>
#include <hatchbed_common/simple_profiler.h>
#include <small_gicp/util/downsampling_tbb.hpp>
#include <tf2_eigen/tf2_eigen.hpp>

#include <gicp_slam/lidar_utils.h>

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

LidarOdometry::LidarOdometry(const GicpSlamParams& cfg, DiagnosticsLog& diag,
                             rclcpp::Logger logger, rclcpp::Clock::SharedPtr clock)
    : cfg_(cfg),
      diag_(diag),
      logger_(std::move(logger)),
      clock_(std::move(clock)),
      pose_buffer_(cfg.odom.pose_buffer_max_age)
{}

void LidarOdometry::handleTwist(
    const geometry_msgs::msg::TwistWithCovarianceStamped& msg)
{
    // Runs on the executor thread; the odom worker reads/writes the same DR state.
    // Hold dr_mutex_ for the whole (cheap) integration.
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);

    const auto& stamp = msg.header.stamp;
    last_twist_ = msg.twist.twist;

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
    ++diag_.twists;
    if (dt > 0.0 && dt < 1.0) {
        diag_.twist_gap_max = std::max(diag_.twist_gap_max, dt);
    }

    // Skip stale messages and zero-dt steps (duplicate stamps)
    if (dt <= 0.0 || dt > 1.0) {
        return;
    }

    if (cfg_.general.mode_3d) {
        integrateTwist3d(msg.twist.twist, msg.twist.covariance, dt);
    } else {
        integrateTwist2d(msg.twist.twist, msg.twist.covariance, dt);
    }

    // Record the post-integration pose for deskewing lookups.
    pose_buffer_.push(rclcpp::Time(stamp), T_anchor_dr_);
}

void LidarOdometry::integrateTwist3d(const geometry_msgs::msg::Twist& twist,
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

void LidarOdometry::integrateTwist2d(const geometry_msgs::msg::Twist& twist,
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

bool LidarOdometry::ready() const {
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);
    return twist_initialized_;
}

void LidarOdometry::snapshotTwistDiag(size_t& twists, double& twist_gap_max) {
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);
    twists              = diag_.twists;
    twist_gap_max       = diag_.twist_gap_max;
    diag_.twists        = 0;
    diag_.twist_gap_max = 0.0;
}

geometry_msgs::msg::Twist LidarOdometry::beginScan(const rclcpp::Time& scan_stamp) {
    // Snapshot the latest twist (for deskew) and the buffer lag (scan stamp vs
    // newest integrated twist). A growing lag means the twist pipeline is falling
    // behind.
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);
    geometry_msgs::msg::Twist twist_now = last_twist_;
    ++diag_.scans;
    if (const auto latest = pose_buffer_.latestStamp()) {
        const double lag = (scan_stamp - *latest).seconds();
        diag_.lag_sum += lag;
        diag_.lag_max  = std::max(diag_.lag_max, lag);
    }
    return twist_now;
}

LidarOdometry::DrAtScan LidarOdometry::snapshotDrAtScan(const rclcpp::Time& stamp) {
    // Look up the dead-reckoning pose at the scan capture time, and snapshot the
    // gate covariance, under dr_mutex_. Distinguishes two miss cases:
    //   - scan newer than buffer: twist not yet integrated; latest T_anchor_dr_ is closest.
    //   - scan older than buffer: trigger scan aged out under worker load; use the oldest
    //     surviving DR pose as a temporally closer proxy than the latest.
    DrAtScan out;

    // Time the acquisition: a large wait here means handleTwist (executor thread)
    // was holding dr_mutex_ while descheduled -- mutex blocking, not preemption.
    const auto dr_wt0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);
    const double dr_wait_ns = std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now() - dr_wt0).count();
    diag_.current.dr_wait_ms += dr_wait_ns * 1e-6;
    diag_.dr_wait_ns += dr_wait_ns;
    const auto T_dr_opt = pose_buffer_.lookup(stamp);
    if (T_dr_opt) {
        out.T_dr_at_scan = *T_dr_opt;
    } else {
        ++diag_.lookup_miss;
        diag_.current.lookup_miss = true;
        const auto earliest = pose_buffer_.earliestStamp();
        if (earliest && stamp < *earliest) {
            HB_WARN_THROTTLE(logger_, clock_, 5000,
                "Scan stamp {:.3f}s aged out of pose buffer [{:.3f}, {:.3f}]s "
                "({} entries); using earliest DR pose as initial-guess proxy.",
                stamp.seconds(), earliest->seconds(),
                pose_buffer_.latestStamp().value_or(stamp).seconds(),
                pose_buffer_.size());
            out.T_dr_at_scan = pose_buffer_.lookup(*earliest).value_or(T_anchor_dr_);
        } else {
            HB_WARN_THROTTLE(logger_, clock_, 5000,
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
        diag_.current.buf_lag_ms = 1000.0 * (stamp - *latest).seconds();
    }
    return out;
}

Eigen::Isometry3d LidarOdometry::anchorDrPose() const {
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);
    return T_anchor_dr_;
}

Info6d LidarOdometry::sigmaDr() const {
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);
    return sigma_dr_;
}

Info6d LidarOdometry::sigmaDrGate() const {
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);
    return sigma_dr_gate_;
}

void LidarOdometry::subtractGateWindow(const Info6d& sigma_dr_gate_snap) {
    // Subtract (rather than zero) under dr_mutex_ so DR covariance that handleTwist
    // accumulated during the GICP computation is preserved.
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);
    sigma_dr_gate_ -= sigma_dr_gate_snap;
}

std::optional<rclcpp::Time> LidarOdometry::poseBufferLatestStamp() const {
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);
    return pose_buffer_.latestStamp();
}

void LidarOdometry::expirePoseBuffer(const rclcpp::Time& cutoff) {
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);
    pose_buffer_.expireBefore(cutoff);
}

void LidarOdometry::reexpressAnchorFrame(const rclcpp::Time& scan_stamp) {
    // Re-express the DR state in the new anchor frame. Distinguishes two miss cases:
    //   - scan newer than buffer: twist not yet integrated; T_anchor_dr_ is closest.
    //   - scan older than buffer: trigger scan aged out under worker load; use the
    //     oldest surviving DR pose to avoid a full-window jump in the anchor origin.
    std::lock_guard<std::mutex> dr_lock(dr_mutex_);
    Eigen::Isometry3d T_dr_at_scan;
    const auto T_dr_opt = pose_buffer_.lookup(scan_stamp);
    if (T_dr_opt) {
        T_dr_at_scan = *T_dr_opt;
    } else {
        const auto earliest = pose_buffer_.earliestStamp();
        if (earliest && scan_stamp < *earliest) {
            HB_WARN_THROTTLE(logger_, clock_, 5000,
                "Scan stamp {:.3f}s aged out of pose buffer [{:.3f}, {:.3f}]s "
                "({} entries); anchor reset will use earliest DR pose as proxy.",
                scan_stamp.seconds(), earliest->seconds(),
                pose_buffer_.latestStamp().value_or(scan_stamp).seconds(),
                pose_buffer_.size());
            T_dr_at_scan = pose_buffer_.lookup(*earliest).value_or(T_anchor_dr_);
        } else {
            HB_WARN_THROTTLE(logger_, clock_, 5000,
                "Pose buffer does not cover scan stamp {:.3f}s; buffer [{:.3f}, {:.3f}]s "
                "({} entries); anchor reset will use latest DR pose.",
                scan_stamp.seconds(),
                pose_buffer_.earliestStamp().value_or(scan_stamp).seconds(),
                pose_buffer_.latestStamp().value_or(scan_stamp).seconds(),
                pose_buffer_.size());
            T_dr_at_scan = T_anchor_dr_;
        }
    }

    // Re-express all buffered dead reckoning poses in the new anchor frame.
    pose_buffer_.applyTransform(T_dr_at_scan.inverse());

    // Chain the live DR pose into the new anchor frame rather than resetting to
    // Identity: twists newer than the scan stamp have already been integrated into
    // T_anchor_dr_, and zeroing it would silently drop that motion, leaving
    // subsequent integration (and the poses it pushes into the buffer) offset from
    // the re-expressed buffer entries by up to a scan period of travel on every
    // re-anchor.
    T_anchor_dr_   = T_dr_at_scan.inverse() * T_anchor_dr_;
    sigma_dr_      = Info6d::Zero();
    sigma_dr_gate_ = Info6d::Zero();
}

// ---------------------------------------------------------------------------
// Per-scan processing (odom worker thread)
// ---------------------------------------------------------------------------

ScanOutcome LidarOdometry::processScan(
    const sensor_msgs::msg::PointCloud2& msg,
    const Eigen::Isometry3d& T_base_sensor,
    bool want_provisional, bool want_frame)
{
    ScanOutcome out;

    // Odom profiler: one frame per scan; finalized before node creation so the
    // node-creation profiler starts fresh on the same thread-local instance.
    profile::push();
    bool odom_prof_done = false;
    auto flush_odom_prof = [&]() {
        if (!odom_prof_done) {
            profile::pop();
            profile::finalize();
            odom_prof_done = true;
            if (++odom_scan_count_ % 50 == 0) {
                HB_INFO(logger_, "Odom profile (scan):{}", profile::get());
            }
        }
    };
    struct OdomProfGuard {
        decltype(flush_odom_prof)& f;
        ~OdomProfGuard() { f(); }
    } _opg{flush_odom_prof};

    const rclcpp::Time scan_stamp(msg.header.stamp);

    // Snapshot the latest twist (for deskew) and update the scan-count / buffer-lag
    // diagnostics.
    const geometry_msgs::msg::Twist twist_now = beginScan(scan_stamp);

    profile_scope("deskew");
    sensor_msgs::msg::PointCloud2 cloud_base_msg;
    if (cfg_.general.deskew && hatchbed_common::pointcloud::hasField<uint32_t>(msg, "t")) {
        hatchbed_common::pointcloud::transformAndDeskewPointCloud(
            msg,
            Eigen::Vector3d(
                twist_now.linear.x, twist_now.linear.y, twist_now.linear.z),
            Eigen::Vector3d(
                twist_now.angular.x, twist_now.angular.y, twist_now.angular.z),
            T_base_sensor,
            cloud_base_msg);
    } else {
        if (cfg_.general.deskew) {
            HB_WARN_THROTTLE(logger_, clock_, 10000,
                "Deskewing enabled but no uint32 't' field found in point cloud; "
                "processing without deskewing.");
        }
        hatchbed_common::pointcloud::transformPointCloud(msg, T_base_sensor, cloud_base_msg);
    }

    profile_scope("convert");
    auto cloud_base = lidar_utils::fromRosMsg(cloud_base_msg);
    if (!cloud_base || cloud_base->empty()) {
        out.status = ScanOutcome::Status::kDropped;
        return out;
    }

    // Bootstrap the anchor map on the very first scan (startup only).
    // Anchor reset sub-steps are timed inside buildAnchorMap.
    if (!anchor_gicp_map_) {
        profile_scope("anchor_reset");
        auto slam_frame = resetAnchor(scan_stamp, cloud_base, AnchorReason::STARTUP);
        // On startup with a loaded map, surface a provisional-node request so the
        // node can localize instantly; it advances init state on its side.
        if (want_provisional) {
            out.provisional_request =
                ScanOutcome::ProvisionalRequest{T_odom_anchor_, slam_frame};
        }
        out.status = ScanOutcome::Status::kBootstrap;
        return out;
    }

    // Per-scan GICP for lidar odometry output. Internal profile_scope calls
    // (odom_downsample, odom_preprocess, odom_gicp, odom_quality) appear as
    // sequential siblings in this profiler frame.
    const auto t_odom0 = std::chrono::steady_clock::now();
    const double t_odom_cpu0 = threadCpuSeconds();
    // processLidarOdometry returns true only when consecutive quality-gate failures
    // request a failure reset; the rebuild is handled below so it can first decide
    // whether to finalize the leaf into a seam node.
    const bool failure_reset_requested = processLidarOdometry(cloud_base, scan_stamp, out);
    // Thread-CPU time of the (graph-lock-free) odom path. If t_odom_ms (wall) far
    // exceeds this, the worker was stalled inside a lock-free section -> preemption
    // (or the dr_mutex_ wait captured in diag_.current.dr_wait_ms).
    diag_.current.t_odom_cpu_ms = (threadCpuSeconds() - t_odom_cpu0) * 1000.0;
    out.t_odom_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_odom0).count();
    out.status = ScanOutcome::Status::kProcessed;
    out.last_lidar_odom_pose = last_lidar_odom_pose_;

    // Build the registered lidar frame in the odom frame when the node has
    // subscribers. last_lidar_odom_pose_ is always current: GICP result on success,
    // or last-GICP + DR delta on failure (set inside processLidarOdometry).
    if (want_frame) {
        sensor_msgs::msg::PointCloud2 cloud_odom;
        hatchbed_common::pointcloud::transformPointCloud(
            cloud_base_msg, last_lidar_odom_pose_, cloud_odom);
        cloud_odom.header.stamp    = scan_stamp;
        cloud_odom.header.frame_id = cfg_.general.odom_frame;
        out.lidar_frame = std::move(cloud_odom);
    }

    // Failure reset (consecutive quality-gate failures): the single-frame anchor is
    // stale. Before discarding the accumulated leaf, decide whether its non-smeared
    // travel (reset reference -> last good frame) is worth finalizing into a seam
    // node. This preserves a good submap across the seam and bounds how much a
    // failure poisons the graph; sub-min leaves are discarded as before.
    if (failure_reset_requested) {
        // Seam repair: re-register the current scan against the retained last-good
        // frame to recover the drift dead-reckoned over the failure window. The
        // result corrects the graph edge only; the anchor placement and the odom
        // output are untouched so /lidar_odom stays continuous.
        const std::optional<SeamRepair> repair = trySeamRepair();
        const SeamRepair* repair_ptr = repair ? &*repair : nullptr;

        const double leaf_travel = (reset_travel_ref_.inverse() * leaf_extent_pose_)
                                       .translation().head<2>().norm();
        const bool make_seam =
            cfg_.general.node_min_travel_distance > 0.0 &&
            leaf_travel >= cfg_.general.node_min_travel_distance &&
            current_leaf_map_ && !current_leaf_map_->flat_voxels.empty();

        if (make_seam) {
            // makeNodeAndReset rebuilds the anchor (resetAnchor with FAILURE) and
            // runs its own profiler frame, so finalize the odom profiler first.
            flush_odom_prof();
            out.node_request = makeNodeAndReset(
                scan_stamp, cloud_base, /*failure_triggered=*/true, repair_ptr);
        } else {
            // Sub-min content: discard the leaf and rebuild the anchor (legacy
            // behavior). The profile_scope lands in the still-active odom frame.
            // The corrected origin still carries into the next node's edge.
            profile_scope("anchor_reset");
            resetAnchor(scan_stamp, cloud_base, AnchorReason::FAILURE, repair_ptr);
        }

        expirePoseBuffer(scan_stamp - rclcpp::Duration::from_seconds(1.0));
        return out;
    }

    // Frame accumulation gate: skip frames where the robot hasn't moved enough.
    // Snapshot the DR pose once and reuse it for the gate and the re-anchor
    // distance check below.
    const Eigen::Isometry3d T_dr_now = anchorDrPose();
    const Eigen::Isometry3d T_delta = T_anchor_dr_at_last_merge_.inverse() * T_dr_now;
    const double frame_dist  = T_delta.translation().head<2>().norm();
    const double frame_angle = Eigen::AngleAxisd(T_delta.linear()).angle();

    if (frame_dist < cfg_.general.frame_min_distance &&
        frame_angle < cfg_.general.frame_min_angle) {
        expirePoseBuffer(scan_stamp - rclcpp::Duration::from_seconds(1.0));
        return out;
    }
    T_anchor_dr_at_last_merge_ = T_dr_now;

    // Insert frame into leaf voxelmap in anchor-local frame using the best pose
    // estimate. When leaf_require_registration_ the insert is gated on a passed
    // registration so the submap stays non-smeared: on a failure the leaf stops
    // growing (coverage gap) rather than accumulating a smeared frame, which also
    // makes the seam-node min-travel test meaningful. leaf_extent_pose_ tracks the
    // odom pose of the last frame actually inserted. Pre-voxelize to limit same-frame
    // point density per cell, preserving per-cell capacity for multi-frame accumulation.
    if (!cfg_.general.leaf_require_registration || last_scan_registered_) {
        profile_scope("slam_downsample");
        auto slam_frame = small_gicp::voxelgrid_sampling_tbb(
            *cloud_base, cfg_.slam.frame_voxel_size);

        profile_scope("slam_insert");
        current_leaf_map_->insert(*slam_frame, T_odom_anchor_.inverse() * last_lidar_odom_pose_);
        leaf_extent_pose_ = last_lidar_odom_pose_;
    }

    // Bounded node spacing. Cut a node when travel since the last node reaches the
    // max bound AND travel since the last leaf reset reaches the min bound, so every
    // node carries >= min content and spacing is bounded near max regardless of
    // anchor moves between nodes. Both distances are net displacement in odom frame.
    bool trigger_reanchor = false;
    const double dist_from_node = (node_travel_ref_.inverse() * last_lidar_odom_pose_)
                                      .translation().head<2>().norm();
    const double dist_from_reset = (reset_travel_ref_.inverse() * last_lidar_odom_pose_)
                                       .translation().head<2>().norm();
    if (dist_from_node >= cfg_.general.node_travel_distance &&
        dist_from_reset >= cfg_.general.node_min_travel_distance) {
        trigger_reanchor = true;
    }

    // In-place single-frame anchor refresh on accumulated rotation since the last
    // anchor build. Restores registration overlap during in-place / slow turning
    // WITHOUT moving the anchor origin or creating a node, so the leaf map keeps
    // accumulating across it. Done before finalizing the profiler so its
    // anchor_refresh scope is captured.
    if (!trigger_reanchor) {
        const double rot_since_refresh = Eigen::AngleAxisd(
            anchor_refresh_pose_.linear().transpose() *
            last_lidar_odom_pose_.linear()).angle();
        if (rot_since_refresh >= cfg_.general.node_travel_angle) {
            refreshAnchorInPlace(cloud_base);
        }
    }

    // Finalize the odom profiler before node creation so the worker's anchor-reset
    // profiler starts a clean frame on the same thread-local instance.
    flush_odom_prof();

    if (trigger_reanchor) {
        // Distance-triggered node; failure-triggered nodes are handled above.
        out.node_request =
            makeNodeAndReset(scan_stamp, cloud_base, /*failure_triggered=*/false);
    }

    expirePoseBuffer(scan_stamp - rclcpp::Duration::from_seconds(1.0));
    return out;
}

// ---------------------------------------------------------------------------
// Lidar odometry
// ---------------------------------------------------------------------------

LidarOdometry::OdomGateResult LidarOdometry::evaluateOdomGate(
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
    if (gicp.inlier_percent < cfg_.slam.odom_min_inlier_percent) {
        out.passed = false;
        out.gate_failed = 2;
        return out;
    }

    // --- Gate 3: H condition number ---
    if (out.condition > cfg_.slam.max_condition_number) {
        out.passed = false;
        out.gate_failed = 3;
        return out;
    }

    // GICP covariance in anchor frame (no noise floor yet).
    out.cov_anchor = lidar_utils::computeGicpCovariance(gicp, cfg_.cov_scale_);

    // --- Gate 4: Mahalanobis check vs dead-reckoning ---
    // sigma_dr_gate accumulates since the last successful registration, matching
    // the innovation window T_diff = T_init^-1 * T_gicp. Skip when near zero (the
    // very first scan in a new window).
    if (sigma_dr_gate.trace() > 1e-10) {
        const Eigen::Isometry3d T_diff = T_init.inverse() * gicp.T_target_source;
        const Pose6d delta = lidar_utils::isometryToPose(T_diff);

        Info6d cov_anchor_with_floor = out.cov_anchor;
        cov_anchor_with_floor += cfg_.cov_noise_floor_.asDiagonal();

        double D2;
        if (cfg_.general.mode_3d) {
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
        if (D2 > cfg_.mahal_threshold_) {
            out.passed = false;
            out.gate_failed = 4;
        }
    }

    return out;
}

bool LidarOdometry::processLidarOdometry(
    const small_gicp::PointCloud::Ptr& cloud_base,
    const rclcpp::Time& stamp, ScanOutcome& out)
{
    // profile_scope calls here are siblings in the odom profiler frame started by
    // processScan (which calls profile::push() before invoking this function).

    small_gicp::PointCloud::Ptr source_cloud = cloud_base;

    diag_.current = DiagnosticsLog::OdomDiag{};
    diag_.current.n_in = cloud_base->size();

    profile_scope("odom_downsample");
    if (cfg_.odom.frame_voxel_size > 0.0) {
        source_cloud = small_gicp::voxelgrid_sampling_tbb(
            *cloud_base, cfg_.odom.frame_voxel_size);
    }

    profile_scope("odom_preprocess");
    auto preprocessed = lidar_utils::preprocessCloud(
        *source_cloud, cfg_.odom.frame_knn, cfg_.odom.frame_cov_floor);
    if (preprocessed->empty()) {
        return false;
    }
    diag_.current.n_ds = preprocessed->size();

    // Retained for a potential seam repair at a failure reset on this scan.
    last_preprocessed_frame_ = preprocessed;

    // Snapshot the DR pose at the scan stamp and the gate covariance together under
    // dr_mutex_; the lock is released before GICP runs.
    const DrAtScan dr_snap = snapshotDrAtScan(stamp);
    const Eigen::Isometry3d T_dr_at_scan      = dr_snap.T_dr_at_scan;
    const Info6d            sigma_dr_gate_snap = dr_snap.sigma_dr_gate;

    // Initial guess: last known pose (GICP result or DR estimate) + DR delta since
    // that pose. On the first call after an anchor reset, last_lidar_odom_pose_ is
    // T_odom_anchor_ and T_anchor_dr_at_last_odom_ is Identity, so this naturally
    // degenerates to T_dr_at_scan.
    const Eigen::Isometry3d T_anchor_base_last =
        T_odom_anchor_.inverse() * last_lidar_odom_pose_;
    const Eigen::Isometry3d T_dr_delta =
        T_anchor_dr_at_last_odom_.inverse() * T_dr_at_scan;
    const Eigen::Isometry3d T_init = T_anchor_base_last * T_dr_delta;
    diag_.current.dr_delta_t = T_dr_delta.translation().norm();
    diag_.current.dr_delta_r = Eigen::AngleAxisd(T_dr_delta.linear()).angle();

    profile_scope("odom_gicp");
    small_gicp::RegistrationSetting setting;
    setting.type = small_gicp::RegistrationSetting::VGICP;
    setting.max_correspondence_distance = cfg_.odom.gicp_max_correspondence;
    setting.max_iterations = cfg_.odom.max_iter;

    const auto t_gicp0 = std::chrono::steady_clock::now();
    RegistrationResult gicp = lidar_utils::registerRaw(
        *anchor_gicp_map_, *preprocessed, T_init, setting);
    diag_.current.t_gicp_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_gicp0).count();

    profile_scope("odom_quality");
    OdomGateResult gate = evaluateOdomGate(gicp, T_init, sigma_dr_gate_snap);

    // Two-stage fallback: when the single-stage registration fails the quality gate,
    // retry with a coarse pass (larger cell map, wider correspondence distance) to
    // recover a better alignment, then refine against the normal anchor map from the
    // coarse result. Accept the refined result only if it passes the same gates.
    if (!gate.passed && cfg_.odom.two_stage_fallback && anchor_coarse_gicp_map_) {
        small_gicp::RegistrationSetting coarse_setting;
        coarse_setting.type = small_gicp::RegistrationSetting::VGICP;
        coarse_setting.max_correspondence_distance = cfg_.odom.coarse_corr_dist;
        coarse_setting.max_iterations = cfg_.odom.coarse_max_iter;

        const auto t_fb0 = std::chrono::steady_clock::now();
        const auto coarse = lidar_utils::registerRaw(
            *anchor_coarse_gicp_map_, *preprocessed, T_init, coarse_setting);
        const auto refined = lidar_utils::registerRaw(
            *anchor_gicp_map_, *preprocessed, coarse.T_target_source, setting);
        diag_.current.t_gicp_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_fb0).count();

        const OdomGateResult refined_gate =
            evaluateOdomGate(refined, T_init, sigma_dr_gate_snap);
        diag_.current.fallback = refined_gate.passed ? 2 : 1;
        if (refined_gate.passed) {
            gicp = refined;
            gate = refined_gate;
        }
    }

    const double gicp_condition = gate.condition;
    const Info6d cov_anchor     = gate.cov_anchor;
    bool         passed         = gate.passed;
    diag_.current.gate_failed   = gate.gate_failed;
    diag_.current.mahal_d2      = gate.mahal_d2;
    diag_.current.mahal_thr     = cfg_.mahal_threshold_;
    diag_.current.anchor_age    = anchor_age_;
    diag_.current.anchor_reason = anchor_reason_;

    // Diagnostics from the final (possibly fallback-refined) result. The innovation
    // is the per-scan correction the lidar applies on top of DR.
    {
        const Eigen::Isometry3d innov = T_init.inverse() * gicp.T_target_source;
        diag_.current.converged   = gicp.converged;
        diag_.current.iterations  = gicp.iterations;
        diag_.current.num_inliers = gicp.num_inliers;
        diag_.current.inlier_pct  = gicp.inlier_percent;
        diag_.current.condition   = gicp_condition;
        diag_.current.innov_t     = innov.translation().norm();
        diag_.current.innov_r     = Eigen::AngleAxisd(innov.linear()).angle();
        diag_.current.innov_x     = innov.translation().x();
        diag_.current.innov_y     = innov.translation().y();
        diag_.current.innov_yaw   = std::atan2(innov.linear()(1, 0), innov.linear()(0, 0));
    }

    if (!passed) {
        HB_DEBUG(logger_, "[odom] quality gate {} failed (inlier {:.1f}%, cond {:.1f}).",
                 gate.gate_failed, gicp.inlier_percent, gicp_condition);
    }

    T_anchor_dr_at_last_odom_ = T_dr_at_scan;
    diag_.current.passed = passed;
    last_scan_registered_ = passed;
    if (passed) {
        updateOdomStateOnSuccess(gicp, cov_anchor, sigma_dr_gate_snap, stamp, out);
        // Retain the frame at its verified pose as the seam-repair target.
        last_good_frame_  = preprocessed;
        T_odom_last_good_ = last_lidar_odom_pose_;
    } else if (updateOdomStateOnFailure(gicp, T_init, stamp)) {
        // Consecutive-failure limit hit: request an anchor failure-reset. The rebuild
        // is deferred to processScan, which first decides whether the accumulated
        // (non-smeared) leaf is worth finalizing into a seam node.
        return true;
    }

    return false;
}

void LidarOdometry::updateOdomStateOnSuccess(const RegistrationResult& gicp,
                                             const Info6d& cov_anchor,
                                             const Info6d& sigma_dr_gate_snap,
                                             const rclcpp::Time& stamp, ScanOutcome& out) {
    consecutive_failures_      = 0;
    diag_.current.consec_fail  = 0;
    ++anchor_age_;  // one more successful registration against the current anchor

    // Lidar odom pose in odom frame: T_odom_anchor * T_anchor_base_gicp
    last_lidar_odom_pose_ = T_odom_anchor_ * gicp.T_target_source;
    last_lidar_odom_pose_.linear() =
        Eigen::Quaterniond(last_lidar_odom_pose_.linear()).normalized().toRotationMatrix();
    if (!cfg_.general.mode_3d) {
        // In 2D mode project to a pure-yaw pose so that rx/ry tilt from the 3D GICP
        // does not accumulate into T_odom_anchor_ across anchor resets and cause leaf
        // map frames to diverge from the zeroed node pose used by the pose graph.
        last_lidar_odom_pose_ = lidar_utils::flatten2d(last_lidar_odom_pose_);
    }

    // Store covariance for the inter-node lidar odometry edge.
    last_lidar_odom_cov_anchor_ = cov_anchor;
    has_lidar_odom_cov_         = true;

    // Reset the gate window so the next scan's innovation is measured from this
    // successful registration, not from the anchor start. Subtract the snapshot
    // (rather than zeroing) so DR covariance accumulated during the GICP computation
    // is preserved.
    subtractGateWindow(sigma_dr_gate_snap);

    // Rotate covariance from anchor frame to odom frame, then add noise floor.
    // Cov_odom = J * cov_anchor * J^T + noise_floor,  J = diag(R, R), R = R_odom_anchor
    const Eigen::Matrix3d R = T_odom_anchor_.linear();
    Info6d J = Info6d::Zero();
    J.block<3, 3>(0, 0) = R;
    J.block<3, 3>(3, 3) = R;
    Info6d cov_odom = J * cov_anchor * J.transpose();
    cov_odom += cfg_.cov_noise_floor_.asDiagonal();

    nav_msgs::msg::Odometry odom_msg;
    odom_msg.header.stamp    = stamp;
    odom_msg.header.frame_id = cfg_.general.odom_frame;
    odom_msg.child_frame_id  = cfg_.general.base_frame;
    odom_msg.pose.pose       = tf2::toMsg(last_lidar_odom_pose_);
    for (int r = 0; r < 6; r++) {
        for (int c = 0; c < 6; c++) {
            odom_msg.pose.covariance[static_cast<size_t>(r * 6 + c)] =
                cov_odom(r, c);
        }
    }
    out.odom_msg = std::move(odom_msg);
}

bool LidarOdometry::updateOdomStateOnFailure(const RegistrationResult& gicp,
                                             const Eigen::Isometry3d& T_init,
                                             const rclcpp::Time& stamp) {
    consecutive_failures_++;
    ++diag_.odom_fail;
    diag_.current.consec_fail = consecutive_failures_;

    // Best estimate: last known pose + DR delta since then (same as T_init)
    last_lidar_odom_pose_ = T_odom_anchor_ * T_init;
    last_lidar_odom_pose_.linear() =
        Eigen::Quaterniond(last_lidar_odom_pose_.linear()).normalized().toRotationMatrix();
    if (!cfg_.general.mode_3d) {
        last_lidar_odom_pose_ = lidar_utils::flatten2d(last_lidar_odom_pose_);
    }

    // Phase 0 failure correlation: was the initial guess stale (buffer lag), and how
    // far did GICP move from it? A large innovation with low buffer lag points to
    // degenerate geometry; a large lag points to a stale guess.
    const Eigen::Isometry3d innov = T_init.inverse() * gicp.T_target_source;
    const double innov_t = innov.translation().norm();
    const double innov_r = Eigen::AngleAxisd(innov.linear()).angle();
    double buf_lag = 0.0;
    if (const auto latest = poseBufferLatestStamp()) {
        buf_lag = (stamp - *latest).seconds();
    }
    HB_WARN_THROTTLE(logger_, clock_, 1000,
                     "Lidar odom quality gate failed (failures: {} / {}, inlier %: {:.2f}, "
                     "cond: {:.2f}, buffer lag: {:.0f}ms, innovation: {:.3f}m {:.3f}rad)",
                     consecutive_failures_, cfg_.slam.max_consecutive_failures,
                     gicp.inlier_percent,
                     diag_.current.condition, 1000.0 * buf_lag, innov_t, innov_r);

    if (consecutive_failures_ >= cfg_.slam.max_consecutive_failures) {
        ++diag_.anchor_reset;  // Phase 0: drift-seam-inducing failure reset
        diag_.current.anchor_reset = true;
        HB_WARN(logger_, "Anchor reset after {} consecutive failures.", consecutive_failures_);
        return true;
    }
    return false;
}

std::optional<LidarOdometry::SeamRepair> LidarOdometry::trySeamRepair() {
    if (!cfg_.odom.seam_repair || !has_lidar_odom_cov_ ||
        !last_good_frame_ || !last_preprocessed_frame_) {
        return std::nullopt;
    }
    profile_scope("seam_repair");
    diag_.current.seam_repair = 1;  // attempted; upgraded to 2 on success

    // Targets built from the retained last-good frame in its own base frame. The
    // per-scan two-stage fallback already retried against the (older) anchor map
    // and failed; the last-good frame is spatially closer to the current scan.
    const auto fine_map = lidar_utils::buildGicpMap(
        *last_good_frame_, cfg_.odom.anchor_cell_size);
    const auto coarse_map = lidar_utils::buildGicpMap(
        *last_good_frame_, cfg_.odom.coarse_cell_size);

    // DR-extrapolated current pose expressed in the last-good frame. Its error is
    // the drift accumulated since the last success, matching the sigma_dr_gate_
    // window used by the Mahalanobis gate below.
    const Eigen::Isometry3d T_init =
        T_odom_last_good_.inverse() * last_lidar_odom_pose_;

    small_gicp::RegistrationSetting fine_setting;
    fine_setting.type = small_gicp::RegistrationSetting::VGICP;
    fine_setting.max_correspondence_distance = cfg_.odom.gicp_max_correspondence;
    fine_setting.max_iterations = cfg_.odom.max_iter;

    small_gicp::RegistrationSetting coarse_setting;
    coarse_setting.type = small_gicp::RegistrationSetting::VGICP;
    coarse_setting.max_correspondence_distance = cfg_.odom.coarse_corr_dist;
    coarse_setting.max_iterations = cfg_.odom.coarse_max_iter;

    const auto result = lidar_utils::registerCoarseToFine(
        coarse_map.get(), *fine_map, *last_preprocessed_frame_, T_init,
        coarse_setting, fine_setting,
        cfg_.slam.odom_min_inlier_percent, cfg_.slam.odom_min_inlier_percent);
    if (!result) {
        HB_INFO(logger_, "Seam repair registration failed; keeping DR seam edge.");
        return std::nullopt;
    }

    const OdomGateResult gate = evaluateOdomGate(*result, T_init, sigmaDrGate());
    if (!gate.passed) {
        HB_INFO(logger_, "Seam repair rejected by quality gate {} "
                "(inlier %: {:.1f}, cond: {:.1f}, mahal D^2: {:.1f}).",
                gate.gate_failed, result->inlier_percent, gate.condition, gate.mahal_d2);
        return std::nullopt;
    }

    SeamRepair repair;
    repair.T_odom_corrected = T_odom_last_good_ * result->T_target_source;
    if (!cfg_.general.mode_3d) {
        repair.T_odom_corrected = lidar_utils::flatten2d(repair.T_odom_corrected);
    }
    repair.cov_anchor = gate.cov_anchor;

    const Eigen::Isometry3d correction =
        last_lidar_odom_pose_.inverse() * repair.T_odom_corrected;
    repair.corr_t = correction.translation().norm();
    repair.corr_r = Eigen::AngleAxisd(correction.linear()).angle();

    diag_.current.seam_repair = 2;
    diag_.current.seam_corr_t = repair.corr_t;
    diag_.current.seam_corr_r = repair.corr_r;
    HB_INFO(logger_, "Seam repair recovered {:.3f} m, {:.3f} rad of failure-window "
            "drift (inlier %: {:.1f}).", repair.corr_t, repair.corr_r,
            result->inlier_percent);
    return repair;
}

void LidarOdometry::buildAnchorMap(const small_gicp::PointCloud& cloud_base,
                                   const Eigen::Isometry3d& T_place)
{
    profile_scope("anchor_downsample");
    auto downsampled = small_gicp::voxelgrid_sampling_tbb(
        cloud_base, cfg_.odom.anchor_voxel_size);

    // Place the frame within the anchor frame (Identity at reset; the current
    // anchor-relative pose for an in-place refresh). Covariances are estimated after
    // the transform, so they are correct in the anchor frame.
    if (!T_place.isApprox(Eigen::Isometry3d::Identity())) {
        for (auto& p : downsampled->points) {
            p.head<3>() = T_place.linear() * p.head<3>() + T_place.translation();
        }
    }

    profile_scope("anchor_preprocess");
    auto preprocessed = lidar_utils::preprocessCloud(
        *downsampled, cfg_.odom.anchor_knn, 0.0);

    profile_scope("anchor_build_map");
    anchor_gicp_map_ = lidar_utils::buildGicpMap(*preprocessed, cfg_.odom.anchor_cell_size);

    // Coarse anchor map (larger cell) for the two-stage odom fallback. Built from the
    // same preprocessed cloud, so the only added cost is the voxelmap build.
    if (cfg_.odom.two_stage_fallback) {
        anchor_coarse_gicp_map_ =
            lidar_utils::buildGicpMap(*preprocessed, cfg_.odom.coarse_cell_size);
    }

    HB_INFO(logger_, "Anchor map built.");
}

void LidarOdometry::refreshAnchorInPlace(const small_gicp::PointCloud::Ptr& cloud_base)
{
    profile_scope("anchor_refresh");
    // Rebuild the single-frame anchor from the current frame, placed at the robot's
    // current pose within the (unchanged) anchor frame so the next registration's
    // initial guess sits on the fresh frame. The anchor origin T_odom_anchor_, the
    // leaf map, and all DR / node bookkeeping are untouched, so the graph node keeps
    // accumulating across the refresh.
    const Eigen::Isometry3d T_anchor_base = T_odom_anchor_.inverse() * last_lidar_odom_pose_;
    buildAnchorMap(*cloud_base, T_anchor_base);

    anchor_refresh_pose_  = last_lidar_odom_pose_;
    consecutive_failures_ = 0;  // fresh target; do not carry stale failures
    anchor_age_           = 0;
    anchor_reason_        = static_cast<int>(AnchorReason::ROTATION);
}

small_gicp::PointCloud::Ptr LidarOdometry::resetAnchor(
    const rclcpp::Time& scan_stamp,
    const small_gicp::PointCloud::Ptr& cloud_base,
    AnchorReason reason,
    const SeamRepair* repair)
{
    // Track the new anchor's lifetime and cause for diagnostics.
    anchor_age_    = 0;
    anchor_reason_ = static_cast<int>(reason);

    // Move the anchor origin to the current best odom pose. last_lidar_odom_pose_ is
    // always current: GICP result on success, or best estimate (last GICP + DR delta)
    // on failure. These are worker-private, so no lock is needed here.
    T_odom_anchor_ = last_lidar_odom_pose_;

    // The corrected origin feeds only the next node's edge delta; the odom-frame
    // origin above is what keeps /lidar_odom continuous.
    T_odom_anchor_corrected_ = repair ? repair->T_odom_corrected : T_odom_anchor_;
    anchor_origin_repaired_  = repair != nullptr;

    // Re-express the dead-reckoning state into the new anchor frame (re-base the pose
    // buffer and T_anchor_dr_ through the scan-time DR pose and zero the covariances,
    // all under dr_mutex_).
    reexpressAnchorFrame(scan_stamp);

    T_anchor_dr_at_last_merge_ = Eigen::Isometry3d::Identity();
    T_anchor_dr_at_last_odom_  = Eigen::Isometry3d::Identity();
    last_lidar_odom_pose_      = T_odom_anchor_;
    anchor_refresh_pose_       = T_odom_anchor_;  // rotation tracker starts here

    has_lidar_odom_cov_         = false;
    last_lidar_odom_cov_anchor_ = Info6d::Zero();
    last_good_frame_.reset();  // belongs to the period that just ended
    current_leaf_map_           = lidar_utils::makeVoxelMap(
        cfg_.slam.map_voxel_size, cfg_.slam.frame_voxel_size * cfg_.slam.frame_voxel_size);
    anchor_gicp_map_.reset();
    anchor_coarse_gicp_map_.reset();
    consecutive_failures_ = 0;
    last_scan_registered_ = false;

    // The fresh leaf starts at the new anchor origin: the since-reset (min-distance)
    // reference and the leaf's non-smeared extent both begin here. The last-node
    // (max-distance) reference is only re-based when a node is actually created, so a
    // failure reset that creates no node does NOT reset it. STARTUP has no prior node,
    // so it seeds both references; makeNodeAndReset re-bases node_travel_ref_ after.
    reset_travel_ref_ = T_odom_anchor_;
    leaf_extent_pose_ = T_odom_anchor_;
    if (reason == AnchorReason::STARTUP) {
        node_travel_ref_ = T_odom_anchor_;
    }

    // Seed the leaf map with the first pre-voxelized frame for node accumulation.
    small_gicp::PointCloud::Ptr slam_frame;
    {
        profile_scope("slam_seed");
        slam_frame = small_gicp::voxelgrid_sampling_tbb(
            *cloud_base, cfg_.slam.frame_voxel_size);
        current_leaf_map_->insert(*slam_frame, Eigen::Isometry3d::Identity());
    }

    // Build odom anchor directly from the raw frame, independent of the leaf map.
    buildAnchorMap(*cloud_base);

    HB_INFO(logger_, "Odometry anchor reset at {:.3f}", T_odom_anchor_);
    return slam_frame;
}

std::optional<NodeCreateRequest> LidarOdometry::makeNodeAndReset(
    const rclcpp::Time& scan_stamp,
    const small_gicp::PointCloud::Ptr& cloud_base, bool failure_triggered,
    const SeamRepair* repair)
{
    if (!current_leaf_map_ || current_leaf_map_->flat_voxels.empty()) {
        HB_WARN(logger_, "Skipping node creation: leaf map is empty.");
        return std::nullopt;
    }

    NodeCreateRequest req;
    req.T_odom_anchor          = T_odom_anchor_;
    req.T_odom_anchor_for_edge = T_odom_anchor_corrected_;
    req.seam_repaired          = anchor_origin_repaired_;
    req.leaf_travel            = (reset_travel_ref_.inverse() * leaf_extent_pose_)
                                     .translation().head<2>().norm();

    // Covariance + provenance for this node's outgoing odometry edge. sigma_dr_ is
    // snapshotted before the resetAnchor() below zeroes it; the rest is worker-private.
    const Info6d sigma_dr_snapshot = sigmaDr();
    if (failure_triggered && has_lidar_odom_cov_) {
        if (repair) {
            // The outgoing edge delta ends at the repair-corrected origin: compose
            // the last-success covariance with the repair covariance rotated from
            // the last-good frame into this node's (anchor) frame.
            const Eigen::Matrix3d R =
                (T_odom_anchor_.inverse() * T_odom_last_good_).linear();
            Info6d J = Info6d::Zero();
            J.block<3, 3>(0, 0) = R;
            J.block<3, 3>(3, 3) = R;
            req.edge_cov = last_lidar_odom_cov_anchor_ +
                           J * repair->cov_anchor * J.transpose();
        } else {
            // No repair: the edge delta ends at the DR-extrapolated origin, so the
            // last-success covariance must widen by the DR uncertainty accumulated
            // over the failure window (sigma_dr_gate_ spans exactly that window).
            req.edge_cov = last_lidar_odom_cov_anchor_ + sigmaDrGate();
        }
        req.edge_from_gicp = true;
    } else {
        req.edge_cov       = has_lidar_odom_cov_ ? last_lidar_odom_cov_anchor_
                                                 : sigma_dr_snapshot;
        req.edge_from_gicp = has_lidar_odom_cov_;
    }
    req.leaf_map = std::move(current_leaf_map_);  // fresh one allocated in resetAnchor

    // Immediately rebuild the worker-private anchor so GICP resumes on the next scan,
    // then re-base the last-node travel reference. No graph lock involved.
    profile::push();
    profile_scope("anchor_reset");
    resetAnchor(scan_stamp, cloud_base,
                failure_triggered ? AnchorReason::FAILURE : AnchorReason::NODE,
                repair);
    node_travel_ref_ = T_odom_anchor_;
    profile::pop();
    profile::finalize();

    return req;
}

}  // namespace gicp_slam
