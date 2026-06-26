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

#include <chrono>
#include <cstddef>
#include <fstream>
#include <string>

#include <rclcpp/logger.hpp>
#include <rclcpp/time.hpp>

namespace gicp_slam {

// Owns the per-scan odometry diagnostics CSV and the pipeline-health
// instrumentation window. The node holds one instance, fills current and the
// instr_* fields inline, then calls writeCsvRow() and reportIfDue().
class DiagnosticsLog {
public:
    // Per-scan odometry diagnostics. Reset to defaults before each scan.
    struct OdomDiag {
        bool   converged     = false;
        size_t iterations    = 0;
        size_t num_inliers   = 0;
        double inlier_pct    = 0.0;
        double condition     = 0.0;    // GICP Hessian condition number
        double buf_lag_ms    = 0.0;    // scan stamp behind newest integrated twist
        bool   lookup_miss   = false;  // scan stamp not covered by the pose buffer
        double innov_t       = 0.0;    // |GICP - initial guess| translation [m]
        double innov_r       = 0.0;    // |GICP - initial guess| rotation [rad]
        double innov_x       = 0.0;    // signed innovation x in base frame [m]
        double innov_y       = 0.0;    // signed innovation y in base frame [m]
        double innov_yaw     = 0.0;    // signed innovation yaw [rad]
        bool   gt_valid      = false;  // ground-truth pose available at this scan
        double gt_dx         = 0.0;    // lidar-odom drift vs truth, x [m]
        double gt_dy         = 0.0;    // lidar-odom drift vs truth, y [m]
        double gt_dyaw       = 0.0;    // lidar-odom drift vs truth, yaw [rad]
        double gt_dist       = 0.0;    // lidar-odom drift vs truth, |xy| [m]
        double mo_x          = 0.0;    // map->odom correction translation x [m]
        double mo_y          = 0.0;    // map->odom correction translation y [m]
        double mo_yaw        = 0.0;    // map->odom correction yaw [rad]
        int    init_state    = 0;      // localization init state (NONE..FOUND)
        double prov_x        = 0.0;    // provisional offset translation x [m] (PARTIAL)
        double prov_y        = 0.0;    // provisional offset translation y [m] (PARTIAL)
        double prov_yaw      = 0.0;    // provisional offset yaw [rad] (PARTIAL)
        double dr_delta_t    = 0.0;    // DR translation since last GICP guess [m]
        double dr_delta_r    = 0.0;    // DR rotation since last GICP guess [rad]
        double mahal_d2      = -1.0;   // Mahalanobis D^2 vs DR; -1 if not evaluated
        double mahal_thr     = 0.0;
        bool   passed        = false;
        int    gate_failed   = 0;      // 0 none, 1 converge, 2 inlier, 3 cond, 4 mahal
        int    fallback      = 0;      // 0 not used, 1 used+failed, 2 used+rescued
        int    consec_fail   = 0;
        bool   anchor_reset  = false;  // this scan triggered a failure-reset
        size_t anchor_age    = 0;      // successful regs vs current anchor before this scan
        int    anchor_reason = 0;      // why current anchor was built: 0 startup, 1 node, 2 failure
        size_t n_in          = 0;      // input points (base frame, pre-downsample)
        size_t n_ds          = 0;      // points after frame voxel downsample
        double t_gicp_ms     = 0.0;    // GICP registration time (wall)
        double t_odom_cpu_ms = 0.0;    // worker thread-CPU time inside processLidarOdometry
        double dr_wait_ms    = 0.0;    // worker wait to acquire dr_mutex_ this scan
        uint64_t lc_rejected   = 0;    // cumulative loop closures blocked by consistency gate
        int      reloc_cands   = 0;    // warranted map re-lock candidates at last sweep pass
        uint64_t reloc_attempt = 0;    // cumulative BEV re-lock attempts
        uint64_t reloc_success = 0;    // cumulative successful re-lock re-anchors
    };

    // Per-scan diagnostics; reset and filled by the node each scan.
    OdomDiag current;

    // Delta state for per-scan CSV rows.
    double last_scan_stamp = 0.0;  // previous logged scan stamp [s]
    size_t last_drops      = 0;    // scan_drops_total at previous row

    // Instrumentation counters accumulated over a wall-clock window.
    // Worker-thread-local fields need no lock; scan_drops/twists/twist_gap_max
    // are written by their respective callbacks under odom_mutex_/dr_mutex_.
    std::chrono::steady_clock::time_point window_start{};
    double busy_ns       = 0.0;
    double cpu_ns        = 0.0;
    double graph_wait_ns = 0.0;
    double dr_wait_ns    = 0.0;
    size_t scans         = 0;
    double lag_sum       = 0.0;
    double lag_max       = 0.0;
    size_t lookup_miss   = 0;
    size_t odom_fail     = 0;
    size_t anchor_reset  = 0;
    size_t scan_drops    = 0;        // cross-thread: written by onPointCloud
    size_t scan_drops_total = 0;     // monotonic total for per-scan delta
    size_t twists        = 0;        // cross-thread: written by onTwist
    double twist_gap_max = 0.0;      // cross-thread: written by onTwist

    // Returns true if the diagnostics CSV is open and rows should be written.
    bool isOpen() const;

    // Open the CSV and write the column-header row.
    // No-op if path is empty. Logs a warning on failure.
    void openCsv(const std::string& path, const rclcpp::Logger& logger);

    // Append one row from current plus timing/count fields; no-op when closed.
    void writeCsvRow(const rclcpp::Time& stamp, double scan_dt_ms, size_t drops,
                     double t_odom_ms);

    // Emit a pipeline-health log line if the instrumentation window has elapsed,
    // then reset the window. The caller must snapshot and pass the three
    // cross-thread counters under their respective locks before calling this.
    void reportIfDue(const rclcpp::Logger& logger,
                     size_t twists_snap, double twist_gap_max_snap,
                     size_t scan_drops_snap);

private:
    std::ofstream csv_;
};

}  // namespace gicp_slam
