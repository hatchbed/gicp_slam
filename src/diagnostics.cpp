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

#include <gicp_slam/diagnostics.h>

#include <iomanip>
#include <ios>

#include <hatchbed_common/logging.h>

namespace gicp_slam {

bool DiagnosticsLog::isOpen() const {
    return csv_.is_open();
}

void DiagnosticsLog::openCsv(const std::string& path, const rclcpp::Logger& logger) {
    if (path.empty()) return;
    csv_.open(path, std::ios::out | std::ios::trunc);
    if (!csv_.is_open()) {
        HB_WARN(logger, "Could not open diagnostics CSV '{}'; per-scan diagnostics disabled.",
                path);
        return;
    }
    csv_ << "stamp,scan_dt_ms,drops,n_in,n_ds,t_gicp_ms,t_odom_ms,converged,iters,"
            "num_inliers,inlier_pct,cond,buf_lag_ms,lookup_miss,innov_t,innov_r,"
            "innov_x,innov_y,innov_yaw,dr_delta_t,dr_delta_r,mahal_d2,mahal_thr,passed,"
            "gate_failed,fallback,consec_fail,anchor_reset,anchor_age,anchor_reason,"
            "gt_valid,gt_dx,gt_dy,gt_dyaw,gt_dist,mo_x,mo_y,mo_yaw,init_state,"
            "prov_x,prov_y,prov_yaw,lc_rejected,"
            "reloc_cands,reloc_attempt,reloc_success,t_odom_cpu_ms,dr_wait_ms\n";
    csv_.flush();
    HB_INFO(logger, "Writing per-scan lidar-odometry diagnostics to {}", path);
}

void DiagnosticsLog::writeCsvRow(const rclcpp::Time& stamp, double scan_dt_ms,
                                  size_t drops, double t_odom_ms) {
    if (!csv_.is_open()) return;
    csv_ << std::fixed << std::setprecision(6) << stamp.seconds() << ','
         << std::setprecision(3) << scan_dt_ms << ',' << drops << ','
         << current.n_in << ',' << current.n_ds << ','
         << current.t_gicp_ms << ',' << t_odom_ms << ','
         << (current.converged ? 1 : 0) << ',' << current.iterations << ','
         << current.num_inliers << ',' << current.inlier_pct << ',' << current.condition << ','
         << current.buf_lag_ms << ',' << (current.lookup_miss ? 1 : 0) << ','
         << current.innov_t << ',' << current.innov_r << ','
         << current.innov_x << ',' << current.innov_y << ',' << current.innov_yaw << ','
         << current.dr_delta_t << ',' << current.dr_delta_r << ','
         << current.mahal_d2 << ',' << current.mahal_thr << ','
         << (current.passed ? 1 : 0) << ',' << current.gate_failed << ','
         << current.fallback << ',' << current.consec_fail << ','
         << (current.anchor_reset ? 1 : 0) << ','
         << current.anchor_age << ',' << current.anchor_reason << ','
         << (current.gt_valid ? 1 : 0) << ',' << current.gt_dx << ',' << current.gt_dy << ','
         << current.gt_dyaw << ',' << current.gt_dist << ','
         << current.mo_x << ',' << current.mo_y << ',' << current.mo_yaw << ','
         << current.init_state << ','
         << current.prov_x << ',' << current.prov_y << ',' << current.prov_yaw << ','
         << current.lc_rejected << ','
         << current.reloc_cands << ',' << current.reloc_attempt << ','
         << current.reloc_success << ','
         << current.t_odom_cpu_ms << ',' << current.dr_wait_ms << '\n';
    csv_.flush();
}

void DiagnosticsLog::reportIfDue(const rclcpp::Logger& logger,
                                  size_t twists_snap, double twist_gap_max_snap,
                                  size_t scan_drops_snap) {
    constexpr double kPeriod = 5.0;  // wall-clock reporting window [s]
    const auto now = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(now - window_start).count();
    if (elapsed < kPeriod) return;

    const double duty      = 100.0 * (busy_ns * 1e-9) / elapsed;
    const double cpu_duty  = 100.0 * (cpu_ns  * 1e-9) / elapsed;
    const double scan_hz   = scans / elapsed;
    const double twist_hz  = twists_snap / elapsed;
    const double lag_mean_ms =
        scans ? 1000.0 * lag_sum / static_cast<double>(scans) : 0.0;

    HB_DEBUG(logger,
        "Pipeline health [{:.1f}s]: scans {} ({:.1f} Hz, {} dropped), odom duty {:.0f}% "
        "(cpu {:.0f}%), graph-wait {:.0f}ms, dr-wait {:.0f}ms, buffer lag mean {:.0f}ms "
        "max {:.0f}ms, lookup misses {}, twists {} ({:.1f} Hz, max gap {:.0f}ms), "
        "odom failures {}, anchor resets {}",
        elapsed, scans, scan_hz, scan_drops_snap, duty, cpu_duty,
        graph_wait_ns * 1e-6, dr_wait_ns * 1e-6,
        lag_mean_ms, 1000.0 * lag_max,
        lookup_miss, twists_snap, twist_hz, 1000.0 * twist_gap_max_snap,
        odom_fail, anchor_reset);

    window_start  = now;
    busy_ns       = 0.0;
    cpu_ns        = 0.0;
    graph_wait_ns = 0.0;
    dr_wait_ns    = 0.0;
    scans         = 0;
    lag_sum       = 0.0;
    lag_max       = 0.0;
    lookup_miss   = 0;
    odom_fail     = 0;
    anchor_reset  = 0;
}

}  // namespace gicp_slam
