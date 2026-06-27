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

#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Geometry>
#include <rclcpp/logger.hpp>
#include <small_gicp/ann/gaussian_voxelmap.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <small_gicp/registration/registration_helper.hpp>

#include <gicp_slam/bev_image.h>
#include <gicp_slam/types.h>

namespace gicp_slam {

// Passive BEV-NCC + coarse/fine GICP candidate generation and corroboration
// engine, shared by the initial-localization and recovery-sweep code paths.
//
// This engine does NO ROS I/O, holds no graph reference, and takes no locks.
// All graph-derived data must be pre-snapshotted by the caller under the
// appropriate mutex before calling into the engine. The caller carries out all
// graph mutations, TF broadcasts, and publishing based on the returned results.
class BevRelocalizer {
public:
    struct Config {
        BevParams bev;
        int    top_m_gicp                   = 5;
        double lc_coarse_corr_dist          = 3.0;
        int    lc_coarse_max_iter           = 15;
        double lc_coarse_min_inlier_percent = 80.0;
        double gicp_max_correspondence      = 1.0;
        int    gicp_max_iterations          = 20;
        double min_inlier_percent           = 80.0;
        double lc_search_radius             = 10.0;
    };

    // Pre-snapshotted reference node for GICP (immutable after construction).
    struct RefNode {
        uint64_t id = 0;
        Eigen::Isometry3d pose;
        small_gicp::GaussianVoxelMap::Ptr gicp_map;
        small_gicp::GaussianVoxelMap::Ptr coarse_gicp_map;
    };

    // One GICP match that passed the inlier gate.
    struct Candidate {
        uint64_t          ref_id          = 0;
        double            inlier_percent  = 0.0;
        double            ncc_score       = 0.0;
        Eigen::Isometry3d T_ref_source;   // T_target_source from fine GICP
        Info6d            information     = Info6d::Zero();
    };

    // Output of generateCandidates().
    struct Result {
        BevMatchDebug          debug;             // caller passes to publishBevDebug
        std::vector<Candidate> candidates;        // passed GICP inlier gate only
        bool                   ncc_ambiguous = false;
    };

    // Vote totals from scoreHypothesis().
    struct OverlapScore {
        int supporters   = 1;  // seed self-vote included
        int contradictors = 0;
        int neutral      = 0;
    };

    explicit BevRelocalizer(const Config& cfg, rclcpp::Logger logger);

    // Build or reuse the aggregate BEV from a set of MapNodes.
    // Caches by {sorted node ids, pose_gen}; rebuilds when either changes.
    // Thread-unsafe: call only from the init/recovery thread.
    // For init: call once with loaded nodes (pose_gen = 0, static map never changes).
    // For recovery: call each sweep iteration with older live nodes + current graph gen.
    const BevImage& buildReferenceBev(
        const std::vector<const MapNode*>& nodes,
        uint64_t pose_gen,
        int num_threads = 1);

    // BEV-NCC + top-M GICP candidate generation. Caller holds no lock.
    //   ref_bev:          aggregate BEV of the reference node set.
    //   ref_nodes:        pre-snapshotted nodes to GICP against (gicp_map must be set).
    //   allowed_ref_ids:  if non-empty, accept a candidate only when its nearest ref
    //                     node ID is in this set (used by recovery for distant-ref filter).
    //   query_cloud:      preprocessed query point cloud in node-local frame.
    //   num_threads:      GICP thread count (cfg_.odom.num_threads_ for init, 1 for recovery).
    // Returns all candidates that pass the GICP inlier gate. Caller applies any
    // additional gates (e.g. loopClosureCorrectionOk for recovery).
    Result generateCandidates(
        const BevImage& ref_bev,
        const std::vector<RefNode>& ref_nodes,
        const std::unordered_set<uint64_t>& allowed_ref_ids,
        const small_gicp::PointCloud& query_cloud,
        int num_threads) const;

    // Score a hypothesis by checking how well neighboring live-node scans overlap
    // with the nearest loaded reference node under the proposed transform.
    // Returns supporters=1 (seed self-vote) + nodes that pass the overlap inlier gate,
    // contradictors = nodes that are within lc_search_radius but fail the gate,
    // and neutral = nodes that have no reference node within lc_search_radius.
    // seed_live_id is excluded from evaluation (the seed self-vote is already counted).
    OverlapScore scoreHypothesis(
        const Eigen::Isometry3d& T_map_live_sub,
        uint64_t seed_live_id,
        const std::vector<uint64_t>& live_ids,
        const std::unordered_map<uint64_t, Eigen::Isometry3d>& live_poses,
        const std::unordered_map<uint64_t, small_gicp::PointCloud::Ptr>& cloud_cache,
        const std::vector<RefNode>& ref_nodes) const;

    // Count corroborating cluster members for a candidate hypothesis.
    // Returns 1 (seed self-vote) + count of non-seed cluster members whose clouds
    // align with their nearest reference node under the proposed T_map_live_sub.
    // cluster: {pose_in_live_subgraph, extracted_cloud} for each non-seed member.
    int corroborate(
        const Eigen::Isometry3d& T_map_live_sub,
        const std::vector<RefNode>& ref_nodes,
        const std::vector<std::pair<Eigen::Isometry3d,
                                    const small_gicp::PointCloud*>>& cluster) const;

private:
    Config        cfg_;
    rclcpp::Logger logger_;

    // BEV cache used by buildReferenceBev().
    BevImage              cached_bev_;
    uint64_t              cached_gen_ = std::numeric_limits<uint64_t>::max();
    std::vector<uint64_t> cached_ids_;

    // Return a pointer to the nearest RefNode (with gicp_map) to map-frame (x, y).
    // Returns nullptr if ref_nodes is empty.
    const RefNode* nearestRef(
        const std::vector<RefNode>& ref_nodes, double x, double y) const;

    // Build VGICP coarse and fine RegistrationSettings from cfg_.
    void makeGicpSettings(
        int num_threads,
        small_gicp::RegistrationSetting& coarse,
        small_gicp::RegistrationSetting& fine) const;
};

}  // namespace gicp_slam
