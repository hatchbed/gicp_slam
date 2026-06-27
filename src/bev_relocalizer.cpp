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

#include <gicp_slam/bev_relocalizer.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

#include <Eigen/Geometry>
#include <hatchbed_common/logging.h>

#include <gicp_slam/lidar_utils.h>

namespace gicp_slam {

BevRelocalizer::BevRelocalizer(const Config& cfg, rclcpp::Logger logger)
    : cfg_(cfg), logger_(logger) {}

const BevImage& BevRelocalizer::buildReferenceBev(
    const std::vector<const MapNode*>& nodes,
    uint64_t pose_gen,
    int num_threads) {
    std::vector<uint64_t> ids;
    ids.reserve(nodes.size());
    for (const auto* n : nodes) ids.push_back(n->id);
    std::sort(ids.begin(), ids.end());

    if (pose_gen == cached_gen_ && ids == cached_ids_ && !cached_bev_.image.empty()) {
        return cached_bev_;
    }
    cached_bev_  = buildAggregateBevImage(nodes, cfg_.bev, num_threads);
    cached_gen_  = pose_gen;
    cached_ids_  = std::move(ids);
    return cached_bev_;
}

BevRelocalizer::Result BevRelocalizer::generateCandidates(
    const BevImage& ref_bev,
    const std::vector<RefNode>& ref_nodes,
    const std::unordered_set<uint64_t>& allowed_ref_ids,
    const small_gicp::PointCloud& query_cloud,
    int num_threads) const {
    Result out;

    if (ref_bev.image.empty() || ref_nodes.empty()) {
        return out;
    }

    cv::Mat query_bev = buildQueryBevImage(query_cloud, cfg_.bev);
    out.debug = matchBevTemplatesDebug(ref_bev, query_bev, cfg_.bev);
    const auto& matches = out.debug.matches;

    small_gicp::RegistrationSetting coarse_setting, fine_setting;
    makeGicpSettings(num_threads, coarse_setting, fine_setting);

    const size_t top_m = std::min<size_t>(
        static_cast<size_t>(cfg_.top_m_gicp), matches.size());

    for (size_t i = 0; i < top_m; ++i) {
        const auto& match = matches[i];
        const RefNode* ref = nearestRef(
            ref_nodes, static_cast<double>(match.x), static_cast<double>(match.y));
        if (!ref || !ref->gicp_map) continue;
        if (!allowed_ref_ids.empty() && !allowed_ref_ids.count(ref->id)) continue;

        const double z_ref = ref->pose.translation().z();
        Eigen::Isometry3d T_map_live = Eigen::Isometry3d::Identity();
        T_map_live.translation() = Eigen::Vector3d(
            static_cast<double>(match.x), static_cast<double>(match.y), z_ref);
        T_map_live.linear() = Eigen::AngleAxisd(
            static_cast<double>(match.theta),
            Eigen::Vector3d::UnitZ()).toRotationMatrix();
        const Eigen::Isometry3d T_init = ref->pose.inverse() * T_map_live;

        auto result = lidar_utils::registerCoarseToFine(
            ref->coarse_gicp_map.get(), *ref->gicp_map, query_cloud, T_init,
            coarse_setting, fine_setting,
            cfg_.lc_coarse_min_inlier_percent,
            cfg_.min_inlier_percent);
        if (!result) continue;

        Candidate c;
        c.ref_id         = ref->id;
        c.inlier_percent = result->inlier_percent;
        c.ncc_score      = static_cast<double>(match.score);
        c.T_ref_source   = result->T_target_source;
        c.information    = result->information;
        out.candidates.push_back(c);
    }

    return out;
}

BevRelocalizer::OverlapScore BevRelocalizer::scoreHypothesis(
    const Eigen::Isometry3d& T_map_live_sub,
    uint64_t seed_live_id,
    const std::vector<uint64_t>& live_ids,
    const std::unordered_map<uint64_t, Eigen::Isometry3d>& live_poses,
    const std::unordered_map<uint64_t, small_gicp::PointCloud::Ptr>& cloud_cache,
    const std::vector<RefNode>& ref_nodes) const {
    OverlapScore out;  // supporters=1 (seed self-vote), contradictors=0, neutral=0

    for (uint64_t k_id : live_ids) {
        if (k_id == seed_live_id) continue;
        const auto cache_it = cloud_cache.find(k_id);
        if (cache_it == cloud_cache.end() || !cache_it->second) continue;
        const small_gicp::PointCloud& cloud_k = *cache_it->second;

        const auto pose_it = live_poses.find(k_id);
        if (pose_it == live_poses.end()) continue;
        const Eigen::Isometry3d T_map_live_k = T_map_live_sub * pose_it->second;

        const RefNode* ref = nearestRef(
            ref_nodes, T_map_live_k.translation().x(), T_map_live_k.translation().y());
        const double dist = ref ?
            (ref->pose.translation().head<2>() -
             T_map_live_k.translation().head<2>()).norm() :
            std::numeric_limits<double>::max();

        if (ref && dist <= cfg_.lc_search_radius && ref->gicp_map) {
            const Eigen::Isometry3d T_m_k = ref->pose.inverse() * T_map_live_k;
            const size_t overlap_inliers = lidar_utils::countOverlapInliers(
                cloud_k, T_m_k, *ref->gicp_map, cfg_.gicp_max_correspondence);
            const double overlap_inlier_percent =
                100.0 * static_cast<double>(overlap_inliers) /
                static_cast<double>(cloud_k.size());
            const bool is_support = overlap_inlier_percent >= cfg_.min_inlier_percent;
            if (is_support) {
                out.supporters++;
            } else {
                out.contradictors++;
            }
            HB_DEBUG(logger_, "    rescore node {}: map {} dist {:.2f}m "
                     "overlap {:.1f}% [thresh {:.1f}%] -> {}",
                     k_id, ref->id, dist, overlap_inlier_percent,
                     cfg_.min_inlier_percent, is_support ? "SUPPORT" : "CONTRADICT");
        } else {
            out.neutral++;
            HB_DEBUG(logger_, "    rescore node {}: no map node within "
                     "{:.1f}m (nearest {:.2f}m) -> neutral",
                     k_id, cfg_.lc_search_radius, dist);
        }
    }

    return out;
}

int BevRelocalizer::corroborate(
    const Eigen::Isometry3d& T_map_live_sub,
    const std::vector<RefNode>& ref_nodes,
    const std::vector<std::pair<Eigen::Isometry3d,
                                const small_gicp::PointCloud*>>& cluster) const {
    int supporters = 1;  // seed self-vote

    if (ref_nodes.empty()) return supporters;

    small_gicp::RegistrationSetting coarse_setting, fine_setting;
    makeGicpSettings(/*num_threads=*/1, coarse_setting, fine_setting);

    for (const auto& [member_pose, cloud] : cluster) {
        if (!cloud) continue;
        const Eigen::Isometry3d pred = T_map_live_sub * member_pose;
        const RefNode* ref = nearestRef(
            ref_nodes, pred.translation().x(), pred.translation().y());
        if (!ref || !ref->gicp_map) continue;

        const Eigen::Isometry3d c_init = ref->pose.inverse() * pred;
        Eigen::Isometry3d c_fine_init = c_init;
        if (ref->coarse_gicp_map) {
            auto coarse = lidar_utils::registerClouds(
                *ref->coarse_gicp_map, *cloud, c_init, coarse_setting,
                cfg_.lc_coarse_min_inlier_percent);
            if (!coarse) continue;
            c_fine_init = coarse->T_target_source;
        }
        auto fine = lidar_utils::registerClouds(
            *ref->gicp_map, *cloud, c_fine_init, fine_setting,
            cfg_.min_inlier_percent);
        if (fine) ++supporters;
    }

    return supporters;
}

const BevRelocalizer::RefNode* BevRelocalizer::nearestRef(
    const std::vector<RefNode>& ref_nodes, double x, double y) const {
    const RefNode* best = nullptr;
    double best_d = std::numeric_limits<double>::max();
    for (const auto& r : ref_nodes) {
        const double d = std::hypot(r.pose.translation().x() - x,
                                    r.pose.translation().y() - y);
        if (d < best_d) { best_d = d; best = &r; }
    }
    return best;
}

void BevRelocalizer::makeGicpSettings(
    int num_threads,
    small_gicp::RegistrationSetting& coarse,
    small_gicp::RegistrationSetting& fine) const {
    coarse.type = small_gicp::RegistrationSetting::VGICP;
    coarse.max_correspondence_distance = cfg_.lc_coarse_corr_dist;
    coarse.max_iterations              = cfg_.lc_coarse_max_iter;
    coarse.num_threads                 = num_threads;

    fine.type = small_gicp::RegistrationSetting::VGICP;
    fine.max_correspondence_distance = cfg_.gicp_max_correspondence;
    fine.max_iterations              = cfg_.gicp_max_iterations;
    fine.num_threads                 = num_threads;
}

}  // namespace gicp_slam
