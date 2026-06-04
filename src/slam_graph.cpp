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

#include <gicp_slam/slam_graph.h>

#include <algorithm>
#include <cmath>
#include <queue>
#include <unordered_set>
#include <vector>

#include <ceres/ceres.h>
#include <ceres/manifold.h>
#include <gicp_slam/ceres_factors.h>
#include <gicp_slam/lidar_utils.h>
#include <hatchbed_common/logging.h>

namespace gicp_slam {

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

SlamGraph::SlamGraph(double leaf_voxel_size, double gicp_voxel_size, bool mode_3d)
    : leaf_voxel_size_(leaf_voxel_size), gicp_voxel_size_(gicp_voxel_size), mode_3d_(mode_3d) {}

// ---------------------------------------------------------------------------
// Node management
// ---------------------------------------------------------------------------

void SlamGraph::removeNode(uint64_t id) {
    removeEdgesFor(id);
    removeAttemptsFor(id);
    nodes_.erase(id);

    // Remove from the temporary list if present
    temp_node_ids_.erase(
        std::remove(temp_node_ids_.begin(), temp_node_ids_.end(), id),
        temp_node_ids_.end());

    // Recalculate latest_id_ if we just deleted the latest node
    if (latest_id_ == id) {
        latest_id_ = 0;
        for (const auto& [nid, _] : nodes_) {
            if (nid > latest_id_) {
                latest_id_ = nid;
            }
        }
    }
}

uint64_t SlamGraph::addNode(
    const Pose6d& pose,
    VoxelMap::Ptr leaf_map,
    small_gicp::GaussianVoxelMap::Ptr gicp_map) {

    const uint64_t id = next_id_++;
    MapNode& node = nodes_[id];
    node.id = id;
    *node.pose = pose;

    // In 2D mode force z/rx/ry to zero so locked DOFs start at a
    // consistent value regardless of what the odometry reported.
    if (!mode_3d_) {
        (*node.pose)[kPoseIdxZ]  = 0.0;
        (*node.pose)[kPoseIdxRX] = 0.0;
        (*node.pose)[kPoseIdxRY] = 0.0;
    }

    node.is_static = false;
    node.leaf_map  = std::move(leaf_map);
    node.gicp_map  = std::move(gicp_map);
    latest_id_     = id;

    for (const auto& voxel : node.leaf_map->flat_voxels) {
        node.total_points += voxel->second.points.size();
    }

    if (localization_only_) {
        temp_node_ids_.push_back(id);
    }

    return id;
}

bool SlamGraph::hasNode(uint64_t id) const {
    return nodes_.count(id) > 0;
}

MapNode& SlamGraph::getNode(uint64_t id) {
    return nodes_.at(id);
}

const MapNode& SlamGraph::getNode(uint64_t id) const {
    return nodes_.at(id);
}

uint64_t SlamGraph::latestNodeId() const {
    return latest_id_;
}

void SlamGraph::insertLoadedNode(
    uint64_t id, const Pose6d& pose,
    VoxelMap::Ptr leaf_map,
    small_gicp::GaussianVoxelMap::Ptr gicp_map) {

    MapNode& node = nodes_[id];
    node.id       = id;
    *node.pose    = pose;
    node.is_static = true;
    node.is_loaded = true;
    node.leaf_map  = std::move(leaf_map);
    node.gicp_map  = std::move(gicp_map);

    if (id >= next_id_) {
        next_id_ = id + 1;
    }
    if (nodes_.size() == 1 || id > latest_id_) {
        latest_id_ = id;
    }
}

void SlamGraph::transformLiveNodes(const Eigen::Isometry3d& transform) {
    for (auto& [id, node] : nodes_) {
        if (!node.is_loaded) {
            Eigen::Isometry3d current_pose = lidar_utils::poseToIsometry(*node.pose);
            Eigen::Isometry3d new_pose = transform * current_pose;
            *node.pose = lidar_utils::isometryToPose(new_pose);

            if (!mode_3d_) {
                (*node.pose)[kPoseIdxZ]  = 0.0;
                (*node.pose)[kPoseIdxRX] = 0.0;
                (*node.pose)[kPoseIdxRY] = 0.0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Edge management
// ---------------------------------------------------------------------------

void SlamGraph::addOdometryEdge(
    uint64_t from, uint64_t to, const Pose6d& delta, const Info6d& information) {
    addEdge(EdgeType::ODOMETRY, from, to, delta, information);
}

void SlamGraph::addLoopClosureEdge(
    uint64_t from, uint64_t to, const Pose6d& delta, const Info6d& information) {

    auto from_it = nodes_.find(from);
    if (from_it == nodes_.end()) {
        HB_WARN("graph", "Failed to add loop closure {} -> {}:  Node {} not found.",
                from, to, from);
    }

    auto to_it = nodes_.find(to);
    if (to_it == nodes_.end()) {
        HB_WARN("graph", "Failed to add loop closure {} -> {}:  Node {} not found.",
                from, to, to);
    }

    addEdge(EdgeType::LOOP_CLOSURE, from, to, delta, information);

    // Update the connection state of the loaded map nodes since this edge bridges them.
    if (from_it->second.is_loaded != to_it->second.is_loaded) {
        loaded_graph_connected_ = true;
    }
}

void SlamGraph::addProvisionalEdge(
    uint64_t from, uint64_t to, const Pose6d& delta, const Info6d& information) {
    addEdge(EdgeType::PROVISIONAL, from, to, delta, information);
}

void SlamGraph::clearProvisionalEdges() {
    edges_.erase(
        std::remove_if(edges_.begin(), edges_.end(),
            [](const MapEdge& e) { return e.type == EdgeType::PROVISIONAL; }),
        edges_.end());
}

void SlamGraph::addEdge(
    EdgeType type, uint64_t from, uint64_t to,
    const Pose6d& delta, const Info6d& information) {

    MapEdge edge;
    edge.type = type;
    edge.from_id = from;
    edge.to_id = to;
    edge.delta = delta;
    edge.information = information;
    edges_.push_back(std::move(edge));
}


// ---------------------------------------------------------------------------
// Localization-only mode
// ---------------------------------------------------------------------------

void SlamGraph::lockMap() {
    for (auto& [id, node] : nodes_) {
        node.is_static = true;
    }
    temp_node_ids_.clear();
    HB_INFO("graph", "Locked {} static map nodes.", nodes_.size());
}

void SlamGraph::unlockLoadedNodes() {
    size_t count = 0;
    for (auto& [id, node] : nodes_) {
        if (node.is_loaded) {
            node.is_static = false;
            ++count;
        }
    }
    HB_INFO("graph", "Unlocked {} loaded nodes for joint optimization.", count);
}

bool SlamGraph::isStatic(uint64_t id) const {
    auto it = nodes_.find(id);
    return it != nodes_.end() && it->second.is_static;
}

// ---------------------------------------------------------------------------
// Temporary node sliding window
// ---------------------------------------------------------------------------

void SlamGraph::trimTempNodes(int max_temp, bool strict) {
    while (static_cast<int>(temp_node_ids_.size()) > max_temp) {
        const uint64_t candidate = temp_node_ids_.front();

        if (!strict && removalDisconnects(candidate)) {
            HB_DEBUG("graph", "Cannot evict temp node {}: would disconnect graph.", candidate);
            break;
        }

        removeEdgesFor(candidate);
        removeAttemptsFor(candidate);
        nodes_.erase(candidate);
        temp_node_ids_.pop_front();
        HB_DEBUG("graph", "Evicted temp node {}.", candidate);
    }
}

bool SlamGraph::removalDisconnects(uint64_t target_id) const {
    if (nodes_.size() <= 2) {
        return false;
    }

    // Build adjacency via real edges only, excluding the candidate node.
    // PROVISIONAL edges are not structural and must not block eviction.
    std::unordered_map<uint64_t, std::vector<uint64_t>> adj;
    for (const auto& edge : edges_) {
        if (edge.type == EdgeType::PROVISIONAL) continue;
        if (edge.from_id == target_id || edge.to_id == target_id) continue;
        adj[edge.from_id].push_back(edge.to_id);
        adj[edge.to_id].push_back(edge.from_id);
    }

    // Pick any surviving node as BFS start
    uint64_t start = 0;
    bool found = false;
    for (const auto& [id, _] : nodes_) {
        if (id != target_id) { start = id; found = true; break; }
    }
    if (!found) return false;

    std::unordered_set<uint64_t> visited;
    std::queue<uint64_t> q;
    q.push(start);
    visited.insert(start);
    while (!q.empty()) {
        uint64_t cur = q.front(); q.pop();
        auto it = adj.find(cur);
        if (it == adj.end()) continue;
        for (uint64_t nb : it->second) {
            if (!visited.count(nb)) { visited.insert(nb); q.push(nb); }
        }
    }

    for (const auto& [id, _] : nodes_) {
        if (id != target_id && !visited.count(id)) return true;
    }
    return false;
}

void SlamGraph::removeEdgesFor(uint64_t id) {
    edges_.erase(
        std::remove_if(edges_.begin(), edges_.end(),
            [id](const MapEdge& e) {
                return e.from_id == id || e.to_id == id;
            }),
        edges_.end());
}

void SlamGraph::removeAttemptsFor(uint64_t id) {
    lc_attempts_.erase(id);
    for (auto& [from_id, inner] : lc_attempts_) {
        inner.erase(id);
    }
}

// ---------------------------------------------------------------------------
// Optimization
// ---------------------------------------------------------------------------

void SlamGraph::optimize(int max_iterations) {
    if (nodes_.size() < 2 || edges_.empty()) {
        return;
    }

    ceres::Problem problem;

    // 2D mode: lock z/roll/pitch for all non-static nodes via SubsetManifold.
    // Static (map) nodes are held entirely constant regardless of SLAM mode.
    const std::vector<int> locked_dims(
        std::begin(k2dLockedDims), std::end(k2dLockedDims));

    // All edge constraints are relative. Any connected component that contains
    // no static node has gauge freedom and can slide/rotate freely.
    // BFS from all static nodes over all edges to find which nodes are reachable.
    // Excluding PROVISIONAL edges here ensures the live graph is recognized
    // as floating/disconnected pre-FOUND, allowing its oldest node to be pinned.
    std::unordered_map<uint64_t, std::vector<uint64_t>> adj;
    for (const auto& edge : edges_) {
        if (edge.type == EdgeType::PROVISIONAL) continue; // <-- EXCLUDE PROVISIONAL
        adj[edge.from_id].push_back(edge.to_id);
        adj[edge.to_id].push_back(edge.from_id);
    }

    std::unordered_set<uint64_t> anchored;
    {
        std::queue<uint64_t> q;
        for (const auto& [id, node] : nodes_) {
            if (node.is_static) { anchored.insert(id); q.push(id); }
        }
        while (!q.empty()) {
            const uint64_t cur = q.front(); q.pop();
            const auto it = adj.find(cur);
            if (it == adj.end()) continue;
            for (const uint64_t nb : it->second) {
                if (anchored.insert(nb).second) q.push(nb);
            }
        }
    }

    // For each connected component not reachable from a static node, fix its
    // oldest (min-ID) node to eliminate gauge freedom.
    std::unordered_set<uint64_t> pinned;
    {
        std::unordered_set<uint64_t> visited(anchored);
        for (const auto& [start_id, node] : nodes_) {
            if (visited.count(start_id)) continue;
            uint64_t oldest = start_id;
            std::queue<uint64_t> q;
            q.push(start_id);
            visited.insert(start_id);
            while (!q.empty()) {
                const uint64_t cur = q.front(); q.pop();
                if (cur < oldest) oldest = cur;
                const auto it = adj.find(cur);
                if (it == adj.end()) continue;
                for (const uint64_t nb : it->second) {
                    if (visited.insert(nb).second) q.push(nb);
                }
            }
            pinned.insert(oldest);
        }
    }

    for (auto& [id, node] : nodes_) {
        problem.AddParameterBlock(node.pose->data(), kPoseDim);

        if (node.is_static || pinned.count(id)) {
            problem.SetParameterBlockConstant(node.pose->data());
        } else if (!mode_3d_) {
            problem.SetManifold(
                node.pose->data(),
                new ceres::SubsetManifold(kPoseDim, locked_dims));
        }
    }

    // Add one residual block per edge
    for (const auto& edge : edges_) {
        if (edge.type == EdgeType::PROVISIONAL) continue;
        if (!hasNode(edge.from_id) || !hasNode(edge.to_id)) continue;

        ceres::CostFunction* cost = mode_3d_
            ? PoseGraphFactor3d::create(edge.delta, edge.information)
            : PoseGraphFactor2d::create(edge.delta, edge.information);

        // Odometry edges are fully trusted; loop closure edges
        // use a Huber loss to limit the influence of outliers.
        ceres::LossFunction* loss = nullptr;
        if (edge.type != EdgeType::ODOMETRY) {
            loss = new ceres::HuberLoss(1.0);
        }

        problem.AddResidualBlock(
            cost, loss,
            nodes_.at(edge.from_id).pose->data(),
            nodes_.at(edge.to_id).pose->data());
    }

    ceres::Solver::Options options;
    options.max_num_iterations = max_iterations;
    options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    options.minimizer_progress_to_stdout = false;

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    HB_DEBUG("graph", "Ceres: {}", summary.BriefReport().c_str());
}

// ---------------------------------------------------------------------------
// Save connectivity
// ---------------------------------------------------------------------------

std::unordered_set<uint64_t> SlamGraph::connectedNonProvisional() const {
    const std::unordered_set<uint64_t> temp_set(
        temp_node_ids_.begin(), temp_node_ids_.end());

    // Adjacency via real edges only.
    std::unordered_map<uint64_t, std::vector<uint64_t>> adj;
    for (const auto& edge : edges_) {
        if (edge.type == EdgeType::PROVISIONAL) continue;
        adj[edge.from_id].push_back(edge.to_id);
        adj[edge.to_id].push_back(edge.from_id);
    }

    std::unordered_set<uint64_t> visited;
    std::queue<uint64_t> q;

    for (const auto& [id, node] : nodes_) {
        if (node.is_loaded && !temp_set.count(id)) {
            visited.insert(id);
            q.push(id);
        }
    }

    // Fresh map with no prior loaded nodes: seed from all non-temp nodes so
    // the entire live graph is reachable instead of returning an empty set.
    if (visited.empty()) {
        for (const auto& [id, node] : nodes_) {
            if (!temp_set.count(id)) {
                visited.insert(id);
                q.push(id);
            }
        }
    }

    while (!q.empty()) {
        const uint64_t cur = q.front();
        q.pop();
        auto it = adj.find(cur);
        if (it == adj.end()) continue;
        for (const uint64_t nb : it->second) {
            if (!visited.count(nb) && !temp_set.count(nb)) {
                visited.insert(nb);
                q.push(nb);
            }
        }
    }

    return visited;
}

// ---------------------------------------------------------------------------
// Loop closure candidate search
// ---------------------------------------------------------------------------

std::vector<uint64_t> SlamGraph::findLoopClosureCandidates(
    uint64_t query_id, double xy_radius) const {

    const auto& query_node_it = nodes_.find(query_id);
    if (query_node_it == nodes_.end()) {
        HB_WARN("graph", "Failed to find loop closure candidates for {}:  Node not found",
                query_id);
        return {};
    }

    const double qx = (*query_node_it->second.pose)[kPoseIdxX];
    const double qy = (*query_node_it->second.pose)[kPoseIdxY];

    // Exclude nodes already bound by a registered scan-match edge; odometry-only
    // connections are not excluded because the odom edge may be a DR fallback and
    // is single-frame-to-single-frame, whereas LC compares aggregated node maps.
    std::unordered_set<uint64_t> adjacent;
    adjacent.insert(query_id);
    for (const auto& edge : edges_) {
        if (edge.type == EdgeType::ODOMETRY) continue;
        if (edge.from_id == query_id) adjacent.insert(edge.to_id);
        if (edge.to_id   == query_id) adjacent.insert(edge.from_id);
    }

    std::vector<uint64_t> candidates;
    for (const auto& [id, node] : nodes_) {
        if (id >= query_id) continue;  // only check strictly older nodes
        if (adjacent.count(id)) continue;

        // Skip checks between live and loaded nodes if the live nodes
        // haven't been anchored yet.
        if (!loaded_graph_connected_ && (query_node_it->second.is_loaded != node.is_loaded)) {
            continue;
        }

        const double dx = (*node.pose)[kPoseIdxX] - qx;
        const double dy = (*node.pose)[kPoseIdxY] - qy;
        if ((dx * dx + dy * dy) <= xy_radius * xy_radius) {
            candidates.push_back(id);
        }
    }
    return candidates;
}

// ---------------------------------------------------------------------------
// Loop closure attempt tracking
// ---------------------------------------------------------------------------

void SlamGraph::recordLoopClosureAttempt(
    uint64_t from_id, uint64_t to_id,
    const Eigen::Isometry3d& initial_T) {
    lc_attempts_[from_id][to_id].push_back(initial_T);
}

bool SlamGraph::wasAttempted(
    uint64_t from_id, uint64_t to_id,
    const Eigen::Isometry3d& initial_T,
    double trans_thresh, double rot_thresh) const {

    const auto outer = lc_attempts_.find(from_id);
    if (outer == lc_attempts_.end()) return false;

    const auto inner = outer->second.find(to_id);
    if (inner == outer->second.end()) return false;

    for (const Eigen::Isometry3d& prev_T : inner->second) {
        const double dt = (initial_T.translation() - prev_T.translation()).norm();
        if (dt >= trans_thresh) continue;

        const Eigen::AngleAxisd aa(
            (initial_T.rotation().transpose() * prev_T.rotation()).eval());
        if (std::abs(aa.angle()) < rot_thresh) {
            return true;
        }
    }
    return false;
}

void SlamGraph::evaluateScanContextPerformance(double eval_radius, int n_sectors,
                                               double reject_threshold)
{
    std::vector<uint64_t> loaded_ids;
    for (const auto& [id, node] : nodes_) {
        if (node.is_loaded && node.sc_descriptor) {
            loaded_ids.push_back(id);
        }
    }

    if (loaded_ids.size() < 2) {
        HB_WARN("graph", "[sc_eval] Not enough loaded nodes with descriptors to evaluate.");
        return;
    }

    HB_INFO("graph", "[sc_eval] Starting Scan Context self-calibration over {} loaded nodes...", loaded_ids.size());

    double total_yaw_error_deg = 0.0;
    int valid_comparison_count = 0;
    int alias_warning_count = 0;

    struct EvalRecord {
        double physical_dist;
        float sc_distance;
        double yaw_error_deg;
    };
    std::vector<EvalRecord> records;

    // Compare all pairs of loaded nodes
    for (size_t i = 0; i < loaded_ids.size(); ++i) {
        uint64_t id_i = loaded_ids[i];
        const auto& node_i = nodes_.at(id_i);

        Eigen::Isometry3d T_map_i = lidar_utils::poseToIsometry(*node_i.pose);
        const auto& desc_i = *node_i.sc_descriptor;

        for (size_t j = i + 1; j < loaded_ids.size(); ++j) {
            uint64_t id_j = loaded_ids[j];
            const auto& node_j = nodes_.at(id_j);

            Eigen::Isometry3d T_map_j = lidar_utils::poseToIsometry(*node_j.pose);
            const auto& desc_j = *node_j.sc_descriptor;

            // Calculate actual physical displacement
            Eigen::Isometry3d T_i_j = T_map_i.inverse() * T_map_j;
            double physical_dist = T_i_j.translation().head<2>().norm();

            // Evaluate descriptor distance and best yaw shift
            auto [sc_distance, shift] = descriptorDistance(desc_i, desc_j);

            // Compute ground truth yaw angle from rotation matrix
            double yaw_gt = std::atan2(T_i_j.linear()(1, 0), T_i_j.linear()(0, 0));
            if (yaw_gt < 0) yaw_gt += 2.0 * M_PI;

            // Compute Scan Context implied yaw angle from column shift
            double yaw_sc = static_cast<double>(shift) / n_sectors * 2.0 * M_PI;

            // Calculate angular error, normalized to [-pi, pi]
            double yaw_diff = yaw_gt - yaw_sc;
            double yaw_error = std::atan2(std::sin(yaw_diff), std::cos(yaw_diff));
            double yaw_error_deg = std::abs(yaw_error) * 180.0 / M_PI;

            // 1. Analyze close neighbors (within evaluation radius)
            if (physical_dist <= eval_radius) {
                records.push_back({physical_dist, sc_distance, yaw_error_deg});
                total_yaw_error_deg += yaw_error_deg;
                valid_comparison_count++;
            }

            // 2. Analyze distant nodes for Geometric Aliasing (Symmetry warning)
            if (physical_dist > 15.0 && sc_distance < reject_threshold) {
                alias_warning_count++;
                HB_WARN("graph", "[sc_eval] Environmental Symmetry Warning: "
                              "Node {} and Node {} are physically {:.1f}m apart "
                              "but share a highly similar Scan Context (distance: {:.3f}).",
                        id_i, id_j, physical_dist, sc_distance);
            }
        }
    }

    // Report aggregate stats
    if (valid_comparison_count > 0) {
        double avg_yaw_error = total_yaw_error_deg / valid_comparison_count;

        // Find best SC threshold by looking at neighbors within 3.0m
        double max_neighbor_sc_dist = 0.0;
        int neighbor_count = 0;
        for (const auto& rec : records) {
            if (rec.physical_dist <= 3.0) {
                max_neighbor_sc_dist = std::max<double>(max_neighbor_sc_dist, rec.sc_distance);
                neighbor_count++;
            }
        }

        HB_INFO("graph", "[sc_eval] Evaluation Complete.");
        HB_INFO("graph", "  - Avg Yaw Estimation Error: {:.2f} degrees (Sector Resolution: {:.2f} degrees)",
                avg_yaw_error, 360.0 / n_sectors);
        HB_INFO("graph", "  - Tested Neighbors (within {:.1f}m): {}", eval_radius, valid_comparison_count);
        if (neighbor_count > 0) {
            HB_INFO("graph", "  - Maximum SC distance for true neighbors (within 3.0m): {:.3f}", max_neighbor_sc_dist);
            HB_INFO("graph", "  - Suggested 'init_sc_reject_threshold': {:.3f}", std::min(0.60, max_neighbor_sc_dist + 0.10));
        }
        HB_INFO("graph", "  - Symmetric Alias Hotspots Detected: {}", alias_warning_count);
    } else {
        HB_INFO("graph", "[sc_eval] No neighboring node pairs found within {:.1f}m to evaluate.", eval_radius);
    }
}

}  // namespace gicp_slam
