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
    ++graph_version_;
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

    ++graph_version_;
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
    ++pose_generation_;
    ++graph_version_;
}

void SlamGraph::transformNodes(const std::vector<uint64_t>& ids,
                               const Eigen::Isometry3d& transform) {
    for (uint64_t id : ids) {
        auto it = nodes_.find(id);
        if (it == nodes_.end()) continue;
        MapNode& node = it->second;
        if (node.is_loaded || node.is_static) continue;

        Eigen::Isometry3d current_pose = lidar_utils::poseToIsometry(*node.pose);
        Eigen::Isometry3d new_pose = transform * current_pose;
        *node.pose = lidar_utils::isometryToPose(new_pose);

        if (!mode_3d_) {
            (*node.pose)[kPoseIdxZ]  = 0.0;
            (*node.pose)[kPoseIdxRX] = 0.0;
            (*node.pose)[kPoseIdxRY] = 0.0;
        }
    }
    ++pose_generation_;
    ++graph_version_;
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
        return;
    }

    auto to_it = nodes_.find(to);
    if (to_it == nodes_.end()) {
        HB_WARN("graph", "Failed to add loop closure {} -> {}:  Node {} not found.",
                from, to, to);
        return;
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
    ++graph_version_;
}

void SlamGraph::setProvisionalEdge(
    uint64_t from, uint64_t to, const Pose6d& delta, const Info6d& information) {
    clearProvisionalEdges();
    addProvisionalEdge(from, to, delta, information);
}

void SlamGraph::anchorToMap(
    const Eigen::Isometry3d& T_map_live,
    uint64_t live_id, uint64_t map_id,
    const Pose6d& delta, const Info6d& information) {
    transformLiveNodes(T_map_live);
    clearProvisionalEdges();
    addLoopClosureEdge(live_id, map_id, delta, information);
    if (!localization_only_) unlockLoadedNodes();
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
    ++graph_version_;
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
        if (edge.type == EdgeType::PROVISIONAL) continue;  // <-- EXCLUDE PROVISIONAL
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
    options.num_threads = 1;  // 2D sparse graph; threaded eval has negative ROI and
                              // the "all cores" default causes CPU oversubscription.

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    HB_DEBUG("graph", "Ceres: {}", summary.BriefReport().c_str());

    // Node poses changed; invalidate any cached pose-derived state (e.g. the
    // recovery sweep's cached reference BEV map).
    ++pose_generation_;
    ++graph_version_;
}

// ---------------------------------------------------------------------------
// Save connectivity
// ---------------------------------------------------------------------------

std::unordered_set<uint64_t> SlamGraph::saveableNodes() const {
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

    // No loaded nodes means this is a fresh map with no prior save.
    // There is no connectivity anchor to BFS from, so include all non-temp
    // nodes directly. In practice these are always connected via odometry
    // and LC edges, but correctness does not depend on that.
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

int SlamGraph::graphDistance(uint64_t a, uint64_t b, int max_hops,
                             EdgeSet edge_set) const {
    if (a == b) return 0;
    if (!hasNode(a) || !hasNode(b)) return max_hops + 1;

    // Build adjacency over the requested edge set. PROVISIONAL edges are never
    // traversed; ODOMETRY_ONLY additionally excludes loop-closure edges.
    std::unordered_map<uint64_t, std::vector<uint64_t>> adj;
    for (const auto& edge : edges_) {
        if (edge.type == EdgeType::PROVISIONAL) continue;
        if (edge_set == EdgeSet::ODOMETRY_ONLY && edge.type != EdgeType::ODOMETRY) {
            continue;
        }
        adj[edge.from_id].push_back(edge.to_id);
        adj[edge.to_id].push_back(edge.from_id);
    }

    std::unordered_map<uint64_t, int> depth;
    std::queue<uint64_t> q;
    depth[a] = 0;
    q.push(a);
    while (!q.empty()) {
        const uint64_t cur = q.front(); q.pop();
        const int d = depth[cur];
        if (d >= max_hops) continue;  // do not expand past the bound
        const auto it = adj.find(cur);
        if (it == adj.end()) continue;
        for (const uint64_t nb : it->second) {
            if (depth.count(nb)) continue;
            if (nb == b) return d + 1;
            depth[nb] = d + 1;
            q.push(nb);
        }
    }
    return max_hops + 1;  // not reachable within max_hops
}

std::unordered_map<uint64_t, int> SlamGraph::graphDistancesFrom(
    uint64_t src, int max_hops, EdgeSet edge_set) const {
    std::unordered_map<uint64_t, int> depth;
    if (!hasNode(src)) return depth;

    std::unordered_map<uint64_t, std::vector<uint64_t>> adj;
    for (const auto& edge : edges_) {
        if (edge.type == EdgeType::PROVISIONAL) continue;
        if (edge_set == EdgeSet::ODOMETRY_ONLY && edge.type != EdgeType::ODOMETRY) {
            continue;
        }
        adj[edge.from_id].push_back(edge.to_id);
        adj[edge.to_id].push_back(edge.from_id);
    }

    std::queue<uint64_t> q;
    depth[src] = 0;
    q.push(src);
    while (!q.empty()) {
        const uint64_t cur = q.front(); q.pop();
        const int d = depth[cur];
        if (d >= max_hops) continue;
        const auto it = adj.find(cur);
        if (it == adj.end()) continue;
        for (const uint64_t nb : it->second) {
            if (depth.count(nb)) continue;
            depth[nb] = d + 1;
            q.push(nb);
        }
    }
    return depth;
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

void SlamGraph::clearLoopClosureAttempts(const std::vector<uint64_t>& ids) {
    for (uint64_t id : ids) {
        lc_attempts_.erase(id);
    }
    for (auto& [from_id, inner] : lc_attempts_) {
        for (uint64_t id : ids) {
            inner.erase(id);
        }
    }
}

// ---------------------------------------------------------------------------
// BEV re-lock attempt tracking
// ---------------------------------------------------------------------------

void SlamGraph::recordBevAttempt(uint64_t query_id,
                                 const std::vector<uint64_t>& ref_ids) {
    auto& inner = bev_attempts_[query_id];
    for (uint64_t ref_id : ref_ids) {
        const auto it = nodes_.find(ref_id);
        if (it == nodes_.end()) continue;
        inner[ref_id] = lidar_utils::poseToIsometry(*it->second.pose);
    }
}

bool SlamGraph::bevAttemptAllowed(uint64_t query_id,
                                  const std::vector<uint64_t>& ref_ids,
                                  double trans_thresh, double rot_thresh) const {
    const auto outer = bev_attempts_.find(query_id);
    if (outer == bev_attempts_.end()) {
        return !ref_ids.empty();  // never attempted -> any reference is new
    }

    for (uint64_t ref_id : ref_ids) {
        const auto rec = outer->second.find(ref_id);
        if (rec == outer->second.end()) {
            return true;  // a reference not yet tried against this query
        }
        const auto node_it = nodes_.find(ref_id);
        if (node_it == nodes_.end()) continue;

        const Eigen::Isometry3d cur = lidar_utils::poseToIsometry(*node_it->second.pose);
        const double dt = (cur.translation() - rec->second.translation()).norm();
        if (dt >= trans_thresh) return true;  // reference moved -> retry warranted

        const Eigen::AngleAxisd aa(
            (cur.rotation().transpose() * rec->second.rotation()).eval());
        if (std::abs(aa.angle()) >= rot_thresh) return true;
    }
    return false;
}

void SlamGraph::clearBevAttempts(const std::vector<uint64_t>& ids) {
    for (uint64_t id : ids) {
        bev_attempts_.erase(id);
    }
    for (auto& [query_id, inner] : bev_attempts_) {
        for (uint64_t id : ids) {
            inner.erase(id);
        }
    }
}

}  // namespace gicp_slam
