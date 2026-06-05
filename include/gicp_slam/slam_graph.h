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

#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include <gicp_slam/types.h>

namespace gicp_slam {

// Pose graph manager and Ceres optimizer.
//
// All nodes use a full 6-DOF pose [x, y, z, roll, pitch, yaw] regardless of
// mode. In 2D mode, optimize() applies a SubsetManifold to each non-static node
// that locks z (2), roll (3), and pitch (4) constant throughout the solve.
class SlamGraph {
public:
    using Ptr = std::shared_ptr<SlamGraph>;
    using ConstPtr = std::shared_ptr<const SlamGraph>;

    explicit SlamGraph(double leaf_voxel_size = 0.1, double gicp_voxel_size = 0.3,
                       bool mode_3d = false);

    // -------------------------------------------------------------------------
    // Node management
    // -------------------------------------------------------------------------

    void removeNode(uint64_t id);

    // Add a node with its two local map structures (both in node-local frame).
    // In 2D mode, z/roll/pitch in pose are forced to zero before storing.
    uint64_t addNode(
        const Pose6d& pose,
        VoxelMap::Ptr leaf_map,
        small_gicp::GaussianVoxelMap::Ptr gicp_map);

    bool hasNode(uint64_t id) const;
    MapNode& getNode(uint64_t id);
    const MapNode& getNode(uint64_t id) const;
    uint64_t latestNodeId() const;

    // Insert a pre-built static node at a specific ID. Used by loadFromFile
    // to restore a saved map without re-assigning IDs.
    void insertLoadedNode(
        uint64_t id, const Pose6d& pose,
        VoxelMap::Ptr leaf_map,
        small_gicp::GaussianVoxelMap::Ptr gicp_map);

    const std::unordered_map<uint64_t, MapNode>& nodes() const { return nodes_; }
    const std::vector<MapEdge>& edges() const { return edges_; }

    void transformLiveNodes(const Eigen::Isometry3d& transform);

    // -------------------------------------------------------------------------
    // Edge management
    // -------------------------------------------------------------------------

    // All edge methods accept a full 6-DOF delta and 6x6 information matrix.
    // In 2D mode the cost function internally uses only the x/y/yaw sub-block.
    void addOdometryEdge(
        uint64_t from, uint64_t to,
        const Pose6d& delta, const Info6d& information);
    void addLoopClosureEdge(
        uint64_t from, uint64_t to,
        const Pose6d& delta, const Info6d& information);

    // Add or remove a single speculative correspondence edge used during
    // initialization. Excluded from Ceres optimization and from graph connectivity
    // checks (save BFS, temp node eviction). Used only for speculative TF broadcast
    // and visualization. At most one provisional edge exists at a time.
    void addProvisionalEdge(
        uint64_t from, uint64_t to,
        const Pose6d& delta, const Info6d& information);
    void clearProvisionalEdges();

    // -------------------------------------------------------------------------
    // Localization-only mode
    // -------------------------------------------------------------------------

    // Mark all current nodes static (immutable in future optimization calls).
    // Call this before enabling localization-only mode.
    void lockMap();

    // Release the static lock on all loaded nodes so the combined graph can be
    // refined by optimization. Call on FOUND transition when not in
    // localization-only mode.
    void unlockLoadedNodes();

    bool isStatic(uint64_t id) const;

    // When enabled, newly added nodes are tracked as temporary and the static
    // map nodes are held constant during optimization regardless of SLAM mode.
    void setLocalizationOnly(bool enabled) { localization_only_ = enabled; }
    bool isLocalizationOnly() const { return localization_only_; }

    // Evict the oldest temporary nodes until at most max_temp_nodes remain.
    // strict=false (default): skip any removal that would disconnect the graph.
    // strict=true: evict unconditionally; used pre-FOUND when the live subgraph
    //   has no real edges to the loaded subgraph and the BFS check would always
    //   block eviction.
    void trimTempNodes(int max_temp_nodes, bool strict = false);

    // Returns the candidate set of node IDs for map serialization.
    // When loaded nodes exist: BFS from all loaded non-temp nodes via ODOMETRY
    // and LOOP_CLOSURE edges, returning the reachable subgraph. This excludes
    // temp nodes, provisional edges, and live nodes not yet connected to the
    // loaded subgraph through real edges.
    // When no loaded nodes exist (fresh map): all non-temp nodes are returned
    // unconditionally. There is no connectivity anchor to BFS from, so saving
    // everything is the correct behavior.
    std::unordered_set<uint64_t> saveableNodes() const;

    // -------------------------------------------------------------------------
    // Optimization
    // -------------------------------------------------------------------------

    // Run Ceres on all non-static parameter blocks.
    // 2D mode: z/roll/pitch of each non-static node are locked via SubsetManifold.
    // 3D mode: all 6 DOFs of each non-static node are free.
    // Any connected component (including via PROVISIONAL edges) with no static
    // node has gauge freedom; its oldest node is held constant to anchor it.
    void optimize(int max_iterations = 100);

    // -------------------------------------------------------------------------
    // Loop closure utilities
    // -------------------------------------------------------------------------

    // Return IDs of nodes with id < query_id within xy_radius [m] that are not
    // already connected by a scan-match (loop closure) edge. Odometry-connected
    // nodes are included because the odom edge may be an unreliable DR fallback.
    std::vector<uint64_t> findLoopClosureCandidates(
        uint64_t query_id, double xy_radius) const;

    // -------------------------------------------------------------------------
    // Loop closure attempt tracking
    // -------------------------------------------------------------------------

    // Record a failed loop closure attempt so that similar initial conditions
    // are not retried. from_id must be > to_id (enforced by directional search).
    void recordLoopClosureAttempt(
        uint64_t from_id, uint64_t to_id,
        const Eigen::Isometry3d& initial_T);

    // Return true if a loop closure between these nodes has already been
    // attempted with an initial guess within trans_thresh [m] and
    // rot_thresh [rad] of initial_T (in both translation and rotation).
    bool wasAttempted(
        uint64_t from_id, uint64_t to_id,
        const Eigen::Isometry3d& initial_T,
        double trans_thresh, double rot_thresh) const;


    // -------------------------------------------------------------------------
    // Stats and views
    // -------------------------------------------------------------------------

    using LcAttemptsMap = std::unordered_map<uint64_t,
        std::unordered_map<uint64_t, std::vector<Eigen::Isometry3d>>>;

    size_t nodeCount() const { return nodes_.size(); }
    size_t edgeCount() const { return edges_.size(); }
    size_t tempNodeCount() const { return temp_node_ids_.size(); }
    bool is3d() const { return mode_3d_; }
    double leafVoxelSize() const { return leaf_voxel_size_; }
    double gicpVoxelSize() const { return gicp_voxel_size_; }
    const LcAttemptsMap& loopClosureAttempts() const { return lc_attempts_; }

private:
    void addEdge(EdgeType type, uint64_t from, uint64_t to,
                 const Pose6d& delta, const Info6d& information);

    // Returns true if removing 'id' would disconnect the graph (BFS check).
    bool removalDisconnects(uint64_t id) const;
    void removeEdgesFor(uint64_t id);
    void removeAttemptsFor(uint64_t id);

    bool mode_3d_ = false;
    double leaf_voxel_size_ = 0.1;
    double gicp_voxel_size_ = 0.3;

    std::unordered_map<uint64_t, MapNode> nodes_;
    std::vector<MapEdge> edges_;
    uint64_t next_id_ = 0;
    uint64_t latest_id_ = 0;

    bool loaded_graph_connected_ = false;
    bool localization_only_ = false;
    std::deque<uint64_t> temp_node_ids_;  // ordered oldest-first

    // Records initial guesses tried for failed loop closure checks.
    // Outer key: from_id (newer, higher). Inner key: to_id (older, lower).
    // Value: list of T_to_from transforms tried as initial conditions.
    std::unordered_map<uint64_t,
        std::unordered_map<uint64_t, std::vector<Eigen::Isometry3d>>> lc_attempts_;
};

}  // namespace gicp_slam
