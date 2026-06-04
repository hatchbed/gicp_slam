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
#include <cstdint>
#include <memory>
#include <optional>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <small_gicp/ann/flat_container.hpp>
#include <small_gicp/ann/gaussian_voxelmap.hpp>
#include <small_gicp/ann/incremental_voxelmap.hpp>

#include <gicp_slam/scan_context.h>

namespace gicp_slam {

// Leaf voxelmap type: one representative point per voxel at high resolution.
// Used for incremental frame accumulation and map visualization.
using VoxelMap = small_gicp::IncrementalVoxelMap<small_gicp::FlatContainerPoints>;

enum class EdgeType {
    ODOMETRY,      // odometry-derived constraint between sequential nodes
    LOOP_CLOSURE,  // GICP scan-matching constraint between non-sequential nodes
    PROVISIONAL    // speculative init correspondence; excluded from optimization and save
};

// Initialization state for localization against a loaded map.
enum class InitState {
    NONE,       // no loaded map; system runs in normal SLAM mode
    STARTUP,    // loaded map present; waiting for first lidar scan
    SEARCHING,  // loaded map present; no correspondence found yet
    PARTIAL,    // provisional correspondence found; low confidence or ambiguous
    FOUND       // high-confidence correspondence confirmed; graphs connected
};

// Pose convention for both 2D and 3D modes.
// pose = [x, y, z, rx, ry, rz]
//   [x, y, z]    -- translation [m]
//   [rx, ry, rz] -- rotation vector (axis-angle): direction is the axis,
//                   magnitude is the angle [rad]. Equivalent to the so(3)
//                   Lie algebra element. Smooth and differentiable near zero;
//                   singularity only at multiples of 2*pi (never reached in SLAM).
//
// In 2D mode the full 6-DOF array is still used, but z (index 2), rx (index 3),
// and ry (index 4) are initialized to zero and locked constant by Ceres via a
// SubsetManifold. Only x (0), y (1), and rz (5) participate in optimization.
// When rx = ry = 0, rz is exactly the yaw angle, so PoseGraphFactor2d is
// unchanged relative to a yaw-parameterized representation.
static constexpr int kPoseDim   = 6;
static constexpr int kPoseIdxX  = 0;
static constexpr int kPoseIdxY  = 1;
static constexpr int kPoseIdxZ  = 2;
static constexpr int kPoseIdxRX = 3;
static constexpr int kPoseIdxRY = 4;
static constexpr int kPoseIdxRZ = 5;

// Indices locked in 2D mode (z, rx, ry)
static constexpr int k2dLockedDims[] = {kPoseIdxZ, kPoseIdxRX, kPoseIdxRY};

using Pose6d = std::array<double, kPoseDim>;
using Info6d = Eigen::Matrix<double, kPoseDim, kPoseDim>;

// Result of a GICP registration attempt.
struct RegistrationResult {
    Eigen::Isometry3d T_target_source = Eigen::Isometry3d::Identity();
    // 6x6 information matrix from the GICP Hessian (H = J^T * J)
    Info6d information = Info6d::Zero();
    bool converged = false;
    size_t num_inliers = 0;
    double inlier_percent = 0.0;
    double error = 0.0;
};

// A node in the pose graph representing a local map accumulated over a
// segment of robot travel.
//
// The pose array is heap-allocated so its address is stable across all
// container operations. The raw double* is handed directly to Ceres as a
// parameter block.
struct MapNode {
    uint64_t id = 0;
    std::shared_ptr<Pose6d> pose = std::make_shared<Pose6d>();
    bool is_static = false;  // true once the node is part of the locked static map
    bool is_loaded = false;  // true for nodes loaded from file; false for live nodes

    // Scan Context descriptor; populated at load time for loaded nodes.
    // Empty for live nodes (descriptors are computed transiently in the init thread).
    std::optional<ScanContextDescriptor> sc_descriptor;

    // Structure 1: Leaf voxelmap at leaf_voxel_size_.
    // Accumulated incrementally one frame at a time; points stored in the
    // node-local frame. Used for map visualization and as the pre-filtered
    // input for constructing the GICP target map.
    VoxelMap::Ptr leaf_map;

    size_t total_points = 0;

    // Structure 2: Gaussian voxelmap at gicp_voxel_size_.
    // Built once from the leaf_map when the node is finalized.
    // Used as the fine-stage GICP registration target (loop closure, odometry).
    small_gicp::GaussianVoxelMap::Ptr gicp_map;

    // Structure 3: Coarse Gaussian voxelmap at lc_coarse_cell_size_.
    // Built alongside gicp_map at node finalization. Used as the first stage of
    // multi-resolution loop closure alignment to improve initial-guess quality
    // before fine-stage registration.
    small_gicp::GaussianVoxelMap::Ptr coarse_gicp_map;
};

// An edge in the pose graph encoding a relative pose constraint.
// delta:       relative pose of to-node in the frame of from-node [x,y,z,roll,pitch,yaw]
// information: 6x6 inverse covariance for delta; in 2D mode only the
//              (x, y, yaw) sub-block is used by the cost function.
struct MapEdge {
    EdgeType type = EdgeType::ODOMETRY;
    uint64_t from_id = 0;
    uint64_t to_id = 0;
    Pose6d delta{};
    Info6d information = Info6d::Identity();
};

// A candidate global alignment of the live subgraph onto the loaded map,
// generated by Scan Context matching and GICP verification.
struct InitHypothesis {
    // Proposed pose of the live subgraph origin in the map frame.
    // All live node predictions follow from this single transform.
    Eigen::Isometry3d T_map_live_subgraph = Eigen::Isometry3d::Identity();

    uint64_t seed_live_id = 0;  // live node that generated this hypothesis
    uint64_t seed_map_id  = 0;  // loaded map node matched against

    // GICP-verified transform: pose of seed live node in seed map node's local frame.
    // Used to construct the LOOP_CLOSURE edge on FOUND transition.
    Eigen::Isometry3d T_seed_verified = Eigen::Isometry3d::Identity();
    Info6d seed_information = Info6d::Zero();

    float aggregate_score = 0.0f;  // multi-node support score; updated on each re-scoring pass
    int   supporters      = 0;     // live nodes with sufficient overlap under this hypothesis
    int   contradictors   = 0;     // live nodes predicted to overlap a map node but do not
};

}  // namespace gicp_slam
