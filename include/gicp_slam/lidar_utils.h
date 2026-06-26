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

#include <memory>
#include <optional>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <small_gicp/ann/gaussian_voxelmap.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <small_gicp/registration/registration_helper.hpp>

#include <gicp_slam/types.h>

namespace gicp_slam {
namespace lidar_utils {

// ---------------------------------------------------------------------------
// Point cloud I/O
// ---------------------------------------------------------------------------

// Convert a ROS PointCloud2 to small_gicp::PointCloud (NaN/Inf filtered).
// Normals and covariances are uninitialized; call extractSourceCloud() or
// buildGicpMap() only on clouds that have had normals/covs estimated.
small_gicp::PointCloud::Ptr fromRosMsg(const sensor_msgs::msg::PointCloud2& msg);

// ---------------------------------------------------------------------------
// Leaf voxelmap (Structure 1)
// ---------------------------------------------------------------------------

// Create an empty leaf voxelmap with LRU eviction disabled.
// min_sq_dist_in_cell controls the minimum squared distance between stored points
// within a cell; set to (pre_voxel_size)^2 when pre-voxelizing before insertion.
VoxelMap::Ptr makeVoxelMap(double leaf_size, double min_sq_dist_in_cell);

// Extract all stored points from the leaf voxelmap and estimate per-point
// normals and covariances (required before using the result with buildGicpMap
// or as a GICP source). Returns a PointCloud in the same frame as the voxelmap.
small_gicp::PointCloud::Ptr extractSourceCloud(
    const VoxelMap& lvm,
    int num_neighbors = 10,
    int num_threads = 4);

// ---------------------------------------------------------------------------
// GICP target map (Structure 2)
// ---------------------------------------------------------------------------

// Build a GaussianVoxelMap at gicp_size resolution from a preprocessed cloud
// (must have per-point covariances estimated -- see extractSourceCloud).
small_gicp::GaussianVoxelMap::Ptr buildGicpMap(
    const small_gicp::PointCloud& preprocessed_cloud,
    double gicp_size);

// Build a GaussianVoxelMap directly from a raw point cloud for use as an odom
// anchor. Downsamples at anchor_voxel_size, estimates covariances with anchor_knn
// neighbors, then builds the voxelmap at anchor_cell_size resolution.
small_gicp::GaussianVoxelMap::Ptr buildAnchorMap(
    const small_gicp::PointCloud& cloud,
    double anchor_voxel_size,
    int anchor_knn,
    double anchor_cell_size,
    int num_threads);

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

// Estimate per-point normals and covariances for a raw point cloud.
// If num_neighbors == 0, skips KNN and fills each covariance with cov_floor * I.
// The returned cloud is suitable as a GICP source.
small_gicp::PointCloud::Ptr preprocessCloud(
    const small_gicp::PointCloud& cloud,
    int num_neighbors = 10,
    double cov_floor = 0.01,
    int num_threads = 4);

// Register source against a GaussianVoxelMap target using VGICP.
// init_T: initial guess for T_target_source.
// Returns nullopt if registration did not converge
//         or inlier_percent < min_inlier_percent.
std::optional<RegistrationResult> registerClouds(
    const small_gicp::GaussianVoxelMap& target,
    const small_gicp::PointCloud& source,
    const Eigen::Isometry3d& init_T,
    const small_gicp::RegistrationSetting& setting,
    double min_inlier_percent = 80);

// Like registerClouds but always returns the full result without quality filtering.
// Use when custom quality gates are needed (e.g., per-scan lidar odometry).
RegistrationResult registerRaw(
    const small_gicp::GaussianVoxelMap& target,
    const small_gicp::PointCloud& source,
    const Eigen::Isometry3d& init_T,
    const small_gicp::RegistrationSetting& setting);

// Coarse-then-fine VGICP: if coarse_map is non-null, register at coarse_setting to
// refine init_T, then register at fine_setting. Returns nullopt if either stage fails
// its inlier gate. Caller handles locking, attempt recording, and edge creation.
std::optional<RegistrationResult> registerCoarseToFine(
    const small_gicp::GaussianVoxelMap* coarse_map,
    const small_gicp::GaussianVoxelMap& fine_map,
    const small_gicp::PointCloud& source,
    const Eigen::Isometry3d& init_T,
    const small_gicp::RegistrationSetting& coarse_setting,
    const small_gicp::RegistrationSetting& fine_setting,
    double coarse_min_inlier_percent,
    double fine_min_inlier_percent);

// Extract a 3x3 (x, y, yaw) information sub-matrix from a 6x6 GICP Hessian.
Eigen::Matrix3d extractXYYawInfo(const Info6d& info6);

// Embed a 3x3 (x, y, yaw) information matrix into a 6x6 matrix.
// Off-diagonal coupling to z/roll/pitch is set to zero; their diagonal
// entries are set to 'locked_weight' so the 6x6 matrix is positive definite.
Info6d embedXYYawInfo(const Eigen::Matrix3d& info3, double locked_weight = 1.0);

// Check how many points in source_cloud, when transformed by T_target_source,
// fall within max_correspondence_dist of a valid voxel mean in target_map.
size_t countOverlapInliers(
    const small_gicp::PointCloud& source_cloud,
    const Eigen::Isometry3d& T_target_source,
    const small_gicp::GaussianVoxelMap& target_map,
    double max_correspondence_dist);

// ---------------------------------------------------------------------------
// Pose conversion helpers
// ---------------------------------------------------------------------------

// Pose6d [x, y, z, rx, ry, rz] (axis-angle rotation) -> Isometry3d
Eigen::Isometry3d poseToIsometry(const Pose6d& pose);

// Isometry3d -> Pose6d [x, y, z, rx, ry, rz] (axis-angle rotation)
Pose6d isometryToPose(const Eigen::Isometry3d& T);

// Compute the relative pose of 'to' in the frame of 'from'.
Pose6d relativePose(const Pose6d& from, const Pose6d& to);

// Compute GICP covariance from a registration result:
//   C = diag(s) * (H + 1e-6*I)^-1 * num_inliers * diag(s)
// Noise floor is NOT applied; caller adds it as needed.
Info6d computeGicpCovariance(
    const RegistrationResult& result,
    const Eigen::Matrix<double, 6, 1>& cov_scale);

// Project to a pure 2D (x, y, yaw) pose: z and tilt axes (rx, ry) are zeroed.
// Caller is responsible for gating on mode_3d_.
Eigen::Isometry3d flatten2d(const Eigen::Isometry3d& T);
Pose6d            flatten2d(const Pose6d& pose);

}  // namespace lidar_utils
}  // namespace gicp_slam
