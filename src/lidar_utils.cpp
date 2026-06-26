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

#include <gicp_slam/lidar_utils.h>

#include <cmath>
#include <limits>

#include <small_gicp/ann/kdtree.hpp>
#include <small_gicp/ann/kdtree_tbb.hpp>
#include <small_gicp/registration/registration_helper.hpp>
#include <small_gicp/ros/ros2.hpp>
#include <small_gicp/util/downsampling.hpp>
#include <small_gicp/util/downsampling_tbb.hpp>
#include <small_gicp/util/normal_estimation.hpp>
#include <small_gicp/util/normal_estimation_tbb.hpp>

namespace gicp_slam {
namespace lidar_utils {

// ---------------------------------------------------------------------------
// Point cloud I/O
// ---------------------------------------------------------------------------

small_gicp::PointCloud::Ptr fromRosMsg(const sensor_msgs::msg::PointCloud2& msg) {
    return small_gicp::from_ros_msg(msg);
}

// ---------------------------------------------------------------------------
// Leaf voxelmap (Structure 1)
// ---------------------------------------------------------------------------

VoxelMap::Ptr makeVoxelMap(double leaf_size, double min_sq_dist_in_cell) {
    auto lvm = std::make_shared<VoxelMap>(leaf_size);
    // Disable LRU eviction: a node's leaf map accumulates until the node is
    // finalized, so we must not silently drop early frames.
    // Setting lru_clear_cycle to a very large value prevents the cleanup from
    // ever triggering during typical node accumulation.
    lvm->lru_clear_cycle = std::numeric_limits<size_t>::max() / 2;
    lvm->voxel_setting.min_sq_dist_in_cell = min_sq_dist_in_cell;
    return lvm;
}

small_gicp::PointCloud::Ptr extractSourceCloud(
    const VoxelMap& lvm,
    int num_neighbors,
    int num_threads) {

    auto cloud = std::make_shared<small_gicp::PointCloud>();

    // Count total stored points across all voxels
    size_t total = 0;
    for (const auto& voxel : lvm.flat_voxels) {
        total += voxel->second.size();
    }

    if (total == 0) {
        return cloud;
    }

    // Copy all stored points into a flat PointCloud
    cloud->resize(total);
    size_t idx = 0;
    for (const auto& voxel : lvm.flat_voxels) {
        for (size_t i = 0; i < voxel->second.size(); ++i) {
            cloud->point(idx++) = voxel->second.points[i];
        }
    }

    // Estimate per-point normals and covariances via KNN.
    // The resulting cloud is suitable as a GICP source and as input to
    // buildGicpMap (which needs covariances from the source cloud).
    if (num_threads > 1) {
        small_gicp::KdTree<small_gicp::PointCloud> kdtree(
            cloud, small_gicp::KdTreeBuilderTBB());
        small_gicp::estimate_normals_covariances_tbb(*cloud, kdtree, num_neighbors);
    } else {
        small_gicp::KdTree<small_gicp::PointCloud> kdtree(cloud);
        small_gicp::estimate_normals_covariances(*cloud, kdtree, num_neighbors);
    }

    return cloud;
}

small_gicp::PointCloud::Ptr preprocessCloud(
    const small_gicp::PointCloud& cloud,
    int num_neighbors,
    double cov_floor,
    int num_threads) {

    auto out = std::make_shared<small_gicp::PointCloud>();
    if (cloud.empty()) {
        return out;
    }

    out->resize(cloud.size());
    for (size_t i = 0; i < cloud.size(); ++i) {
        out->point(i) = cloud.point(i);
    }

    if (num_neighbors == 0) {
        // Skip KNN: fill source covariances with a scaled identity matrix.
        // Registration degrades to point-to-voxel-Gaussian (P2D-NDT style);
        // cov_floor prevents near-singular target covariances from producing
        // unbounded Mahalanobis weights.
        const Eigen::Matrix4d floor_cov = Eigen::Matrix4d::Identity() * cov_floor;
        for (size_t i = 0; i < out->size(); ++i) {
            out->cov(i) = floor_cov;
        }
        return out;
    }

    if (num_threads > 1) {
        small_gicp::KdTree<small_gicp::PointCloud> kdtree(
            out, small_gicp::KdTreeBuilderTBB());
        small_gicp::estimate_normals_covariances_tbb(*out, kdtree, num_neighbors);
    } else {
        small_gicp::KdTree<small_gicp::PointCloud> kdtree(out);
        small_gicp::estimate_normals_covariances(*out, kdtree, num_neighbors);
    }

    return out;
}

// ---------------------------------------------------------------------------
// GICP target map (Structure 2)
// ---------------------------------------------------------------------------

small_gicp::GaussianVoxelMap::Ptr buildGicpMap(
    const small_gicp::PointCloud& preprocessed_cloud,
    double gicp_size) {
    // create_gaussian_voxelmap accumulates each point's covariance into the
    // corresponding voxel's Gaussian distribution, so the source cloud must
    // have per-point covariances already estimated (see extractSourceCloud).
    return small_gicp::create_gaussian_voxelmap(preprocessed_cloud, gicp_size);
}

small_gicp::GaussianVoxelMap::Ptr buildAnchorMap(
    const small_gicp::PointCloud& cloud,
    double anchor_voxel_size,
    int anchor_knn,
    double anchor_cell_size,
    int num_threads) {

    auto downsampled = (num_threads > 1)
        ? small_gicp::voxelgrid_sampling_tbb(cloud, anchor_voxel_size)
        : small_gicp::voxelgrid_sampling(cloud, anchor_voxel_size);

    auto preprocessed = preprocessCloud(*downsampled, anchor_knn, 0.0, num_threads);
    return buildGicpMap(*preprocessed, anchor_cell_size);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

std::optional<RegistrationResult> registerClouds(
    const small_gicp::GaussianVoxelMap& target,
    const small_gicp::PointCloud& source,
    const Eigen::Isometry3d& init_T,
    const small_gicp::RegistrationSetting& setting,
    double min_inlier_percent) {

    const auto result = registerRaw(target, source, init_T, setting);

    if (!result.converged || result.inlier_percent < min_inlier_percent) {
        return std::nullopt;
    }

    return result;
}

RegistrationResult registerRaw(
    const small_gicp::GaussianVoxelMap& target,
    const small_gicp::PointCloud& source,
    const Eigen::Isometry3d& init_T,
    const small_gicp::RegistrationSetting& setting) {

    const auto r = small_gicp::align(target, source, init_T, setting);

    RegistrationResult out;
    out.T_target_source = r.T_target_source;
    out.information     = r.H;
    out.converged       = r.converged;
    out.iterations      = r.iterations;
    out.num_inliers     = r.num_inliers;
    out.inlier_percent  = source.size() > 0 ? (100.0 * r.num_inliers) / source.size() : 0.0;
    out.error           = r.num_inliers > 0 ? r.error / r.num_inliers
                                            : std::numeric_limits<double>::infinity();
    return out;
}

std::optional<RegistrationResult> registerCoarseToFine(
    const small_gicp::GaussianVoxelMap* coarse_map,
    const small_gicp::GaussianVoxelMap& fine_map,
    const small_gicp::PointCloud& source,
    const Eigen::Isometry3d& init_T,
    const small_gicp::RegistrationSetting& coarse_setting,
    const small_gicp::RegistrationSetting& fine_setting,
    double coarse_min_inlier_percent,
    double fine_min_inlier_percent) {
    Eigen::Isometry3d fine_init = init_T;
    if (coarse_map) {
        auto coarse = registerClouds(*coarse_map, source, init_T, coarse_setting,
                                     coarse_min_inlier_percent);
        if (!coarse) return std::nullopt;
        fine_init = coarse->T_target_source;
    }
    return registerClouds(fine_map, source, fine_init, fine_setting, fine_min_inlier_percent);
}

Eigen::Matrix3d extractXYYawInfo(const Info6d& info6) {
    constexpr int idx[3] = {kPoseIdxX, kPoseIdxY, kPoseIdxRZ};
    Eigen::Matrix3d out;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            out(i, j) = info6(idx[i], idx[j]);
        }
    }
    return out;
}

Info6d embedXYYawInfo(const Eigen::Matrix3d& info3, double locked_weight) {
    Info6d out = Info6d::Zero();
    constexpr int idx[3] = {kPoseIdxX, kPoseIdxY, kPoseIdxRZ};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            out(idx[i], idx[j]) = info3(i, j);
        }
    }
    // Set diagonal for locked DOFs (z, rx, ry) so the 6x6 matrix remains
    // positive definite for the Cholesky factorization in the cost function.
    out(kPoseIdxZ,  kPoseIdxZ)  = locked_weight;
    out(kPoseIdxRX, kPoseIdxRX) = locked_weight;
    out(kPoseIdxRY, kPoseIdxRY) = locked_weight;
    return out;
}

size_t countOverlapInliers(
    const small_gicp::PointCloud& source_cloud,
    const Eigen::Isometry3d& T_target_source,
    const small_gicp::GaussianVoxelMap& target_map,
    double max_correspondence_dist)
{
    size_t inliers = 0;
    const double max_dist_sq = max_correspondence_dist * max_correspondence_dist;

    // The inverse resolution used for voxel coordinates
    const double inv_res = target_map.inv_leaf_size;

    for (size_t i = 0; i < source_cloud.size(); ++i) {
        Eigen::Vector4d pt = source_cloud.point(i);
        Eigen::Vector4d pt_target = T_target_source * pt;

        // Calculate the voxel coordinate
        Eigen::Vector3i voxel_coord = (pt_target.head<3>() * inv_res).array().floor().cast<int>();

        // Look up the voxel in the spatial hash map
        auto it = target_map.voxels.find(voxel_coord);
        if (it != target_map.voxels.end()) {
            size_t voxel_index = it->second;

            // Extract the shared_ptr to the pair
            const auto& voxel_ptr = target_map.flat_voxels[voxel_index];
            if (voxel_ptr) {
                const auto& gaussian = voxel_ptr->second;

                // Calculate squared distance from point to voxel mean.
                double dx = gaussian.mean[0] - pt_target[0];
                double dy = gaussian.mean[1] - pt_target[1];
                double dz = gaussian.mean[2] - pt_target[2];
                double dist_sq = dx * dx + dy * dy + dz * dz;

                if (dist_sq <= max_dist_sq) {
                    inliers++;
                }
            }
        }
    }

    return inliers;
}

// ---------------------------------------------------------------------------
// Pose conversion helpers
// ---------------------------------------------------------------------------

Eigen::Isometry3d poseToIsometry(const Pose6d& pose) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.translation() << pose[kPoseIdxX], pose[kPoseIdxY], pose[kPoseIdxZ];
    const Eigen::Vector3d rvec(pose[kPoseIdxRX], pose[kPoseIdxRY], pose[kPoseIdxRZ]);
    const double angle = rvec.norm();
    if (angle > 1e-10) {
        T.linear() = Eigen::AngleAxisd(angle, rvec / angle).toRotationMatrix();
    }
    return T;
}

Pose6d isometryToPose(const Eigen::Isometry3d& T) {
    const Eigen::AngleAxisd aa(T.linear());
    const Eigen::Vector3d rvec = aa.axis() * aa.angle();
    return {T.translation().x(), T.translation().y(), T.translation().z(),
            rvec.x(), rvec.y(), rvec.z()};
}

Pose6d relativePose(const Pose6d& from, const Pose6d& to) {
    const Eigen::Isometry3d T_world_from = poseToIsometry(from);
    const Eigen::Isometry3d T_world_to   = poseToIsometry(to);
    const Eigen::Isometry3d T_from_to    = T_world_from.inverse() * T_world_to;
    return isometryToPose(T_from_to);
}

Info6d computeGicpCovariance(
    const RegistrationResult& result,
    const Eigen::Matrix<double, 6, 1>& cov_scale) {
    const Info6d H_reg = result.information + 1e-6 * Info6d::Identity();
    Info6d cov = H_reg.inverse();
    if (result.num_inliers > 0) {
        cov *= static_cast<double>(result.num_inliers);
    }
    return cov_scale.asDiagonal() * cov * cov_scale.asDiagonal();
}

Eigen::Isometry3d flatten2d(const Eigen::Isometry3d& T) {
    Eigen::Isometry3d out = Eigen::Isometry3d::Identity();
    out.translation().x() = T.translation().x();
    out.translation().y() = T.translation().y();
    const double yaw = std::atan2(T.linear()(1, 0), T.linear()(0, 0));
    out.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    return out;
}

Pose6d flatten2d(const Pose6d& pose) {
    Pose6d out = pose;
    out[kPoseIdxZ]  = 0.0;
    out[kPoseIdxRX] = 0.0;
    out[kPoseIdxRY] = 0.0;
    return out;
}

}  // namespace lidar_utils
}  // namespace gicp_slam
