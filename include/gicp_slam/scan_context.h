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

#include <utility>

#include <Eigen/Core>
#include <small_gicp/points/point_cloud.hpp>

namespace gicp_slam {

// Parameters controlling the Scan Context descriptor.
struct ScanContextParams {
    int   n_rings    = 20;     // number of radial rings
    int   n_sectors  = 60;     // number of angular sectors
    float max_radius = 30.0f;  // outer radius of the descriptor [m]
};

// Rotation-invariant descriptor for a node-local point cloud.
//
// sc(i, j) = max z-height of points falling in ring i, sector j;
//            0 when no points land in the cell.
// ring_key(i) = max of sc row i across all sectors; rotation-invariant
//               and used as a fast L1 pre-filter before full comparison.
struct ScanContextDescriptor {
    Eigen::MatrixXf sc;        // n_rings x n_sectors
    Eigen::VectorXf ring_key;  // n_rings
};

// Build a descriptor from a point cloud expressed in the node-local frame.
ScanContextDescriptor buildDescriptor(
    const small_gicp::PointCloud& cloud,
    const ScanContextParams& params);

// Normalized L1 distance between two ring keys.
// O(n_rings); use as a fast pre-filter before descriptorDistance.
float ringKeyDistance(const Eigen::VectorXf& a, const Eigen::VectorXf& b);

// Rotation-invariant descriptor distance via exhaustive column-shift search.
//
// Returns {distance, best_shift}.
//   distance:   minimum cosine distance over all column shifts in [0, 2].
//   best_shift: column shift (in sectors) achieving that minimum.
//
// The implied heading offset is best_shift / n_sectors * 2 * pi [rad].
std::pair<float, int> descriptorDistance(
    const ScanContextDescriptor& query,
    const ScanContextDescriptor& ref);

}  // namespace gicp_slam
