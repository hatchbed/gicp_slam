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

#include <gicp_slam/scan_context.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace gicp_slam {

ScanContextDescriptor buildDescriptor(
    const small_gicp::PointCloud& cloud,
    const ScanContextParams& params)
{
    const float kPi = static_cast<float>(M_PI);
    const float bin_width = params.max_radius / static_cast<float>(params.n_rings);

    Eigen::MatrixXf sc = Eigen::MatrixXf::Constant(
        params.n_rings, params.n_sectors, -std::numeric_limits<float>::infinity());

    for (size_t i = 0; i < cloud.size(); ++i) {
        const Eigen::Vector4d& pt = cloud.point(i);
        const float x = static_cast<float>(pt(0));
        const float y = static_cast<float>(pt(1));
        const float z = static_cast<float>(pt(2));

        const float r = std::sqrt(x * x + y * y);
        if (r < 1e-6f || r >= params.max_radius) {
            continue;
        }

        int ring = static_cast<int>(r / bin_width);
        ring = std::min(ring, params.n_rings - 1);

        // Map theta from [-pi, pi] to a sector index in [0, n_sectors - 1].
        const float theta = std::atan2(y, x);
        const float theta_norm = (theta + kPi) / (2.0f * kPi);
        int sector = static_cast<int>(theta_norm * static_cast<float>(params.n_sectors));
        sector = std::clamp(sector, 0, params.n_sectors - 1);

        sc(ring, sector) = std::max(sc(ring, sector), z);
    }

    // Replace -inf (empty cell sentinel) with 0.
    for (int r = 0; r < params.n_rings; ++r) {
        for (int s = 0; s < params.n_sectors; ++s) {
            if (!std::isfinite(sc(r, s))) {
                sc(r, s) = 0.0f;
            }
        }
    }

    Eigen::VectorXf ring_key(params.n_rings);
    for (int r = 0; r < params.n_rings; ++r) {
        ring_key(r) = sc.row(r).maxCoeff();
    }

    return {std::move(sc), std::move(ring_key)};
}

float ringKeyDistance(const Eigen::VectorXf& a, const Eigen::VectorXf& b)
{
    return (a - b).cwiseAbs().mean();
}

std::pair<float, int> descriptorDistance(
    const ScanContextDescriptor& query,
    const ScanContextDescriptor& ref)
{
    const int n_sectors = static_cast<int>(query.sc.cols());

    const float query_norm = query.sc.norm();
    const float ref_norm   = ref.sc.norm();

    if (query_norm < 1e-6f || ref_norm < 1e-6f) {
        return {1.0f, 0};
    }

    const float inv_norm = 1.0f / (query_norm * ref_norm);
    float best_dist  = std::numeric_limits<float>::max();
    int   best_shift = 0;

    for (int shift = 0; shift < n_sectors; ++shift) {
        float dot = 0.0f;
        for (int s = 0; s < n_sectors; ++s) {
            // col_shift(query, shift)[s] = query.col((s + shift) % n_sectors)
            dot += query.sc.col((s + shift) % n_sectors).dot(ref.sc.col(s));
        }
        const float dist = 1.0f - dot * inv_norm;
        if (dist < best_dist) {
            best_dist  = dist;
            best_shift = shift;
        }
    }

    return {best_dist, best_shift};
}

}  // namespace gicp_slam
