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
#include <cmath>

#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <gicp_slam/types.h>

namespace gicp_slam {

// Returns the lower-triangular Cholesky factor L of m (m = L * L^T).
// If m is not positive definite, adds a small regularization to the diagonal
// before retrying so the returned matrix is always numerically valid.
template <int N>
inline Eigen::Matrix<double, N, N> safeCholesky(Eigen::Matrix<double, N, N> m) {
    auto llt = m.llt();
    if (llt.info() == Eigen::Success) {
        return llt.matrixL();
    }
    const double eps = m.diagonal().cwiseAbs().maxCoeff() * 1e-6 + 1e-10;
    m.diagonal().array() += eps;
    return m.llt().matrixL();
}

// Normalize an angle to the range [-pi, pi].
// Branchless so it is compatible with Ceres Jet types used in AutoDiff.
// ceres::floor on a Jet returns a pure scalar (zero derivatives), which is
// correct because floor is piecewise constant and contributes no gradient.
template <typename T>
inline T normalizeAngle(const T& angle) {
    constexpr double pi = 3.14159265358979323846;
    const T two_pi(2.0 * pi);
    return angle - two_pi * ceres::floor((angle + T(pi)) / two_pi);
}

// ---------------------------------------------------------------------------
// 2D pose graph factor
//
// Parameter blocks are [x, y, z, rx, ry, rz] but only x (0), y (1), and
// rz (5) contribute to the 3 residuals. z/rx/ry are locked constant via
// SubsetManifold in SlamGraph::optimize(). When rx = ry = 0, rz is exactly
// the yaw angle, so the 2D rotation math is identical to a yaw representation.
//
// Residual = sqrt_info * (predicted_delta_xy_yaw - measured_delta_xy_yaw)
// ---------------------------------------------------------------------------
struct PoseGraphFactor2d {
    // delta3: [dx, dy, drz] in the from-node frame
    // sqrt_info: Cholesky lower factor of the 3x3 (x, y, rz) information matrix
    PoseGraphFactor2d(const std::array<double, 3>& delta3,
                      const Eigen::Matrix3d& sqrt_info)
        : delta_(delta3), sqrt_info_(sqrt_info) {}

    template <typename T>
    bool operator()(const T* const from, const T* const to, T* residuals) const {
        // from/to layout: [x, y, z, rx, ry, rz]
        // rx = ry = 0 in 2D mode, so rz is the yaw angle.
        const T dx = to[kPoseIdxX] - from[kPoseIdxX];
        const T dy = to[kPoseIdxY] - from[kPoseIdxY];
        const T c  = ceres::cos(from[kPoseIdxRZ]);
        const T s  = ceres::sin(from[kPoseIdxRZ]);

        // Predicted relative pose in the from-node 2D frame
        const T pred_x  = c * dx + s * dy;
        const T pred_y  = -s * dx + c * dy;
        const T pred_rz = normalizeAngle(to[kPoseIdxRZ] - from[kPoseIdxRZ]);

        // Unwhitened residual
        T raw[3];
        raw[0] = pred_x  - T(delta_[0]);
        raw[1] = pred_y  - T(delta_[1]);
        raw[2] = normalizeAngle(pred_rz - T(delta_[2]));

        // Whiten by sqrt information (lower-triangular)
        for (int i = 0; i < 3; ++i) {
            residuals[i] = T(0);
            for (int j = 0; j < 3; ++j) {
                residuals[i] += T(sqrt_info_(i, j)) * raw[j];
            }
        }
        return true;
    }

    // Extract the (x, y, rz) 3x3 sub-block from a 6x6 information matrix.
    static ceres::CostFunction* create(const Pose6d& delta, const Info6d& information) {
        constexpr int idx[3] = {kPoseIdxX, kPoseIdxY, kPoseIdxRZ};
        Eigen::Matrix3d info3;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                info3(i, j) = information(idx[i], idx[j]);
            }
        }
        const std::array<double, 3> delta3 = {delta[kPoseIdxX], delta[kPoseIdxY],
                                               delta[kPoseIdxRZ]};
        return new ceres::AutoDiffCostFunction<PoseGraphFactor2d, 3, 6, 6>(
            new PoseGraphFactor2d(delta3, safeCholesky<3>(info3)));
    }

    std::array<double, 3> delta_;
    Eigen::Matrix3d sqrt_info_;
};

// ---------------------------------------------------------------------------
// 3D pose graph factor
//
// Both parameter blocks are 6-DOF [x, y, z, rx, ry, rz] where [rx, ry, rz]
// is a rotation vector (axis * angle). Computes 6 residuals:
//   [0..2] translation error in the from-node frame
//   [3..5] rotation error as a rotation vector
//
// Uses ceres::AngleAxisToRotationMatrix which is templated on T and therefore
// compatible with AutoDiff Jet types.
// ---------------------------------------------------------------------------
struct PoseGraphFactor3d {
    using Mat6 = Eigen::Matrix<double, 6, 6>;

    PoseGraphFactor3d(const Pose6d& delta, const Mat6& sqrt_info)
        : delta_(delta), sqrt_info_(sqrt_info) {}

    template <typename T>
    bool operator()(const T* const from, const T* const to, T* residuals) const {
        // Build rotation matrices from axis-angle vectors
        T R_from[9], R_to[9];
        ceres::AngleAxisToRotationMatrix(from + kPoseIdxRX, R_from);
        ceres::AngleAxisToRotationMatrix(to   + kPoseIdxRX, R_to);

        // Translation error in the from-node frame: R_from^T * (t_to - t_from)
        const T dt[3] = {
            to[kPoseIdxX] - from[kPoseIdxX],
            to[kPoseIdxY] - from[kPoseIdxY],
            to[kPoseIdxZ] - from[kPoseIdxZ]
        };
        // R_from is column-major (Ceres convention): R_from[i + 3*j] = R(i, j).
        // (R^T * dt)[r] = sum_c R(c, r) * dt[c], so index R_from[c + 3*r].
        T pred_t[3];
        for (int r = 0; r < 3; ++r) {
            pred_t[r] = T(0);
            for (int c = 0; c < 3; ++c) {
                pred_t[r] += R_from[c + 3 * r] * dt[c];
            }
        }

        // Rotation error: R_delta = R_from^T * R_to, converted back to axis-angle
        T R_delta[9];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                R_delta[r + 3 * c] = T(0);
                for (int k = 0; k < 3; ++k) {
                    R_delta[r + 3 * c] += R_from[k + 3 * r] * R_to[k + 3 * c];
                }
            }
        }
        T pred_r[3];
        ceres::RotationMatrixToAngleAxis(R_delta, pred_r);

        // Unwhitened residual: predicted - measured
        T raw[6];
        raw[0] = pred_t[0] - T(delta_[kPoseIdxX]);
        raw[1] = pred_t[1] - T(delta_[kPoseIdxY]);
        raw[2] = pred_t[2] - T(delta_[kPoseIdxZ]);
        raw[3] = pred_r[0] - T(delta_[kPoseIdxRX]);
        raw[4] = pred_r[1] - T(delta_[kPoseIdxRY]);
        raw[5] = pred_r[2] - T(delta_[kPoseIdxRZ]);

        // Whiten by sqrt information (lower-triangular Cholesky factor)
        for (int i = 0; i < 6; ++i) {
            residuals[i] = T(0);
            for (int j = 0; j < 6; ++j) {
                residuals[i] += T(sqrt_info_(i, j)) * raw[j];
            }
        }
        return true;
    }

    static ceres::CostFunction* create(const Pose6d& delta, const Info6d& information) {
        return new ceres::AutoDiffCostFunction<PoseGraphFactor3d, 6, 6, 6>(
            new PoseGraphFactor3d(delta, safeCholesky<6>(information)));
    }

    Pose6d delta_;
    Mat6 sqrt_info_;
};

}  // namespace gicp_slam
