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

#include <vector>

#include <opencv2/core.hpp>
#include <small_gicp/points/point_cloud.hpp>

#include <gicp_slam/types.h>

namespace gicp_slam {

struct BevParams {
    double resolution           = 0.10;  // [m/pixel] image resolution
    double map_padding          = 5.0;   // [m] extra border around loaded node extents
    double query_radius         = 12.0;  // [m] half-extent of query image; image side = 2*r/res + 1
    double rotation_step        = 5.0;   // [deg] angular step between rotation candidates
    double ncc_reject_threshold = 0.20;  // NCC score below which a candidate is discarded
    double min_z                = -1e9;  // [m] points below this z are ignored (e.g. ground plane)
    double max_z                =  2.0;  // [m] points above this z are ignored (e.g. ceiling)
};

// A rasterized 2.5D Bird's-Eye View elevation image.
// Each pixel stores the maximum z-height [m] of all LiDAR points projecting
// onto the (u, v) grid cell.  Empty cells hold 0.0.
//
// Coordinate convention (both map and query images):
//   u = column = (map_x - origin_x) / resolution  [u increases with map +x]
//   v = row    = (map_y - origin_y) / resolution  [v increases with map +y]
// Because OpenCV rows increase downward, larger v corresponds to larger map y.
struct BevImage {
    cv::Mat image;       // CV_32FC1
    double  origin_x;    // map-frame x [m] of pixel column 0
    double  origin_y;    // map-frame y [m] of pixel row 0
    double  resolution;  // [m/pixel]
};

// Result of a single multi-angle NCC peak: the estimated 3-DOF pose of the
// live query node center in the map frame.
struct BevMatchResult {
    float score;   // NCC score in [-1, 1]; higher is better
    float x;       // map-frame x of query center [m]
    float y;       // map-frame y of query center [m]
    float theta;   // estimated yaw [rad], CCW positive (ROS convention)
};

// Build the aggregate BEV map image by projecting all loaded node point clouds
// into the map frame and rasterizing into a single max-height elevation image.
// Built once at localization-startup; not stored in the graph or serialized.
BevImage buildAggregateBevImage(
    const std::vector<const MapNode*>& loaded_nodes,
    const BevParams& params,
    int num_threads = 1);

// Build the query (live scan) BEV image from a preprocessed node-local cloud.
// The image is centered on the node origin; extent = params.query_radius in all
// four directions.
cv::Mat buildQueryBevImage(
    const small_gicp::PointCloud& cloud,
    const BevParams& params);

// Multi-angle normalized cross-correlation search.
// Rotates the query image over [0, 360) degrees in steps of params.rotation_step,
// runs cv::matchTemplate(TM_CCOEFF_NORMED) for each angle, and records the global
// NCC peak and its map-frame (x, y) and yaw.  Candidates scoring below
// params.ncc_reject_threshold are omitted.  Returns results sorted by score
// descending.
std::vector<BevMatchResult> matchBevTemplates(
    const BevImage& map_bev,
    const cv::Mat& query_image,
    const BevParams& params);

// Extended version of matchBevTemplates that also returns the NCC result image
// (CV_32FC1) for the rotation angle that achieved the best score.  The heatmap
// has dimensions (map_h - query_h + 1) x (map_w - query_w + 1); each pixel is
// the NCC score when the query center is at the corresponding map-frame position.
// Useful for visualizing localization confidence and ambiguity.
struct BevMatchDebug {
    std::vector<BevMatchResult> matches;   // same as matchBevTemplates output
    cv::Mat best_ncc_heatmap;             // NCC result image for the best-angle rotation
    float   best_ncc_theta_rad = 0.0f;   // rotation angle of best_ncc_heatmap [rad]
};

BevMatchDebug matchBevTemplatesDebug(
    const BevImage& map_bev,
    const cv::Mat& query_image,
    const BevParams& params);

// Self-evaluation with two phases:
//
//  Phase 1 (within-step offset sweep): for each loaded node, rotate its cloud by
//  {0, 1, ..., floor(rotation_step)-1} degrees and run BEV NCC, reporting top-1
//  position/rotation accuracy per offset.  Characterizes angular quantization
//  sensitivity at the configured parameters.
//
//  Phase 2 (parameter grid sweep): runs NCC over a grid of (rotation_step x
//  resolution) candidates coarser than the configured values, measures empirical
//  NCC wall time per node, and reports a conservative parameter recommendation --
//  the cheapest combination that achieves 100% top-M accuracy, stepped one level
//  finer on each axis as margin.  top_m should be set to init_top_m_gicp.
//
// Results are logged via HB_INFO("bev_eval", ...).
void evaluateBevLocalization(
    const std::vector<const MapNode*>& loaded_nodes,
    const BevImage& aggregate_bev,
    const BevParams& params,
    int top_m,
    int num_threads = 1);

// Settings for the GICP top-M self-evaluation (Phase 3).
// All GICP parameters should mirror the values used in initThreadFunc.
struct BevGicpEvalSettings {
    double coarse_corr_dist          = 3.0;   // [m] coarse GICP correspondence distance
    int    coarse_max_iter           = 15;    // coarse GICP max iterations
    double coarse_min_inlier_percent = 80.0;  // coarse GICP inlier threshold [%]
    double fine_corr_dist            = 1.0;   // [m] fine GICP correspondence distance
    int    fine_max_iter             = 20;    // fine GICP max iterations
    double fine_min_inlier_percent   = 80.0;  // fine GICP inlier threshold [%]
    int    source_knn                = 10;    // KNN for source cloud normal estimation
    int    max_m                     = 10;    // maximum M value to sweep
    double correct_pos_thresh        = 1.0;   // [m] max error to count a result as correct
    double max_target_dist           = 15.0;  // [m] max distance to GICP target node
};

// Phase 3: sweep init_top_m_gicp to find the minimum M that achieves reliable GICP
// initialization.  For each loaded node A (acting as a live node), runs NCC at the
// configured BEV parameters to get the top-max_m candidates, then for each candidate
// finds the nearest loaded node B (B != A) and runs coarse + fine GICP.  Never
// registers A against its own map -- the nearest different node is always chosen as
// the target.  Reports NCC and GICP success rates vs M and recommends the smallest
// M where GICP success reaches 100% (plus one margin step).
//
// Results are logged via HB_INFO("bev_eval", ...).
void evaluateBevGicpTopM(
    const std::vector<const MapNode*>& loaded_nodes,
    const BevImage& aggregate_bev,
    const BevParams& bev_params,
    const BevGicpEvalSettings& settings,
    int num_threads = 1);

}  // namespace gicp_slam
