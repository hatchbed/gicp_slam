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

#include <string>

#include <gicp_slam/slam_graph.h>

namespace gicp_slam {

// Deserialize a map from an HDF5 file. Voxel sizes stored in the file are logged
// for informational comparison; reconstruction always uses the provided slam params.
// Both fine (slam_map_cell_size) and coarse (lc_coarse_cell_size) GaussianVoxelMaps
// are built for each loaded node so the init thread can run two-stage GICP.
// Returns nullptr on failure.
SlamGraph::Ptr loadFromFile(
    const std::string& path,
    double slam_map_voxel_size,
    double slam_map_cell_size,
    double lc_coarse_cell_size,
    int slam_map_knn,
    int num_threads = 4);

// Serialize the connected subgraph to an HDF5 file. Only nodes reachable from
// loaded nodes via real (non-provisional) edges are included; temporary nodes
// and provisional edges are never saved.
bool saveToFile(const std::string& path, const SlamGraph& graph);

}  // namespace gicp_slam
