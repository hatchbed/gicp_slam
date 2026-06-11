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

#include <gicp_slam/serialization.h>

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <unordered_set>

#include <Eigen/Geometry>
#include <gicp_slam/lidar_utils.h>
#include <gicp_slam/types.h>
#include <H5Cpp.h>
#include <hatchbed_common/logging.h>
#include <small_gicp/points/point_cloud.hpp>

namespace gicp_slam {

SlamGraph::Ptr loadFromFile(
    const std::string& path,
    double slam_map_voxel_size,
    double slam_map_cell_size,
    double lc_coarse_cell_size,
    int slam_map_knn,
    int num_threads) {
    try {
        H5::Exception::dontPrint();
        H5::H5File file(path, H5F_ACC_RDONLY);

        // Read root attributes
        uint32_t version = 0;
        file.openAttribute("version").read(H5::PredType::NATIVE_UINT32, &version);
        if (version != 1) {
            HB_ERROR("graph", "load: unsupported version {} in '{}'", version, path);
            return nullptr;
        }

        uint8_t mode_3d_byte = 0;
        file.openAttribute("mode_3d").read(H5::PredType::NATIVE_UINT8, &mode_3d_byte);

        // Read stored voxel sizes for informational logging only.
        // Reconstruction always uses the caller-supplied slam params.
        double saved_leaf_voxel_size = 0.1;
        double saved_gicp_voxel_size = 0.3;
        file.openAttribute("leaf_voxel_size")
            .read(H5::PredType::NATIVE_DOUBLE, &saved_leaf_voxel_size);
        file.openAttribute("gicp_voxel_size")
            .read(H5::PredType::NATIVE_DOUBLE, &saved_gicp_voxel_size);
        HB_INFO("graph",
            "load: file saved with leaf_voxel_size={:.3f}, gicp_voxel_size={:.3f}; "
            "reconstructing with slam_map_voxel_size={:.3f}, slam_map_cell_size={:.3f}, "
            "slam_map_knn={}",
            saved_leaf_voxel_size, saved_gicp_voxel_size,
            slam_map_voxel_size, slam_map_cell_size, slam_map_knn);

        auto graph = std::make_shared<SlamGraph>(slam_map_voxel_size, slam_map_cell_size,
                                                 mode_3d_byte != 0);

        H5::Group nodes_group  = file.openGroup("/nodes");
        H5::Group points_group = file.openGroup("/points");
        H5::Group edges_group  = file.openGroup("/edges");

        // Read nodes
        if (H5Lexists(nodes_group.getId(), "ids", H5P_DEFAULT) > 0) {
            H5::DataSet ds_ids = nodes_group.openDataSet("ids");
            const uint64_t num_nodes =
                static_cast<uint64_t>(ds_ids.getSpace().getSimpleExtentNpoints());

            std::vector<uint64_t> node_ids(num_nodes);
            ds_ids.read(node_ids.data(), H5::PredType::NATIVE_UINT64);

            std::vector<double> node_poses(num_nodes * kPoseDim);
            nodes_group.openDataSet("poses")
                       .read(node_poses.data(), H5::PredType::NATIVE_DOUBLE);

            for (uint64_t i = 0; i < num_nodes; ++i) {
                const uint64_t id = node_ids[i];

                Pose6d pose;
                std::memcpy(pose.data(), &node_poses[i * kPoseDim],
                            kPoseDim * sizeof(double));

                auto leaf_map = lidar_utils::makeVoxelMap(slam_map_voxel_size, 0.0);
                uint64_t num_points = 0;
                const std::string ds_name = "node_" + std::to_string(id);
                small_gicp::PointCloud::Ptr raw_cloud;

                if (H5Lexists(points_group.getId(), ds_name.c_str(), H5P_DEFAULT) > 0) {
                    H5::DataSet pt_ds = points_group.openDataSet(ds_name);
                    hsize_t dims[2] = {0, 4};
                    pt_ds.getSpace().getSimpleExtentDims(dims, nullptr);
                    num_points = static_cast<uint64_t>(dims[0]);

                    if (num_points > 0) {
                        std::vector<double> raw_pts(num_points * 4);
                        pt_ds.read(raw_pts.data(), H5::PredType::NATIVE_DOUBLE);

                        raw_cloud = std::make_shared<small_gicp::PointCloud>();
                        raw_cloud->resize(num_points);
                        for (uint64_t j = 0; j < num_points; ++j) {
                            std::memcpy(raw_cloud->point(j).data(), &raw_pts[j * 4],
                                        4 * sizeof(double));
                        }
                        leaf_map->insert(*raw_cloud, Eigen::Isometry3d::Identity());
                    }
                }

                small_gicp::GaussianVoxelMap::Ptr gicp_map;
                small_gicp::GaussianVoxelMap::Ptr coarse_gicp_map;
                if (num_points > 0) {
                    auto src = lidar_utils::extractSourceCloud(
                        *leaf_map, slam_map_knn, num_threads);
                    gicp_map       = lidar_utils::buildGicpMap(*src, slam_map_cell_size);
                    coarse_gicp_map = lidar_utils::buildGicpMap(*src, lc_coarse_cell_size);
                }

                graph->insertLoadedNode(id, pose, std::move(leaf_map), std::move(gicp_map));
                graph->getNode(id).coarse_gicp_map = std::move(coarse_gicp_map);
            }
        }

        // Read edges
        if (H5Lexists(edges_group.getId(), "types", H5P_DEFAULT) > 0) {
            H5::DataSet ds_types = edges_group.openDataSet("types");
            const uint64_t num_edges =
                static_cast<uint64_t>(ds_types.getSpace().getSimpleExtentNpoints());

            if (num_edges > 0) {
                std::vector<uint8_t>  edge_types(num_edges);
                std::vector<uint64_t> edge_from(num_edges), edge_to(num_edges);
                std::vector<double>   edge_deltas(num_edges * kPoseDim);
                std::vector<double>   edge_infos(num_edges * kPoseDim * kPoseDim);

                ds_types.read(edge_types.data(), H5::PredType::NATIVE_UINT8);
                edges_group.openDataSet("from_ids")
                           .read(edge_from.data(), H5::PredType::NATIVE_UINT64);
                edges_group.openDataSet("to_ids")
                           .read(edge_to.data(), H5::PredType::NATIVE_UINT64);
                edges_group.openDataSet("deltas")
                           .read(edge_deltas.data(), H5::PredType::NATIVE_DOUBLE);
                edges_group.openDataSet("informations")
                           .read(edge_infos.data(), H5::PredType::NATIVE_DOUBLE);

                for (uint64_t i = 0; i < num_edges; ++i) {
                    Pose6d delta;
                    Info6d info;
                    std::memcpy(delta.data(), &edge_deltas[i * kPoseDim],
                                kPoseDim * sizeof(double));
                    std::memcpy(info.data(), &edge_infos[i * kPoseDim * kPoseDim],
                                kPoseDim * kPoseDim * sizeof(double));

                    const uint64_t from = edge_from[i];
                    const uint64_t to   = edge_to[i];
                    switch (static_cast<EdgeType>(edge_types[i])) {
                        case EdgeType::ODOMETRY:
                            graph->addOdometryEdge(from, to, delta, info);
                            break;
                        case EdgeType::LOOP_CLOSURE:
                            graph->addLoopClosureEdge(from, to, delta, info);
                            break;
                        default:
                            break;
                    }
                }
            }
        }

        // Read loop closure attempts
        if (H5Lexists(file.getId(), "/attempts", H5P_DEFAULT) > 0) {
            H5::Group att_group = file.openGroup("/attempts");

            if (H5Lexists(att_group.getId(), "from_ids", H5P_DEFAULT) > 0) {
                H5::DataSet ds_from = att_group.openDataSet("from_ids");
                const uint64_t num_attempts =
                    static_cast<uint64_t>(ds_from.getSpace().getSimpleExtentNpoints());

                if (num_attempts > 0) {
                    std::vector<uint64_t> att_from(num_attempts), att_to(num_attempts);
                    std::vector<double>   att_matrices(num_attempts * 16);

                    ds_from.read(att_from.data(), H5::PredType::NATIVE_UINT64);
                    att_group.openDataSet("to_ids")
                             .read(att_to.data(), H5::PredType::NATIVE_UINT64);
                    att_group.openDataSet("matrices")
                             .read(att_matrices.data(), H5::PredType::NATIVE_DOUBLE);

                    for (uint64_t i = 0; i < num_attempts; ++i) {
                        Eigen::Matrix4d m;
                        std::memcpy(m.data(), &att_matrices[i * 16], 16 * sizeof(double));
                        Eigen::Isometry3d T;
                        T.matrix() = m;
                        graph->recordLoopClosureAttempt(att_from[i], att_to[i], T);
                    }
                }
            }
        }

        HB_INFO("graph", "Loaded {} nodes and {} edges from '{}'.",
                graph->nodeCount(), graph->edgeCount(), path);
        return graph;
    }
    catch (const H5::Exception& e) {
        HB_ERROR("graph", "load: HDF5 error reading '{}': {}", path, e.getDetailMsg());
        return nullptr;
    }
}

bool saveToFile(const std::string& path, const SlamGraph& graph) {
    const auto& nodes = graph.nodes();
    const auto& edges = graph.edges();

    // BFS from loaded nodes via real edges; excludes provisional edges,
    // temp nodes, and live nodes not yet connected through real edges.
    const std::unordered_set<uint64_t> save_set = graph.saveableNodes();
    std::vector<uint64_t> save_ids(save_set.begin(), save_set.end());
    std::sort(save_ids.begin(), save_ids.end());

    // Edges where both endpoints are in the save set; provisional excluded.
    std::vector<const MapEdge*> save_edges;
    for (const auto& edge : edges) {
        if (edge.type == EdgeType::PROVISIONAL) continue;
        if (save_set.count(edge.from_id) && save_set.count(edge.to_id)) {
            save_edges.push_back(&edge);
        }
    }

    const uint64_t num_nodes = save_ids.size();
    const uint64_t num_edges = save_edges.size();

    // Write to a temp file first; rename on success so a failed write never
    // truncates the existing map.
    const std::string tmp_path = path + ".tmp";

    try {
        H5::Exception::dontPrint();
        H5::H5File file(tmp_path, H5F_ACC_TRUNC);

        // Root attributes: version, mode, voxel sizes
        H5::DataSpace scalar(H5S_SCALAR);
        {
            uint32_t v = 1;
            file.createAttribute("version", H5::PredType::NATIVE_UINT32, scalar)
                .write(H5::PredType::NATIVE_UINT32, &v);
        }
        {
            uint8_t m = graph.is3d() ? 1 : 0;
            file.createAttribute("mode_3d", H5::PredType::NATIVE_UINT8, scalar)
                .write(H5::PredType::NATIVE_UINT8, &m);
        }
        {
            double lvs = graph.leafVoxelSize();
            file.createAttribute("leaf_voxel_size", H5::PredType::NATIVE_DOUBLE, scalar)
                .write(H5::PredType::NATIVE_DOUBLE, &lvs);
        }
        {
            double gvs = graph.gicpVoxelSize();
            file.createAttribute("gicp_voxel_size", H5::PredType::NATIVE_DOUBLE, scalar)
                .write(H5::PredType::NATIVE_DOUBLE, &gvs);
        }

        H5::Group nodes_group  = file.createGroup("/nodes");
        H5::Group points_group = file.createGroup("/points");
        H5::Group edges_group  = file.createGroup("/edges");

        // Write node IDs and poses as parallel arrays
        std::vector<double> node_poses(num_nodes * kPoseDim);
        for (size_t i = 0; i < num_nodes; ++i) {
            const MapNode& node = nodes.at(save_ids[i]);
            std::memcpy(&node_poses[i * kPoseDim], node.pose->data(),
                        kPoseDim * sizeof(double));

            // Write compressed point dataset for this node
            uint64_t num_points = 0;
            if (node.leaf_map) {
                for (const auto& voxel : node.leaf_map->flat_voxels) {
                    num_points += voxel->second.points.size();
                }
            }

            if (num_points > 0) {
                std::vector<double> pts(num_points * 4);
                size_t pt_idx = 0;
                for (const auto& voxel : node.leaf_map->flat_voxels) {
                    for (const Eigen::Vector4d& pt : voxel->second.points) {
                        std::memcpy(&pts[pt_idx * 4], pt.data(), 4 * sizeof(double));
                        ++pt_idx;
                    }
                }

                hsize_t dims[2] = {num_points, 4};
                H5::DataSpace dsp(2, dims);
                H5::DSetCreatPropList plist;
                hsize_t chunk[2] = {std::min<hsize_t>(num_points, 8192), 4};
                plist.setChunk(2, chunk);
                plist.setShuffle();
                plist.setDeflate(6);

                const std::string ds_name = "node_" + std::to_string(save_ids[i]);
                points_group.createDataSet(
                    ds_name, H5::PredType::NATIVE_DOUBLE, dsp, plist)
                    .write(pts.data(), H5::PredType::NATIVE_DOUBLE);
            }
        }

        if (num_nodes > 0) {
            hsize_t dim_n[1] = {num_nodes};
            H5::DataSpace sp_n(1, dim_n);
            nodes_group.createDataSet("ids", H5::PredType::NATIVE_UINT64, sp_n)
                       .write(save_ids.data(), H5::PredType::NATIVE_UINT64);

            hsize_t dim_p[2] = {num_nodes, kPoseDim};
            H5::DataSpace sp_p(2, dim_p);
            nodes_group.createDataSet("poses", H5::PredType::NATIVE_DOUBLE, sp_p)
                       .write(node_poses.data(), H5::PredType::NATIVE_DOUBLE);
        }

        // Write edges
        if (num_edges > 0) {
            std::vector<uint8_t>  edge_types(num_edges);
            std::vector<uint64_t> edge_from(num_edges), edge_to(num_edges);
            std::vector<double>   edge_deltas(num_edges * kPoseDim);
            std::vector<double>   edge_infos(num_edges * kPoseDim * kPoseDim);

            for (size_t i = 0; i < num_edges; ++i) {
                const MapEdge* e = save_edges[i];
                edge_types[i] = static_cast<uint8_t>(e->type);
                edge_from[i]  = e->from_id;
                edge_to[i]    = e->to_id;
                std::memcpy(&edge_deltas[i * kPoseDim], e->delta.data(),
                            kPoseDim * sizeof(double));
                std::memcpy(&edge_infos[i * kPoseDim * kPoseDim], e->information.data(),
                            kPoseDim * kPoseDim * sizeof(double));
            }

            hsize_t dim_e[1] = {num_edges};
            H5::DataSpace sp_e(1, dim_e);
            edges_group.createDataSet("types", H5::PredType::NATIVE_UINT8, sp_e)
                       .write(edge_types.data(), H5::PredType::NATIVE_UINT8);
            edges_group.createDataSet("from_ids", H5::PredType::NATIVE_UINT64, sp_e)
                       .write(edge_from.data(), H5::PredType::NATIVE_UINT64);
            edges_group.createDataSet("to_ids", H5::PredType::NATIVE_UINT64, sp_e)
                       .write(edge_to.data(), H5::PredType::NATIVE_UINT64);

            hsize_t dim_d[2] = {num_edges, kPoseDim};
            H5::DataSpace sp_d(2, dim_d);
            edges_group.createDataSet("deltas", H5::PredType::NATIVE_DOUBLE, sp_d)
                       .write(edge_deltas.data(), H5::PredType::NATIVE_DOUBLE);

            hsize_t dim_i[2] = {num_edges, static_cast<hsize_t>(kPoseDim * kPoseDim)};
            H5::DataSpace sp_i(2, dim_i);
            edges_group.createDataSet("informations", H5::PredType::NATIVE_DOUBLE, sp_i)
                       .write(edge_infos.data(), H5::PredType::NATIVE_DOUBLE);
        }

        // Write loop closure attempts: flatten nested map into parallel arrays.
        // Each entry is (from_id, to_id, 4x4 column-major matrix).
        {
            const auto& attempts = graph.loopClosureAttempts();
            std::vector<uint64_t> att_from, att_to;
            std::vector<double>   att_matrices;

            for (const auto& [from_id, inner] : attempts) {
                if (!save_set.count(from_id)) continue;
                for (const auto& [to_id, transforms] : inner) {
                    if (!save_set.count(to_id)) continue;
                    for (const Eigen::Isometry3d& T : transforms) {
                        att_from.push_back(from_id);
                        att_to.push_back(to_id);
                        // Store as 16 doubles (column-major 4x4 homogeneous matrix)
                        const Eigen::Matrix4d m = T.matrix();
                        att_matrices.insert(att_matrices.end(), m.data(), m.data() + 16);
                    }
                }
            }

            const uint64_t num_attempts = att_from.size();
            if (num_attempts > 0) {
                H5::Group att_group = file.createGroup("/attempts");

                hsize_t dim_a[1] = {num_attempts};
                H5::DataSpace sp_a(1, dim_a);
                att_group.createDataSet("from_ids", H5::PredType::NATIVE_UINT64, sp_a)
                         .write(att_from.data(), H5::PredType::NATIVE_UINT64);
                att_group.createDataSet("to_ids", H5::PredType::NATIVE_UINT64, sp_a)
                         .write(att_to.data(), H5::PredType::NATIVE_UINT64);

                hsize_t dim_m[2] = {num_attempts, 16};
                H5::DataSpace sp_m(2, dim_m);
                H5::DSetCreatPropList plist_m;
                hsize_t chunk_m[2] = {std::min<hsize_t>(num_attempts, 4096), 16};
                plist_m.setChunk(2, chunk_m);
                plist_m.setShuffle();
                plist_m.setDeflate(6);
                att_group.createDataSet(
                    "matrices", H5::PredType::NATIVE_DOUBLE, sp_m, plist_m)
                    .write(att_matrices.data(), H5::PredType::NATIVE_DOUBLE);
            }
        }
    }
    catch (const H5::Exception& e) {
        HB_ERROR("graph", "save: HDF5 error writing '{}': {}", path, e.getDetailMsg());
        std::remove(tmp_path.c_str());
        return false;
    }

    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        HB_ERROR("graph", "save: could not rename '{}' to '{}'", tmp_path, path);
        std::remove(tmp_path.c_str());
        return false;
    }

    HB_INFO("graph", "Saved {} nodes and {} edges to '{}'.", num_nodes, num_edges, path);
    return true;
}

}  // namespace gicp_slam
