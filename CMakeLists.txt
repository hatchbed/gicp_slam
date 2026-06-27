cmake_minimum_required(VERSION 3.5)
project(gicp_slam)

find_package(ament_cmake REQUIRED)
find_package(Boost REQUIRED)
find_package(Ceres REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(Eigen3 REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(hatchbed_common REQUIRED)
find_package(HDF5 REQUIRED COMPONENTS CXX)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(small_gicp_vendor REQUIRED)
find_package(small_gicp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(TBB REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(visualization_msgs REQUIRED)

add_library(${PROJECT_NAME} SHARED
  src/bev_image.cpp
  src/bev_relocalizer.cpp
  src/diagnostics.cpp
  src/gicp_slam_node.cpp
  src/lidar_odometry.cpp
  src/lidar_utils.cpp
  src/parameters.cpp
  src/serialization.cpp
  src/slam_graph.cpp
  src/visualization.cpp
)
set_property(TARGET ${PROJECT_NAME} PROPERTY CXX_STANDARD 17)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(${PROJECT_NAME}
  Boost::boost
  Ceres::ceres
  Eigen3::Eigen
  hatchbed_common::common
  hatchbed_common::transforms
  hatchbed_common::logging
  hatchbed_common::pointcloud
  hdf5::hdf5_cpp
  ${OpenCV_LIBS}
  rclcpp::rclcpp
  rclcpp_components::component
  small_gicp::small_gicp
  TBB::tbb
  TBB::tbbmalloc
  tf2_eigen::tf2_eigen
  tf2_ros::tf2_ros
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${std_msgs_TARGETS}
  ${std_srvs_TARGETS}
  ${visualization_msgs_TARGETS}
)

rclcpp_components_register_node(${PROJECT_NAME}
  PLUGIN "gicp_slam::GicpSlamNode"
  EXECUTABLE gicp_slam_node)

install(DIRECTORY include/
  DESTINATION include/
)
install(
  TARGETS
    ${PROJECT_NAME}
    gicp_slam_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME})
ament_export_dependencies(
  geometry_msgs
  hatchbed_common
  nav_msgs
  rclcpp
  rclcpp_components
  sensor_msgs
  std_msgs
  std_srvs
  tf2_eigen
  tf2_ros
  visualization_msgs
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  list(APPEND AMENT_LINT_AUTO_EXCLUDE ament_cmake_cpplint ament_cmake_uncrustify)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_cpplint REQUIRED)
  ament_cpplint(
    FILTERS "-build/include_order"
    MAX_LINE_LENGTH 100)

  # Unit tests for the pure functions (pose math, Ceres factors, BEV coords,
  # serialization round-trip). Each test links the package library.
  find_package(ament_cmake_gtest REQUIRED)
  foreach(test_name
      test_pose_conversions
      test_ceres_factors
      test_bev_coords
      test_bev_relocalizer
      test_serialization
      test_register_coarse_to_fine
      test_lidar_odometry)
    ament_add_gtest(${test_name} test/${test_name}.cpp)
    target_link_libraries(${test_name} ${PROJECT_NAME})
  endforeach()
endif()

ament_package()
