cmake_minimum_required(VERSION 3.16)
project(soft_stereo_vo VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs calib3d highgui)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(soft_common INTERFACE)
target_include_directories(soft_common INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(soft_common INTERFACE Eigen3::Eigen ${OpenCV_LIBS})

add_library(soft_features src/features/detector.cpp)
target_link_libraries(soft_features PUBLIC soft_common ${OpenCV_LIBS})

add_library(soft_matching
  src/matching/circular_match.cpp
  src/matching/bucket_select.cpp
  src/matching/fixed_descriptor_track.cpp
  src/matching/mhpc.cpp
)
target_link_libraries(soft_matching PUBLIC soft_features ${OpenCV_LIBS})

add_library(soft_motion
  src/motion/soft_motion.cpp
  src/motion/soft2_epipolar.cpp
)
target_link_libraries(soft_motion PUBLIC soft_matching ${OpenCV_LIBS})

add_library(soft_calib src/calib/kitti_calib.cpp)
target_link_libraries(soft_calib PUBLIC soft_common ${OpenCV_LIBS})

add_library(soft_io src/io/kitti_io.cpp)
target_link_libraries(soft_io PUBLIC soft_common ${OpenCV_LIBS})

add_executable(soft_kitti apps/soft_kitti.cpp)
target_link_libraries(soft_kitti PRIVATE
  soft_features soft_matching soft_motion soft_calib soft_io ${OpenCV_LIBS}
)
set_target_properties(soft_kitti PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/apps)

install(TARGETS soft_features soft_matching soft_motion soft_calib soft_io soft_kitti
        RUNTIME DESTINATION bin LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
