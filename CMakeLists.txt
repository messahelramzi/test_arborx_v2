cmake_minimum_required(VERSION 3.22)
project(ArborXExamples CXX)
find_package(ArborX 2.0 REQUIRED)

add_executable(knn.exe knn.cpp)
target_link_libraries(knn.exe ArborX::ArborX)

add_executable(boxpoint_intersect.exe boxpoint_intersect.cpp)
target_link_libraries(boxpoint_intersect.exe ArborX::ArborX)

add_executable(triangle_point_projection.exe triangle_point_projection.cpp)
target_link_libraries(triangle_point_projection.exe ArborX::ArborX)
