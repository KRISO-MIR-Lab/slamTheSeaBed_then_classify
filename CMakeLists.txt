cmake_minimum_required(VERSION 4.1)
project(frankaTest)

set(CMAKE_CXX_STANDARD 17)

find_package(Franka REQUIRED)
find_package(Eigen3 REQUIRED)

add_executable(frankaTest cpp/main.cpp
        cpp/examples_common.h
        cpp/examples_common.cpp)
target_link_libraries(frankaTest Franka::Franka Eigen3::Eigen)

add_executable(example_p2p cpp/joint_point2point.cpp
        cpp/examples_common.h
        cpp/examples_common.cpp)
target_link_libraries(example_p2p Franka::Franka Eigen3::Eigen)
