cmake_minimum_required(VERSION 3.8)
project(mining_excavator_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config urdf DESTINATION share/${PROJECT_NAME})

# Let Gazebo resolve package://mining_excavator_description/... URIs.
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/env-hooks/${PROJECT_NAME}.dsv.in")

ament_package()
