cmake_minimum_required(VERSION 3.8)
project(go2_description)

find_package(ament_cmake REQUIRED)

# The upstream model is imported, not committed: fail early with the fix if it is missing.
if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/urdf/go2_upstream.urdf)
  message(FATAL_ERROR "go2_description: upstream Unitree model missing. Run:\n"
    "  python3 src/unitree/import_unitree_assets.py")
endif()

install(DIRECTORY config meshes urdf DESTINATION share/${PROJECT_NAME})
install(FILES LICENSE.unitree DESTINATION share/${PROJECT_NAME})

# Let Gazebo resolve package://go2_description/... mesh URIs.
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/env-hooks/${PROJECT_NAME}.dsv.in")

ament_package()
