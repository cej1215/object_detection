cmake_minimum_required(VERSION 3.8)
project(urc_bt)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(action_msgs REQUIRED)

# 헤더가 include/urc_bt/bt_fsm.hpp 라는 전제
include_directories(include)

# -------------------------
# 1) bt_fsm (일반)
# -------------------------
add_executable(bt_fsm
  src/main.cpp
  src/bt_fsm.cpp
)
ament_target_dependencies(bt_fsm
  rclcpp
  geometry_msgs
  std_msgs
  action_msgs
)
target_include_directories(bt_fsm PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

# -------------------------
# 2) bt_fsm_final (final)
# -------------------------
add_executable(bt_fsm_final
  src/main.cpp
  src/bt_fsm_final.cpp
)
ament_target_dependencies(bt_fsm_final
  rclcpp
  geometry_msgs
  std_msgs
  action_msgs
)
target_include_directories(bt_fsm_final PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

# 설치
install(TARGETS
  bt_fsm
  bt_fsm_final
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include/
)

ament_package()

