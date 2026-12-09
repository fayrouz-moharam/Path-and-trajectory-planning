cmake_minimum_required(VERSION 3.8)
project(apex_planning_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

# .msg file -> Python + C++ message code
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ReferenceTrajectory.msg"
  "msg/PlanningStatus.msg"
  DEPENDENCIES std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
