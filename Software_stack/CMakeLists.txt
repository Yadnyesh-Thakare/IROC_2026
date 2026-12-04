cmake_minimum_required(VERSION 3.10)

# Name of your project
project(OpenCV_Practice)

# 1. FIND OPENCV: This magical line searches your system for OpenCV
find_package(OpenCV REQUIRED)

# 2. INCLUDE HEADERS: Tells the compiler where the .hpp files are
include_directories(${OpenCV_INCLUDE_DIRS})

# 3. CREATE EXECUTABLE: Tells CMake to compile main.cpp into a program named "app"
add_executable(app feature_detection_ORB.cpp)

# 4. LINK LIBRARIES: Attaches the heavy OpenCV binaries to your program
target_link_libraries(app ${OpenCV_LIBS})

# 5. ArUco Drone Alignment target
add_executable(aruco_align droneAlignmentAruco.cpp)
target_link_libraries(aruco_align ${OpenCV_LIBS} pthread rt)