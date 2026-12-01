cmake_minimum_required(VERSION 3.16)
project(DEMO LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenCV REQUIRED)

# 引入相机驱动模块
add_subdirectory(
    ../hik_camera
    ${CMAKE_CURRENT_BINARY_DIR}/hik_camera
)

# ========== enumDemo ==========
add_executable(enumDemo src/enumDeviceDemo.cpp)

# 海康 SDK 头文件
target_include_directories(enumDemo PRIVATE
    /opt/MVS/include
)

# 海康 SDK 动态链接库
target_link_libraries(enumDemo PRIVATE
    /opt/MVS/lib/64/libMvCameraControl.so
)

# ========== handleDemo ==========
add_executable(handleDemo src/handleDemo.cpp)

target_include_directories(handleDemo PRIVATE
    /opt/MVS/include
)

target_link_libraries(handleDemo PRIVATE
    /opt/MVS/lib/64/libMvCameraControl.so
)

# ========== classDemo ==========
add_executable(classDemo src/classDemo.cpp)

target_include_directories(classDemo PRIVATE
    /opt/MVS/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(classDemo PRIVATE
    /opt/MVS/lib/64/libMvCameraControl.so
    ${OpenCV_LIBS}
)

# ========== grabImgDemo ==========
add_executable(grabImgDemo src/grabImgDemo.cpp)

target_include_directories(grabImgDemo PRIVATE
    /opt/MVS/include
)

target_link_libraries(grabImgDemo PRIVATE
    /opt/MVS/lib/64/libMvCameraControl.so
)

# ========== opencvDemo ==========
add_executable(opencvDemo src/opencvDemo.cpp)

target_include_directories(opencvDemo PRIVATE
    /opt/MVS/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(opencvDemo PRIVATE
    /opt/MVS/lib/64/libMvCameraControl.so
    ${OpenCV_LIBS}
)

# ========== driverDemo ==========
add_executable(driverDemo src/driverDemo.cpp)

target_link_libraries(driverDemo PRIVATE 
    hik_camera
)

# ========== cameraStreamDemo ==========
add_executable(cameraStreamDemo src/cameraStreamDemo.cpp)

target_link_libraries(cameraStreamDemo PRIVATE
    hik_camera
)