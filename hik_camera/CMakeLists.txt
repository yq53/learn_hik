find_package(OpenCV REQUIRED)

# 创建纯头文件接口库
add_library(hik_camera INTERFACE)

# 头文件搜索路径
target_include_directories(hik_camera INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    /opt/MVS/include
    ${OpenCV_INCLUDE_DIRS}
)

# 链接库依赖
target_link_libraries(hik_camera INTERFACE
    /opt/MVS/lib/64/libMvCameraControl.so
    ${OpenCV_LIBS}
)