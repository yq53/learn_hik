cmake_minimum_required(VERSION 3.27)
project(TensorRT_Demo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(TensorRT-Enterprise CONFIG REQUIRED) # 查找 TensorRT 11.5
find_package(CUDAToolkit REQUIRED) # 查找 CUDA Toolkit
find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)
find_package(yaml-cpp REQUIRED)

# 兼容不同版本 yaml-cpp 的 CMake Target 名称
if(TARGET yaml-cpp::yaml-cpp)
    set(HIK_YAML_CPP_TARGET yaml-cpp::yaml-cpp)
elseif(TARGET yaml-cpp)
    set(HIK_YAML_CPP_TARGET yaml-cpp)
else()
    message(FATAL_ERROR "yaml-cpp target not found")
endif()

# 引入海康相机驱动模块
add_subdirectory(
    ${CMAKE_CURRENT_SOURCE_DIR}/../hik_camera
    ${CMAKE_CURRENT_BINARY_DIR}/hik_camera
)

# ========== inspect_engine ==========
# Engine 信息检查程序
add_executable(inspect_engine demo/inspect_engine.cpp)

# 链接 TensorRT Runtime
target_link_libraries(inspect_engine PRIVATE
    TRT::tensorrt
    CUDA::cudart
)

target_compile_options(inspect_engine PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

# ========== test_device_buffer ==========
add_executable(test_device_buffer demo/test_device_buffer.cpp)

target_include_directories(test_device_buffer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_device_buffer PRIVATE
    CUDA::cudart
)

# ========== test_cuda_stream ==========
add_executable(test_cuda_stream demo/test_cuda_stream.cpp)

target_include_directories(test_cuda_stream PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_cuda_stream PRIVATE
    CUDA::cudart
)

# ========== test_trt_model ==========
add_executable(test_trt_model demo/test_trt_model.cpp)

target_include_directories(test_trt_model PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_trt_model PRIVATE
    CUDA::cudart
    nvinfer
)

# ========== test_inference ==========
add_executable(test_inference demo/test_inference.cpp)

target_include_directories(test_inference PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_inference PRIVATE
    CUDA::cudart
    nvinfer
)

# ========== test_preprocess ==========
add_executable(test_preprocess demo/test_preprocess.cpp)

target_link_libraries(test_preprocess PRIVATE
    ${OpenCV_LIBS}
)

# ========== test_image_inference ==========
add_executable(test_image_inference demo/test_image_inference.cpp)

target_include_directories(test_image_inference PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_image_inference PRIVATE
    ${OpenCV_LIBS}
    CUDA::cudart
    nvinfer
)

# ========== test_image_preprocessor ==========
add_executable(test_image_preprocessor demo/test_image_preprocessor.cpp)

target_include_directories(test_image_preprocessor PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_image_preprocessor PRIVATE
    ${OpenCV_LIBS}
    CUDA::cudart
    nvinfer
)

# ========== test_image_postpreprocessor ==========
add_executable(test_image_postpreprocessor demo/test_image_postpreprocessor.cpp)

target_include_directories(test_image_postpreprocessor PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_image_postpreprocessor PRIVATE
    ${OpenCV_LIBS}
    CUDA::cudart
    nvinfer
)

# ========== test_yolo ==========
add_executable(test_yolo demo/test_yolo.cpp)

target_include_directories(test_yolo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(test_yolo PRIVATE
    ${OpenCV_LIBS}
    CUDA::cudart
    TRT::tensorrt
)

target_compile_options(test_yolo PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

# ========== live_yolo_demo ==========
add_executable(
    live_yolo_demo
    demo/live_yolo_demo.cpp
)

target_include_directories(live_yolo_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(live_yolo_demo PRIVATE
    hik_camera
    TRT::tensorrt
    CUDA::cudart
    Threads::Threads
    ${HIK_YAML_CPP_TARGET}
)

target_compile_options(live_yolo_demo PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

# 宏定义，读取项目根目录
target_compile_definitions(live_yolo_demo PRIVATE
    HIK_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/.."
)