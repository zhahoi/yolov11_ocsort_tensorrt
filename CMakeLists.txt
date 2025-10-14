cmake_minimum_required(VERSION 3.18)
project(yolov11_ocsort LANGUAGES CXX CUDA)

# ------------------ C++ & CUDA 设置 ------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ========== 重要：只编译你实际使用的 GPU 架构 ==========
# 根据你的 GPU 型号选择对应的架构编号：
# GTX 1060/1070/1080: 61
# GTX 1080 Ti: 61
# RTX 2060/2070/2080: 75
# RTX 2080 Ti / Titan RTX: 75
# RTX 3060/3070/3080/3090: 86
# RTX 4060/4070/4080/4090: 89
# Tesla V100: 70
# Tesla T4: 75
# A100: 80
# H100: 90

# 方法1: 自动检测 GPU 架构（推荐）
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # 尝试自动检测
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE GPU_ARCH_OUTPUT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    
    if(GPU_ARCH_OUTPUT)
        string(REPLACE "." "" GPU_ARCH "${GPU_ARCH_OUTPUT}")
        string(STRIP "${GPU_ARCH}" GPU_ARCH)
        set(CMAKE_CUDA_ARCHITECTURES ${GPU_ARCH})
        message(STATUS "Auto-detected GPU architecture: ${GPU_ARCH}")
    else()
        # 如果检测失败，使用默认值（根据你的GPU修改）
        set(CMAKE_CUDA_ARCHITECTURES 86)
        message(STATUS "Using default GPU architecture: 86 (RTX 30 series)")
    endif()
endif()

# 方法2: 手动指定（如果自动检测不工作，取消下面的注释）
# set(CMAKE_CUDA_ARCHITECTURES 86)  # 修改为你的 GPU 架构

message(STATUS "Compiling for CUDA architecture: ${CMAKE_CUDA_ARCHITECTURES}")

# CUDA 编译设置
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ------------------ 查找依赖 ------------------
find_package(OpenCV REQUIRED)
find_package(CUDA REQUIRED)
find_package(Eigen3 REQUIRED)

# TensorRT 路径
set(TENSORRT_ROOT /home/dell/CUDA/TensorRT-8.6.1.6)
include_directories(
    ${TENSORRT_ROOT}/include
    ${TENSORRT_ROOT}/include/NvInfer
    ${TENSORRT_ROOT}/include/NvInferPlugin
)

link_directories(${TENSORRT_ROOT}/lib)

# ------------------ Include 目录 ------------------
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/detector/include
    ${CUDA_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIRS}
)

# ------------------ OCSort 跟踪器库 ------------------
add_library(ocsort_tracker STATIC
    src/Association.cpp
    src/KalmanBoxTracker.cpp
    src/KalmanFilter.cpp
    src/lapjv.cpp
    src/OCSort.cpp
    src/Utilities.cpp
)

target_include_directories(ocsort_tracker PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(ocsort_tracker PUBLIC
    ${OpenCV_LIBS}
    Eigen3::Eigen
)

# ------------------ YOLOv11 检测器库（包含CUDA代码）------------------
add_library(yolov11_detector STATIC
    detector/src/yolov11.cpp
    detector/src/preprocess.cu
    detector/src/postprocess.cu
)

set_target_properties(yolov11_detector PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(yolov11_detector PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/detector/include
    ${OpenCV_INCLUDE_DIRS}
    ${CUDA_INCLUDE_DIRS}
)

target_link_libraries(yolov11_detector PUBLIC
    ${OpenCV_LIBS}
    ${CUDA_LIBRARIES}
    cudart
    nvinfer
    nvinfer_plugin
)

# ------------------ 主可执行文件 ------------------
add_executable(${PROJECT_NAME}
    main.cpp
)

set_target_properties(${PROJECT_NAME} PROPERTIES
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# ------------------ 链接所有库 ------------------
target_link_libraries(${PROJECT_NAME} PRIVATE
    yolov11_detector
    ocsort_tracker
    ${OpenCV_LIBS}
    ${CUDA_LIBRARIES}
    nvinfer
    nvinfer_plugin
    cudart
    Eigen3::Eigen
    pthread
)

# ------------------ OpenCV 版本宏 ------------------
if(OpenCV_VERSION VERSION_GREATER_EQUAL 4.7.0)
    target_compile_definitions(${PROJECT_NAME} PRIVATE BATCHED_NMS)
    target_compile_definitions(yolov11_detector PRIVATE BATCHED_NMS)
endif()

# ------------------ 编译选项 ------------------
target_compile_options(${PROJECT_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3>
)

target_compile_options(yolov11_detector PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr --use_fast_math>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)
