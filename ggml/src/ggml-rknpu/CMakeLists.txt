# Rockchip RKNPU2 (RK3576 / RK3588 等) 后端构建脚本

# 1. 查找 RKNN 矩阵乘头文件 rknn_matmul_api.h 所在的目录
#    优先去用户传入的 GGML_RKNPU_SDK_DIR 下找，找不到再去系统默认路径兜底
find_path(RKNPU_INCLUDE_DIR
    NAMES rknn_matmul_api.h
    HINTS
        "${GGML_RKNPU_SDK_DIR}/include"
        "${GGML_RKNPU_SDK_DIR}"
        /usr/include
        /usr/local/include
)

# 2. 查找 RKNN 运行时动态库 librknnrt.so 的完整路径
#    find_library 会自动给名字 "rknnrt" 补上前缀 lib 和后缀 .so
find_library(RKNPU_LIBRARY
    NAMES rknnrt
    HINTS
        "${GGML_RKNPU_SDK_DIR}/lib"
        "${GGML_RKNPU_SDK_DIR}/lib64"
        "${GGML_RKNPU_SDK_DIR}"
        /usr/lib
        /usr/lib/aarch64-linux-gnu
        /usr/local/lib
)

# 3. 强校验：头文件或动态库缺任何一个就直接报错中止，并给出清晰提示
if (NOT RKNPU_INCLUDE_DIR)
    message(FATAL_ERROR
        "RKNPU: 找不到 rknn_matmul_api.h！请通过 -DGGML_RKNPU_SDK_DIR=/path/to/rknpu2 指定 SDK 目录。"
    )
endif()

if (NOT RKNPU_LIBRARY)
    message(FATAL_ERROR
        "RKNPU: 找不到 librknnrt.so！请通过 -DGGML_RKNPU_SDK_DIR=/path/to/rknpu2 指定 SDK 目录。"
    )
endif()

message(STATUS "RKNPU found include: ${RKNPU_INCLUDE_DIR}")
message(STATUS "RKNPU found library: ${RKNPU_LIBRARY}")

# 4. 使用 ggml 官方封装函数，把 ggml-rknpu.cpp 编译成后端库 target "ggml-rknpu"
#    它内部会自动帮我们把 ggml-rknpu 链接进顶层的 ggml 库
ggml_add_backend_library(ggml-rknpu
    ggml-rknpu.cpp
)

# 5. 给 "ggml-rknpu" 这个编译目标挂上头文件搜索路径(-I)和要链接的动态库(-l)
target_include_directories(ggml-rknpu SYSTEM PRIVATE ${RKNPU_INCLUDE_DIR})
target_link_libraries(ggml-rknpu PRIVATE ${RKNPU_LIBRARY})
