#pragma once

#include "ggml.h"
#include "ggml-backend.h"

// 用 extern "C" 包裹，保证 C++ 编出来的函数符号不发生名字修饰(name mangling)，
// 这样纯 C 代码和外部调用者都能直接链接到这三个入口函数。
#ifdef __cplusplus
extern "C" {
#endif

// 1. 创建一个 RKNPU 后端实例（分配内部 context，绑定到 RKNPU 设备）
GGML_BACKEND_API ggml_backend_t ggml_backend_rknpu_init(void);

// 2. 判断一个通用后端句柄是不是 RKNPU 后端（通过对比唯一 GUID 实现）
GGML_BACKEND_API bool ggml_backend_is_rknpu(ggml_backend_t backend);

// 3. 返回 RKNPU 后端的“注册表身份证”（由 ggml-backend-reg.cpp 启动时登记）
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rknpu_reg(void);

#ifdef __cplusplus
}
#endif
