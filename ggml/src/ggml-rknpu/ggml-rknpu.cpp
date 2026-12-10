// Rockchip RKNPU2 (RK3576) 后端实现
// 当前版本：Milestone 1 - 第 1 步（空壳通路版）
// 目标：打通 CMake 编译、librknnrt.so 链接、ggml 三层虚表注册与板端硬件自检，
//       确认框架通路 100% 正常后，再填入真正的 Q4_0 -> W4A16 矩阵乘算子。

#include "ggml-rknpu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include "rknn_matmul_api.h"

#include <cstring>

// ============================================================================
// 第一部分：后端上下文(context) 与 NPU 硬件自检
// ============================================================================

struct ggml_backend_rknpu_context {
    // 硬件自检结果：true 表示 librknnrt.so 与内核 NPU 驱动工作正常
    bool hardware_ready = false;
};

// 用一个极小的 1x32x16 W4A16 矩阵乘上下文，测试 RKNN 运行时与驱动是否就绪。
// 同时也会让链接器真正保留对 librknnrt.so 的依赖，验证交叉链接完全成功。
static bool rknpu_probe_hardware(void) {
    rknn_matmul_info info;
    std::memset(&info, 0, sizeof(info));

    info.M             = 1;
    info.K             = 32;
    info.N             = 16;
    info.type          = RKNN_FLOAT16_MM_INT4_TO_FLOAT16;
    info.B_layout      = RKNN_MM_LAYOUT_NATIVE;
    info.B_quant_type  = RKNN_QUANT_TYPE_PER_GROUP_SYM;
    info.AC_layout     = RKNN_MM_LAYOUT_NATIVE;
    info.AC_quant_type = RKNN_QUANT_TYPE_PER_LAYER_SYM;
    info.group_size    = 32;

    rknn_matmul_ctx    test_ctx = 0;
    rknn_matmul_io_attr io_attr;
    std::memset(&io_attr, 0, sizeof(io_attr));

    int ret = rknn_matmul_create(&test_ctx, &info, &io_attr);
    if (ret != RKNN_SUCC) {
        GGML_LOG_ERROR("%s: rknn_matmul_create self-check failed (ret=%d)\n", __func__, ret);
        return false;
    }

    GGML_LOG_INFO(
        "%s: RK3576 NPU W4A16(gs=32) self-check PASSED (B_size=%u, B_dims=[%u,%u,%u,%u])\n",
        __func__,
        io_attr.B.size,
        io_attr.B.dims[0],
        io_attr.B.dims[1],
        io_attr.B.dims[2],
        io_attr.B.dims[3]
    );

    rknn_matmul_destroy(test_ctx);
    return true;
}

// ============================================================================
// 第二部分：第 3 层 —— 后端实例接口 (ggml_backend_i)
// 负责管理后端生命周期，以及真正执行计算图 (graph_compute)
// ============================================================================

static const char * ggml_backend_rknpu_get_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "RKNPU";
}

static void ggml_backend_rknpu_free(ggml_backend_t backend) {
    ggml_backend_rknpu_context * ctx = (ggml_backend_rknpu_context *) backend->context;
    delete ctx;
    delete backend;
}

static enum ggml_status ggml_backend_rknpu_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_UNUSED(backend);

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        switch (node->op) {
            // 这 5 个算子只改张量元数据(shape/stride)，不动数据，直接跳过即可
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;

            default:
                GGML_ABORT("%s: unsupported op %s\n", __func__, ggml_op_desc(node));
        }
    }

    return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i ggml_backend_rknpu_i = {
    /* .get_name                = */ ggml_backend_rknpu_get_name,
    /* .free                    = */ ggml_backend_rknpu_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_rknpu_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

// 16 字节全球唯一 ID，用于 ggml_backend_is_rknpu() 识别后端身份
static ggml_guid_t ggml_backend_rknpu_guid(void) {
    static ggml_guid guid = {
        0x52, 0x4b, 0x33, 0x35, 0x37, 0x36, 0x4e, 0x50,
        0x55, 0x2d, 0x47, 0x47, 0x4d, 0x4c, 0x01, 0x01
    };
    return &guid;
}

ggml_backend_t ggml_backend_rknpu_init(void) {
    ggml_backend_rknpu_context * ctx = new ggml_backend_rknpu_context;
    ctx->hardware_ready = rknpu_probe_hardware();

    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_rknpu_guid(),
        /* .iface   = */ ggml_backend_rknpu_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_rknpu_reg(), 0),
        /* .context = */ ctx,
    };

    return backend;
}

bool ggml_backend_is_rknpu(ggml_backend_t backend) {
    if (backend == NULL) {
        return false;
    }
    return ggml_guid_matches(backend->guid, ggml_backend_rknpu_guid());
}

// ============================================================================
// 第三部分：第 2 层 —— 设备描述接口 (ggml_backend_device_i)
// 告诉 ggml 框架“我是什么类型的设备、用哪块内存、支持哪些算子”
// ============================================================================

static const char * ggml_backend_rknpu_device_get_name(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "RKNPU";
}

static const char * ggml_backend_rknpu_device_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "Rockchip RKNPU2 (RK3576)";
}

static void ggml_backend_rknpu_device_get_memory(ggml_backend_dev_t dev, size_t * free_bytes, size_t * total_bytes) {
    GGML_UNUSED(dev);
    // UMA 统一内存架构，现阶段复用宿主 CPU 内存，暂不上报独立显存
    *free_bytes  = 0;
    *total_bytes = 0;
}

static enum ggml_backend_dev_type ggml_backend_rknpu_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    // ACCEL 表示“与 CPU 共享主存的协处理器加速器”（同 BLAS 后端）
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_rknpu_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_rknpu_device_get_name(dev);
    props->description = ggml_backend_rknpu_device_get_description(dev);
    props->type        = ggml_backend_rknpu_device_get_type(dev);
    ggml_backend_rknpu_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_rknpu_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(dev);
    GGML_UNUSED(params);
    return ggml_backend_rknpu_init();
}

static ggml_backend_buffer_type_t ggml_backend_rknpu_device_get_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    // M1 阶段直接复用 CPU 宿主内存缓冲，省去多余拷贝并直接兼容 mmap
    return ggml_backend_cpu_buffer_type();
}

static ggml_backend_buffer_t ggml_backend_rknpu_device_buffer_from_host_ptr(
    ggml_backend_dev_t dev,
    void * ptr,
    size_t size,
    size_t max_tensor_size
) {
    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

static bool ggml_backend_rknpu_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);

    // 通路验证阶段：只放行零开销元信息算子，其它算子(包括 MUL_MAT)暂交回 CPU
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        default:
            return false;
    }
}

static bool ggml_backend_rknpu_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return ggml_backend_buft_is_host(buft);
}

static const struct ggml_backend_device_i ggml_backend_rknpu_device_i = {
    /* .get_name             = */ ggml_backend_rknpu_device_get_name,
    /* .get_description      = */ ggml_backend_rknpu_device_get_description,
    /* .get_memory           = */ ggml_backend_rknpu_device_get_memory,
    /* .get_type             = */ ggml_backend_rknpu_device_get_type,
    /* .get_props            = */ ggml_backend_rknpu_device_get_props,
    /* .init_backend         = */ ggml_backend_rknpu_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_rknpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_rknpu_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_rknpu_device_supports_op,
    /* .supports_buft        = */ ggml_backend_rknpu_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// ============================================================================
// 第四部分：第 1 层 —— 后端注册表接口 (ggml_backend_reg_i)
// 供 ggml-backend-reg.cpp 在程序启动时枚举设备
// ============================================================================

static const char * ggml_backend_rknpu_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "RKNPU";
}

static size_t ggml_backend_rknpu_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return 1;
}

static ggml_backend_dev_t ggml_backend_rknpu_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    static ggml_backend_device ggml_backend_rknpu_device = {
        /* .iface   = */ ggml_backend_rknpu_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &ggml_backend_rknpu_device;
}

static void * ggml_backend_rknpu_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    GGML_UNUSED(name);
    return NULL;
}

static const struct ggml_backend_reg_i ggml_backend_rknpu_reg_i = {
    /* .get_name         = */ ggml_backend_rknpu_reg_get_name,
    /* .get_device_count = */ ggml_backend_rknpu_reg_get_device_count,
    /* .get_device       = */ ggml_backend_rknpu_reg_get_device,
    /* .get_proc_address = */ ggml_backend_rknpu_reg_get_proc_address,
};

ggml_backend_reg_t ggml_backend_rknpu_reg(void) {
    static struct ggml_backend_reg rknpu_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rknpu_reg_i,
        /* .context     = */ NULL,
    };

    return &rknpu_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_rknpu_reg)
