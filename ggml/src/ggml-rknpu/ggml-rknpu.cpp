// Rockchip RKNPU2 (RK3576) 后端实现
// 当前版本：Milestone 1 - 第 1 步（空壳通路版）
// 目标：打通 CMake 编译、librknnrt.so 链接、ggml 三层虚表注册与板端硬件自检，
//       确认框架通路 100% 正常后，再填入真正的 Q4_0 -> W4A16 矩阵乘算子。

#include "ggml-rknpu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include "rknn_matmul_api.h"

#include <cstdint>
#include <cstring>
#include <vector>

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
// 第一部分（续）：数据格式与硬件排布转换三件套
//   1. 权重 B：ggml block_q4_0 [N, K] -> RKNN 普通 4-bit 打包 [K, N] + scales [K/32, N]
//   2. 激活 A：ggml FP32 [M, K]       -> RKNN Native FP16 [K/subK, M, subK]
//   3. 输出 C：RKNN Native FP16 [N/subN, M, subN] -> ggml FP32 [M, N]
// ============================================================================

// 转换 1：把 ggml 的 Q4_0 权重平面 [N, K] 转换成 RKNN 所需的两样输入：
//   - dst_b_packed_4bit : [K, N] 的紧凑 4-bit 权重（每相邻 2 个占 1 字节）
//   - dst_scales_kn     : [K/32, N] 的分组缩放因子
// 实现上严格分成“直白两步”，与动画演示一一对应，零烧脑：
//   步骤 A：拆开每个 block_q4_0，转置填进临时二维表 b_int8_kn[k, n]（同时转置 scales）
//   步骤 B：顺着 b_int8_kn 把每相邻 2 个 4-bit 拼成 1 字节
static void rknpu_unpack_q4_0_to_normal_b_and_scales(
    const block_q4_0 * src_blocks,
    int64_t            K,
    int64_t            N,
    int8_t *           dst_b_packed_4bit,
    float *            dst_scales_kn
) {
    const int64_t num_groups = K / QK4_0;

    // 临时二维表 b_int8_kn[K, N]：每个格子里干干净净存 1 个有符号整数 (-8..+7)
    std::vector<int8_t> b_int8_kn((size_t) (K * N));

    // ---- 步骤 A：拆解 ggml 的 block_q4_0，并转置写进 b_int8_kn[k, n] 与 scales[g, n] ----
    for (int64_t n = 0; n < N; n++) {
        for (int64_t g = 0; g < num_groups; g++) {
            const block_q4_0 & blk = src_blocks[n * num_groups + g];

            // 缩放因子转置存入 [K/32, N]
            dst_scales_kn[g * N + n] = GGML_FP16_TO_FP32(blk.d);

            // 1 个 block 拆出 32 个有符号权重 (-8..+7)，按 [k, n] 放进转置后的表里
            const int64_t k_base = g * QK4_0;
            for (int64_t j = 0; j < QK4_0 / 2; j++) {
                const uint8_t raw_byte = blk.qs[j];
                const int8_t  w_first  = (int8_t) (raw_byte & 0x0F) - 8; // 前半段 w[0..15]
                const int8_t  w_second = (int8_t) (raw_byte >> 4)   - 8; // 后半段 w[16..31]

                b_int8_kn[(k_base + j) * N + n]              = w_first;
                b_int8_kn[(k_base + j + QK4_0 / 2) * N + n]  = w_second;
            }
        }
    }

    // ---- 步骤 B：顺着转置后的 [K, N] 表格，每相邻 2 个元素拼成 1 个字节 ----
    const int64_t total_elems = K * N;
    for (int64_t i = 0; i < total_elems; i += 2) {
        const uint8_t lo = (uint8_t) b_int8_kn[i + 0] & 0x0F; // 偶数下标放低 4 位
        const uint8_t hi = (uint8_t) b_int8_kn[i + 1] & 0x0F; // 奇数下标放高 4 位
        dst_b_packed_4bit[i / 2] = (int8_t) (lo | (hi << 4));
    }
}

// 转换 2：将激活矩阵 A 从 ggml 普通行主序 FP32 [M, K]，
//        转成 FP16 并按 RK3576 Native 硬件分块 [K / sub_k, M, sub_k] 写入 NPU DMA 内存
static void rknpu_pack_a_f32_to_native_fp16(
    const float * src_a_f32,
    int64_t       M,
    int64_t       K,
    int64_t       sub_k,
    ggml_fp16_t * dst_a_native
) {
    const int64_t num_k_blocks = K / sub_k;

    for (int64_t k_block = 0; k_block < num_k_blocks; k_block++) {
        for (int64_t m = 0; m < M; m++) {
            const float * src_seg = src_a_f32 + m * K + k_block * sub_k;
            ggml_fp16_t * dst_seg = dst_a_native + (k_block * M + m) * sub_k;

            for (int64_t kk = 0; kk < sub_k; kk++) {
                dst_seg[kk] = GGML_FP32_TO_FP16(src_seg[kk]);
            }
        }
    }
}

// 转换 3：将 NPU 算出的输出矩阵 C 从 Native 硬件分块 FP16 [N / sub_n, M, sub_n]，
//        解包并转回 FP32，按普通行主序 [M, N] 写回 ggml 的输出张量 dst
static void rknpu_unpack_c_native_fp16_to_f32(
    const ggml_fp16_t * src_c_native,
    int64_t             M,
    int64_t             N,
    int64_t             sub_n,
    float *             dst_c_f32
) {
    const int64_t num_n_blocks = N / sub_n;

    for (int64_t n_block = 0; n_block < num_n_blocks; n_block++) {
        for (int64_t m = 0; m < M; m++) {
            const ggml_fp16_t * src_seg = src_c_native + (n_block * M + m) * sub_n;
            float *             dst_seg = dst_c_f32 + m * N + n_block * sub_n;

            for (int64_t nn = 0; nn < sub_n; nn++) {
                dst_seg[nn] = GGML_FP16_TO_FP32(src_seg[nn]);
            }
        }
    }
}

// ============================================================================
// 第一部分（续）：单张二维矩阵乘执行 (rknpu_run_matmul_2d) 与四维广播入口
// ============================================================================

// 执行一张二维矩阵乘：output_f32[M, N] = input_f32[M, K] x weight_q4_0[N, K]^T
// 硬件走 RK3576 W4A16 (PER_GROUP_SYM, group_size=32) -> FP16 输出路径
static void rknpu_run_matmul_2d(
    const block_q4_0 * weight_q4_0,
    const float *      input_f32,
    float *            output_f32,
    int64_t            M,
    int64_t            K,
    int64_t            N
) {
    // 1. 填写 RK3576 W4A16 矩阵乘描述信息并创建 NPU 执行上下文
    rknn_matmul_info info;
    std::memset(&info, 0, sizeof(info));

    info.M             = (int32_t) M;
    info.K             = (int32_t) K;
    info.N             = (int32_t) N;
    info.type          = RKNN_FLOAT16_MM_INT4_TO_FLOAT16; // FP16 激活 x INT4 权重 -> FP16 输出
    info.B_layout      = RKNN_MM_LAYOUT_NATIVE;            // 权重 B 使用硬件分块 [N/16, K/32, 16, 32]
    info.B_quant_type  = RKNN_QUANT_TYPE_PER_GROUP_SYM;    // 按组对称量化（与 Q4_0 一一对应）
    info.AC_layout     = RKNN_MM_LAYOUT_NATIVE;            // PER_GROUP 模式要求 A/C 同步走 Native 排布
    info.AC_quant_type = RKNN_QUANT_TYPE_PER_LAYER_SYM;
    info.group_size    = QK4_0;                            // 32

    rknn_matmul_ctx     matmul_ctx = 0;
    rknn_matmul_io_attr io_attr;
    std::memset(&io_attr, 0, sizeof(io_attr));

    int ret = rknn_matmul_create(&matmul_ctx, &info, &io_attr);
    if (ret != RKNN_SUCC) {
        GGML_ABORT("%s: rknn_matmul_create failed (M=%lld, K=%lld, N=%lld, ret=%d)\n",
                   __func__, (long long) M, (long long) K, (long long) N, ret);
    }

    // 2. 拆解 Q4_0 权重 -> [K, N] 紧凑 4-bit 缓冲 + [K/32, N] 分组缩放因子
    const int64_t num_groups = K / QK4_0;
    std::vector<int8_t> b_packed_normal((size_t) (K * N / 2));
    std::vector<float>  scales_kn((size_t) (num_groups * N));

    rknpu_unpack_q4_0_to_normal_b_and_scales(
        weight_q4_0,
        K,
        N,
        b_packed_normal.data(),
        scales_kn.data()
    );

    // 3. 把 [K/32, N] 缩放因子下发给 NPU 硬件
    rknn_quant_params quant_params;
    std::memset(&quant_params, 0, sizeof(quant_params));
    std::memcpy(quant_params.name, io_attr.B.name, RKNN_MAX_NAME_LEN);
    quant_params.scale     = scales_kn.data();
    quant_params.scale_len = (int32_t) scales_kn.size();

    ret = rknn_matmul_set_quant_params(matmul_ctx, &quant_params);
    if (ret != RKNN_SUCC) {
        rknn_matmul_destroy(matmul_ctx);
        GGML_ABORT("%s: rknn_matmul_set_quant_params failed (ret=%d)\n", __func__, ret);
    }

    // 4. 申请 A / B / C 三块 NPU DMA 共享内存
    rknn_tensor_mem * mem_a = rknn_create_mem(matmul_ctx, io_attr.A.size);
    rknn_tensor_mem * mem_b = rknn_create_mem(matmul_ctx, io_attr.B.size);
    rknn_tensor_mem * mem_c = rknn_create_mem(matmul_ctx, io_attr.C.size);
    if (mem_a == NULL || mem_b == NULL || mem_c == NULL) {
        if (mem_a != NULL) rknn_destroy_mem(matmul_ctx, mem_a);
        if (mem_b != NULL) rknn_destroy_mem(matmul_ctx, mem_b);
        if (mem_c != NULL) rknn_destroy_mem(matmul_ctx, mem_c);
        rknn_matmul_destroy(matmul_ctx);
        GGML_ABORT("%s: rknn_create_mem failed (A=%u, B=%u, C=%u)\n",
                   __func__, io_attr.A.size, io_attr.B.size, io_attr.C.size);
    }

    // 5. 写入输入激活 A（动态读取硬件分块维数 sub_k，不写死魔数）
    const int64_t sub_k = (io_attr.A.n_dims >= 3) ? (int64_t) io_attr.A.dims[2] : K;
    rknpu_pack_a_f32_to_native_fp16(
        input_f32,
        M,
        K,
        sub_k,
        (ggml_fp16_t *) mem_a->virt_addr
    );

    // 6. 调用官方 SDK 函数把普通 [K, N] 4-bit 权重切成 RK3576 硬件砖块写入 mem_b
    ret = rknn_B_normal_layout_to_native_layout(
        b_packed_normal.data(),
        mem_b->virt_addr,
        (int32_t) K,
        (int32_t) N,
        &info
    );
    if (ret != RKNN_SUCC) {
        rknn_destroy_mem(matmul_ctx, mem_a);
        rknn_destroy_mem(matmul_ctx, mem_b);
        rknn_destroy_mem(matmul_ctx, mem_c);
        rknn_matmul_destroy(matmul_ctx);
        GGML_ABORT("%s: rknn_B_normal_layout_to_native_layout failed (ret=%d)\n", __func__, ret);
    }

    // 7. 绑定三块 DMA 缓冲并触发 RK3576 NPU 执行计算
    rknn_matmul_set_io_mem(matmul_ctx, mem_a, &io_attr.A);
    rknn_matmul_set_io_mem(matmul_ctx, mem_b, &io_attr.B);
    rknn_matmul_set_io_mem(matmul_ctx, mem_c, &io_attr.C);

    ret = rknn_matmul_run(matmul_ctx);
    if (ret != RKNN_SUCC) {
        rknn_destroy_mem(matmul_ctx, mem_a);
        rknn_destroy_mem(matmul_ctx, mem_b);
        rknn_destroy_mem(matmul_ctx, mem_c);
        rknn_matmul_destroy(matmul_ctx);
        GGML_ABORT("%s: rknn_matmul_run failed (ret=%d)\n", __func__, ret);
    }

    // 8. 把 NPU 算出的 Native FP16 输出解包并转回 FP32 写回 ggml 的 dst
    const int64_t sub_n = (io_attr.C.n_dims >= 3) ? (int64_t) io_attr.C.dims[2] : N;
    rknpu_unpack_c_native_fp16_to_f32(
        (const ggml_fp16_t *) mem_c->virt_addr,
        M,
        N,
        sub_n,
        output_f32
    );

    // 9. 释放本次 DMA 内存与上下文（M2 会引入权重常驻缓存，避免每步重复创建）
    rknn_destroy_mem(matmul_ctx, mem_a);
    rknn_destroy_mem(matmul_ctx, mem_b);
    rknn_destroy_mem(matmul_ctx, mem_c);
    rknn_matmul_destroy(matmul_ctx);
}

// ggml MUL_MAT 算子总入口：处理高维广播(Batch / GQA)，逐平面调用二维 NPU 矩阵乘
static void ggml_backend_rknpu_mul_mat(ggml_backend_rknpu_context * ctx, struct ggml_tensor * dst) {
    GGML_UNUSED(ctx);

    const struct ggml_tensor * src0 = dst->src[0]; // 权重 Q4_0: [K, N, ne02, ne03]
    const struct ggml_tensor * src1 = dst->src[1]; // 激活 F32 : [K, M, ne12, ne13]

    // 展开官方标准宏，自动提取 ne00..ne03, nb00..nb03, ne10..ne13, nb10..nb13, ne0..ne3, nb0..nb3
    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t K = ne00;
    const int64_t N = ne01;
    const int64_t M = ne11;

    // 计算第 2 维、第 3 维的广播复用倍数（如多个 Query 头共享同一组权重平面）
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    for (int64_t i13 = 0; i13 < ne13; i13++) {
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            const int64_t i03 = i13 / r3;
            const int64_t i02 = i12 / r2;

            const block_q4_0 * weight_plane = (const block_q4_0 *) ((const char *) src0->data + i02 * nb02 + i03 * nb03);
            const float *      input_plane  = (const float *)      ((const char *) src1->data + i12 * nb12 + i13 * nb13);
            float *            output_plane = (float *)            ((char *)       dst->data  + i12 * nb2  + i13 * nb3);

            rknpu_run_matmul_2d(weight_plane, input_plane, output_plane, M, K, N);
        }
    }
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
    ggml_backend_rknpu_context * ctx = (ggml_backend_rknpu_context *) backend->context;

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

            case GGML_OP_MUL_MAT:
                ggml_backend_rknpu_mul_mat(ctx, node);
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

// RK3576 W4A16 (PER_GROUP_SYM, group_size=32) 的硬件形状限制（Milestone 1 单段范围）
static constexpr int64_t RKNPU_W4A16_GROUP_SIZE = 32;   // K 必须对齐到量化分组大小 32
static constexpr int64_t RKNPU_W4A16_N_ALIGN    = 16;   // N 必须对齐到 RK3576 硬件分块 subN=16
static constexpr int64_t RKNPU_M1_MAX_M         = 512;  // 单次送进 NPU 的最大 token/batch 数
static constexpr int64_t RKNPU_M1_MAX_K         = 4096; // RK3576 单段 K 上限（K>4096 在 M2 分段累加）
static constexpr int64_t RKNPU_M1_MAX_N         = 4096; // M1 单段输出通道上限（控制 2GB 内存峰值）

// 判断一个 GGML_OP_MUL_MAT 节点能否安全卸载到 RK3576 NPU 执行
static bool rknpu_supports_mul_mat(const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0]; // 权重张量：[K, N_out, ne02, ne03]
    const struct ggml_tensor * src1 = op->src[1]; // 激活张量：[K, M_batch, ne12, ne13]

    // 1. 排除带外部缩放因子或 Hadamard 特殊提示的矩阵乘（与 ggml-blas 保持一致）
    if (ggml_get_src_scale(op, 0) != NULL) {
        return false;
    }
    if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }

    // 2. 数据类型检查：M1 首发只接 Q4_0 权重 x F32 激活 -> F32 输出
    if (src0->type != GGML_TYPE_Q4_0) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->type != GGML_TYPE_F32) {
        return false;
    }

    // 3. 内存连续性检查：跳过带步长切片或转置视图的非常规布局，交回 CPU 兜底
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    // 4. 维度映射（ggml 坐标 -> RKNN C[M, N] = A[M, K] x B[K, N]）：
    //    K = 内积维度, N = 输出通道数(权重行数), M = token/batch 数
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];

    if (M < 1 || M > RKNPU_M1_MAX_M) {
        return false;
    }
    if (K < RKNPU_W4A16_GROUP_SIZE || K > RKNPU_M1_MAX_K || (K % RKNPU_W4A16_GROUP_SIZE) != 0) {
        return false;
    }
    if (N < RKNPU_W4A16_N_ALIGN || N > RKNPU_M1_MAX_N || (N % RKNPU_W4A16_N_ALIGN) != 0) {
        return false;
    }

    return true;
}

static bool ggml_backend_rknpu_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);

    switch (op->op) {
        // 零开销元信息算子：直接放行，避免把计算图无故切碎
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        // 矩阵乘：检查是否满足 RK3576 W4A16 (PER_GROUP=32) 硬件约束
        case GGML_OP_MUL_MAT:
            return rknpu_supports_mul_mat(op);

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
