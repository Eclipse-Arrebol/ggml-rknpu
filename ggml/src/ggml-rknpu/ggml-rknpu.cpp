// Rockchip RKNPU2 (RK3576) 后端实现
// 当前版本：Milestone 1 - 第 1 步（空壳通路版）
// 目标：打通 CMake 编译、librknnrt.so 链接、ggml 三层虚表注册与板端硬件自检，
//       确认框架通路 100% 正常后，再填入真正的 Q4_0 -> W4A16 矩阵乘算子。

#include "ggml-rknpu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include "rknn_matmul_api.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

// ============================================================================
// 第一部分：二级常驻缓存（形状上下文池 + 权重 DMA 缓存）与共享工作区 (Milestone 2)
//
// 为什么拆成“二级缓存”而不是“每层权重各自持有一个 rknn_matmul_ctx”？
//   真机实测 /proc/self/fd 发现：
//     - 每创建 1 个 5 档 dynamic_shape 的 rknn_matmul_ctx 会占用 7 个 DRM DMA-BUF fd；
//     - 每申请 1 块 mem_b 仅占用 1 个 fd；
//     - Qwen2.5-0.5B 有 168 层权重，如果每层各持 1 个 ctx，需要 168*8=1344 fd，
//       直接撞穿 Linux 默认 ulimit -n = 1024 (errno=24 EMFILE: Too many open files)！
//   但 24 层 Transformer 里所有层的 (K, N) 形状只有 4 种！
//   拆成两级后：
//     - 第 1 级 shape_cache  按 (K, N) 复用 rknn_matmul_ctx（全模型仅 ~4 个 -> 28 fd！）
//     - 第 2 级 weight_cache 按 (data_ptr, K, N) 常驻 mem_b 与 scales（168 层 -> 168 fd！）
//   总计仅 ~196 fd，fd 消耗直降 7 倍，冷启动快 40 倍，零修改系统 ulimit 稳跑全模型！
// ============================================================================

// RK3576 W4A16 (PER_GROUP_SYM, gs=32 -> FP16) 硬件参数与双看门狗阈值
static constexpr int64_t RKNPU_W4A16_GROUP_SIZE  = 32;
static constexpr int64_t RKNPU_W4A16_N_ALIGN     = 16;
static constexpr int64_t RKNPU_MAX_K             = 10240;
static constexpr int64_t RKNPU_MAX_N             = 10240;
static constexpr int     RKNPU_NUM_M_BUCKETS     = 5;
static constexpr int32_t RKNPU_M_BUCKETS[RKNPU_NUM_M_BUCKETS] = { 1, 8, 32, 64, 128 };
static constexpr int64_t RKNPU_MAX_BUCKET_M      = 128;

// 共享 A/C 工作区：128 * 10240 * 2B = 2.5 MB，全模型共用 1 套 A + C（共 5 MB）
static constexpr size_t  RKNPU_SHARED_AC_BYTES   = (size_t) (RKNPU_MAX_BUCKET_M * RKNPU_MAX_K * sizeof(uint16_t));

// 双看门狗上限：同时锁死“物理内存 (512 MB)”与“内核 DRM 文件描述符数量 (< 500 fd << 1024)”
static constexpr size_t  RKNPU_CACHE_MAX_BYTES   = 512ULL * 1024ULL * 1024ULL;
static constexpr size_t  RKNPU_MAX_SHAPE_CTXS    = 32;  // 最多 32 种 (K, N) 形状 (~224 fd)
static constexpr size_t  RKNPU_MAX_WEIGHT_ENTRIES = 256; // 最多 256 层常驻权重 (~256 fd，足够完整装下 Qwen2.5-0.5B/1.5B)

// ---- 第 1 级 Key & 条目：形状上下文池 (K, N) -> rknn_matmul_ctx ----
struct rknpu_shape_key {
    int64_t K;
    int64_t N;

    bool operator==(const rknpu_shape_key & other) const {
        return K == other.K && N == other.N;
    }
};

struct rknpu_shape_key_hash {
    size_t operator()(const rknpu_shape_key & key) const {
        return std::hash<int64_t>{}(key.K) ^ (std::hash<int64_t>{}(key.N) * 0x9e3779b97f4a7c15ULL);
    }
};

struct rknpu_shape_entry {
    rknn_matmul_ctx     ctx = 0;
    rknn_matmul_shape   shapes[RKNPU_NUM_M_BUCKETS];
    rknn_matmul_io_attr io_attrs[RKNPU_NUM_M_BUCKETS];
    const void *        last_weight_ptr = NULL; // 记录上次绑定到本 ctx 的权重，连续命中时可跳过 set_quant_params
    uint64_t            last_weight_fp  = 0;
    uint64_t            last_used_step  = 0;
};

// ---- 第 2 级 Key & 条目：权重 DMA 缓存 (data_ptr, K, N) -> { mem_b, scales_kn } ----
struct rknpu_weight_key {
    const void * data_ptr;
    int64_t      K;
    int64_t      N;

    bool operator==(const rknpu_weight_key & other) const {
        return data_ptr == other.data_ptr && K == other.K && N == other.N;
    }
};

struct rknpu_weight_key_hash {
    size_t operator()(const rknpu_weight_key & key) const {
        size_t h1 = std::hash<const void *>{}(key.data_ptr);
        size_t h2 = std::hash<int64_t>{}(key.K);
        size_t h3 = std::hash<int64_t>{}(key.N);
        return h1 ^ (h2 * 0x9e3779b97f4a7c15ULL) ^ (h3 * 0xbf58476d1ce4e5b9ULL);
    }
};

struct rknpu_weight_entry {
    rknn_matmul_ctx    owner_ctx = 0;      // 创建 mem_b 所属的 shape_entry->ctx，避免跨 ctx 释放/复用 DMA-BUF fd 触发 IOMMU 故障
    rknn_tensor_mem *  mem_b = NULL;       // 归属 owner_ctx 的常驻 DMA 权重缓冲（仅占 1 个 fd！）
    size_t             b_bytes = 0;
    std::vector<float> scales_kn;          // 已转置好的 [K/32, N] 分组缩放因子
    uint64_t           fingerprint = 0;    // 抽样指纹，防止 malloc 地址复用命中脏权重
    uint64_t           last_used_step = 0; // LRU 逻辑时钟
};

// 后端总上下文
struct ggml_backend_rknpu_context {
    bool hardware_ready = false;

    // 锚点上下文：统一托管 shared_mem_a / shared_mem_c 及所有常驻权重 mem_b 的 DMA 内存生命周期
    rknn_matmul_ctx   anchor_ctx    = 0;
    rknn_tensor_mem * shared_mem_a  = NULL;
    rknn_tensor_mem * shared_mem_c  = NULL;

    // 第 1 级缓存：形状上下文池 (K, N) -> rknn_matmul_ctx
    std::unordered_map<rknpu_shape_key, rknpu_shape_entry *, rknpu_shape_key_hash> shape_cache;

    // 第 2 级缓存：权重常驻缓冲 (data_ptr, K, N) -> { mem_b, scales_kn }
    std::unordered_map<rknpu_weight_key, rknpu_weight_entry *, rknpu_weight_key_hash> weight_cache;

    size_t   cached_b_bytes = 0;
    uint64_t access_step    = 0;
    uint64_t cache_hits     = 0;
    uint64_t cache_misses   = 0;
};

// 极速抽样指纹（耗时 < 100 纳秒）：头/中/尾均匀抽 16 点算 FNV-1a，防地址复用脏命中
static uint64_t rknpu_compute_weight_fingerprint(const void * data, size_t nbytes) {
    const uint8_t * bytes = (const uint8_t *) data;
    uint64_t hash = 14695981039346656037ULL;

    const size_t sample_count = 16;
    for (size_t s = 0; s < sample_count; s++) {
        size_t offset = (nbytes > 8) ? ((s * (nbytes - 8)) / (sample_count - 1)) : 0;
        size_t len    = (offset + 8 <= nbytes) ? 8 : (nbytes - offset);
        for (size_t i = 0; i < len; i++) {
            hash ^= (uint64_t) bytes[offset + i];
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

static void rknpu_destroy_shape_entry(rknpu_shape_entry * entry) {
    if (entry == NULL) {
        return;
    }
    if (entry->ctx != 0) {
        rknn_matmul_destroy(entry->ctx);
        entry->ctx = 0;
    }
    delete entry;
}

static void rknpu_destroy_weight_entry(rknpu_weight_entry * entry) {
    if (entry == NULL) {
        return;
    }
    if (entry->mem_b != NULL) {
        rknn_destroy_mem(entry->owner_ctx, entry->mem_b);
        entry->mem_b = NULL;
    }
    delete entry;
}

// 第 1 级看门狗：限制形状上下文池数量 <= 32，防止打开过多 DRM fd
static void rknpu_evict_shape_cache_if_needed(ggml_backend_rknpu_context * ctx) {
    while (ctx->shape_cache.size() >= RKNPU_MAX_SHAPE_CTXS) {
        auto oldest_it = ctx->shape_cache.begin();
        for (auto it = ctx->shape_cache.begin(); it != ctx->shape_cache.end(); ++it) {
            if (it->second->last_used_step < oldest_it->second->last_used_step) {
                oldest_it = it;
            }
        }
        const rknn_matmul_ctx doomed_ctx = oldest_it->second->ctx;
        for (auto wit = ctx->weight_cache.begin(); wit != ctx->weight_cache.end(); ) {
            if (wit->second->owner_ctx == doomed_ctx) {
                ctx->cached_b_bytes -= wit->second->b_bytes;
                rknpu_destroy_weight_entry(wit->second);
                wit = ctx->weight_cache.erase(wit);
            } else {
                ++wit;
            }
        }
        rknpu_destroy_shape_entry(oldest_it->second);
        ctx->shape_cache.erase(oldest_it);
    }
}

// 第 2 级看门狗：同时守住“总内存 <= 512 MB”和“总条数 <= 256 (fd 安全线)”两条红线
static void rknpu_evict_weight_cache_if_needed(ggml_backend_rknpu_context * ctx, size_t needed_bytes) {
    while (!ctx->weight_cache.empty() &&
           ((ctx->cached_b_bytes + needed_bytes) > RKNPU_CACHE_MAX_BYTES ||
            ctx->weight_cache.size() >= RKNPU_MAX_WEIGHT_ENTRIES)) {
        auto oldest_it = ctx->weight_cache.begin();
        for (auto it = ctx->weight_cache.begin(); it != ctx->weight_cache.end(); ++it) {
            if (it->second->last_used_step < oldest_it->second->last_used_step) {
                oldest_it = it;
            }
        }
        ctx->cached_b_bytes -= oldest_it->second->b_bytes;
        rknpu_destroy_weight_entry(oldest_it->second);
        ctx->weight_cache.erase(oldest_it);
    }
}

// 初始化锚点上下文与 5 MB 共享 A/C 工作区
static bool rknpu_init_workspace(ggml_backend_rknpu_context * ctx) {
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
    info.group_size    = RKNPU_W4A16_GROUP_SIZE;

    rknn_matmul_io_attr io_attr;
    std::memset(&io_attr, 0, sizeof(io_attr));

    int ret = rknn_matmul_create(&ctx->anchor_ctx, &info, &io_attr);
    if (ret != RKNN_SUCC) {
        GGML_LOG_ERROR("%s: rknn_matmul_create self-check failed (ret=%d)\n", __func__, ret);
        return false;
    }

    ctx->shared_mem_a = rknn_create_mem(ctx->anchor_ctx, RKNPU_SHARED_AC_BYTES);
    ctx->shared_mem_c = rknn_create_mem(ctx->anchor_ctx, RKNPU_SHARED_AC_BYTES);
    if (ctx->shared_mem_a == NULL || ctx->shared_mem_c == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate shared A/C DMA buffers\n", __func__);
        if (ctx->shared_mem_a != NULL) rknn_destroy_mem(ctx->anchor_ctx, ctx->shared_mem_a);
        if (ctx->shared_mem_c != NULL) rknn_destroy_mem(ctx->anchor_ctx, ctx->shared_mem_c);
        rknn_matmul_destroy(ctx->anchor_ctx);
        ctx->anchor_ctx   = 0;
        ctx->shared_mem_a = NULL;
        ctx->shared_mem_c = NULL;
        return false;
    }

    GGML_LOG_INFO(
        "%s: RK3576 NPU W4A16(gs=32) ready (shared A/C=%.1f MB, max_shapes=%zu, max_weights=%zu / %zu MB)\n",
        __func__,
        (double) (RKNPU_SHARED_AC_BYTES * 2) / (1024.0 * 1024.0),
        RKNPU_MAX_SHAPE_CTXS,
        RKNPU_MAX_WEIGHT_ENTRIES,
        RKNPU_CACHE_MAX_BYTES / (1024 * 1024)
    );
    return true;
}

// ============================================================================
// 第一部分（续）：数据格式与硬件排布转换三件套
// ============================================================================

// 转换 1：两段直白式拆解 Q4_0 [N, K] -> [K, N] 紧凑 4-bit 权重 + [K/32, N] 分组缩放因子
static void rknpu_unpack_q4_0_to_normal_b_and_scales(
    const block_q4_0 * src_blocks,
    int64_t            K,
    int64_t            N,
    int8_t *           dst_b_packed_4bit,
    float *            dst_scales_kn
) {
    const int64_t num_groups = K / QK4_0;
    std::vector<int8_t> b_int8_kn((size_t) (K * N));

    // 步骤 A：拆解每个 block_q4_0，转置填进普通二维表 b_int8_kn[k, n] 和 scales[g, n]
    for (int64_t n = 0; n < N; n++) {
        for (int64_t g = 0; g < num_groups; g++) {
            const block_q4_0 & blk = src_blocks[n * num_groups + g];
            dst_scales_kn[g * N + n] = GGML_FP16_TO_FP32(blk.d);

            const int64_t k_base = g * QK4_0;
            for (int64_t j = 0; j < QK4_0 / 2; j++) {
                const uint8_t raw_byte = blk.qs[j];
                const int8_t  w_first  = (int8_t) (raw_byte & 0x0F) - 8;
                const int8_t  w_second = (int8_t) (raw_byte >> 4)   - 8;

                b_int8_kn[(k_base + j) * N + n]              = w_first;
                b_int8_kn[(k_base + j + QK4_0 / 2) * N + n]  = w_second;
            }
        }
    }

    // 步骤 B：顺着转置后的 [K, N] 表格，每相邻 2 个元素拼成 1 字节
    const int64_t total_elems = K * N;
    for (int64_t i = 0; i < total_elems; i += 2) {
        const uint8_t lo = (uint8_t) b_int8_kn[i + 0] & 0x0F;
        const uint8_t hi = (uint8_t) b_int8_kn[i + 1] & 0x0F;
        dst_b_packed_4bit[i / 2] = (int8_t) (lo | (hi << 4));
    }
}

// 转换 2：FP32 [valid_m, K] -> Native FP16 [K / sub_k, bucket_m, sub_k]（尾部自动补 0）
static void rknpu_pack_a_f32_to_native_fp16(
    const float * src_a_f32,
    int64_t       valid_m,
    int64_t       bucket_m,
    int64_t       K,
    int64_t       sub_k,
    ggml_fp16_t * dst_a_native
) {
    const int64_t num_k_blocks = K / sub_k;

    for (int64_t k_block = 0; k_block < num_k_blocks; k_block++) {
        for (int64_t m = 0; m < valid_m; m++) {
            const float * src_seg = src_a_f32 + m * K + k_block * sub_k;
            ggml_fp16_t * dst_seg = dst_a_native + (k_block * bucket_m + m) * sub_k;

            for (int64_t kk = 0; kk < sub_k; kk++) {
                dst_seg[kk] = GGML_FP32_TO_FP16(src_seg[kk]);
            }
        }

        for (int64_t m = valid_m; m < bucket_m; m++) {
            ggml_fp16_t * dst_seg = dst_a_native + (k_block * bucket_m + m) * sub_k;
            std::memset(dst_seg, 0, (size_t) sub_k * sizeof(ggml_fp16_t));
        }
    }
}

// 转换 3：Native FP16 [N / sub_n, bucket_m, sub_n] -> FP32 [valid_m, N]（跨块步长用 bucket_m）
static void rknpu_unpack_c_native_fp16_to_f32(
    const ggml_fp16_t * src_c_native,
    int64_t             valid_m,
    int64_t             bucket_m,
    int64_t             N,
    int64_t             sub_n,
    float *             dst_c_f32
) {
    const int64_t num_n_blocks = N / sub_n;

    for (int64_t n_block = 0; n_block < num_n_blocks; n_block++) {
        for (int64_t m = 0; m < valid_m; m++) {
            const ggml_fp16_t * src_seg = src_c_native + (n_block * bucket_m + m) * sub_n;
            float *             dst_seg = dst_c_f32 + m * N + n_block * sub_n;

            for (int64_t nn = 0; nn < sub_n; nn++) {
                dst_seg[nn] = GGML_FP16_TO_FP32(src_seg[nn]);
            }
        }
    }
}

// ============================================================================
// 第一部分（续）：二级缓存查表 + 动态 M 分桶执行
// ============================================================================

// 查询或创建第 1 级缓存：按 (K, N) 复用的 5 档 dynamic_shape 上下文
static rknpu_shape_entry * rknpu_get_or_create_shape_entry(
    ggml_backend_rknpu_context * ctx,
    int64_t                      K,
    int64_t                      N
) {
    const rknpu_shape_key key { K, N };
    auto it = ctx->shape_cache.find(key);
    if (it != ctx->shape_cache.end()) {
        it->second->last_used_step = ++ctx->access_step;
        return it->second;
    }

    rknpu_evict_shape_cache_if_needed(ctx);

    rknpu_shape_entry * entry = new rknpu_shape_entry();

    rknn_matmul_info info;
    std::memset(&info, 0, sizeof(info));
    info.type          = RKNN_FLOAT16_MM_INT4_TO_FLOAT16;
    info.B_layout      = RKNN_MM_LAYOUT_NATIVE;
    info.B_quant_type  = RKNN_QUANT_TYPE_PER_GROUP_SYM;
    info.AC_layout     = RKNN_MM_LAYOUT_NATIVE;
    info.AC_quant_type = RKNN_QUANT_TYPE_PER_LAYER_SYM;
    info.group_size    = QK4_0;

    for (int b = 0; b < RKNPU_NUM_M_BUCKETS; b++) {
        entry->shapes[b].M = RKNPU_M_BUCKETS[b];
        entry->shapes[b].K = (int32_t) K;
        entry->shapes[b].N = (int32_t) N;
    }
    std::memset(entry->io_attrs, 0, sizeof(entry->io_attrs));

    int ret = rknn_matmul_create_dynamic_shape(
        &entry->ctx,
        &info,
        RKNPU_NUM_M_BUCKETS,
        entry->shapes,
        entry->io_attrs
    );
    if (ret != RKNN_SUCC) {
        delete entry;
        GGML_ABORT("%s: rknn_matmul_create_dynamic_shape failed (K=%lld, N=%lld, ret=%d)\n",
                   __func__, (long long) K, (long long) N, ret);
    }

    entry->last_used_step = ++ctx->access_step;
    ctx->shape_cache[key] = entry;
    return entry;
}

// 查询或创建第 2 级缓存：每层权重独享的 mem_b (仅 1 个 fd) 与 scales_kn
static rknpu_weight_entry * rknpu_get_or_create_weight_entry(
    ggml_backend_rknpu_context * ctx,
    const rknpu_shape_entry *    shape_entry,
    const block_q4_0 *           weight_q4_0,
    int64_t                      K,
    int64_t                      N
) {
    const int64_t num_groups = K / QK4_0;
    const size_t  q4_bytes   = (size_t) (N * num_groups * sizeof(block_q4_0));
    const uint64_t fp        = rknpu_compute_weight_fingerprint(weight_q4_0, q4_bytes);

    const rknpu_weight_key key { weight_q4_0, K, N };
    auto it = ctx->weight_cache.find(key);
    if (it != ctx->weight_cache.end()) {
        if (it->second->fingerprint == fp) {
            it->second->last_used_step = ++ctx->access_step;
            ctx->cache_hits++;
            return it->second;
        }

        // 地址相同但内容指纹变了（例如单测复用同一块 malloc 地址）：立即刷新
        ctx->cached_b_bytes -= it->second->b_bytes;
        rknpu_destroy_weight_entry(it->second);
        ctx->weight_cache.erase(it);
    }

    ctx->cache_misses++;

    const size_t b_bytes = shape_entry->io_attrs[0].B.size;
    rknpu_evict_weight_cache_if_needed(ctx, b_bytes);

    rknpu_weight_entry * entry = new rknpu_weight_entry();
    entry->fingerprint = fp;
    entry->b_bytes     = b_bytes;
    entry->scales_kn.resize((size_t) (num_groups * N));

    // 1. 拆解 Q4_0 -> 普通 [K, N] 4-bit 权重 + [K/32, N] 缩放因子（每层只做这 1 次！）
    std::vector<int8_t> b_packed_normal((size_t) (K * N / 2));
    rknpu_unpack_q4_0_to_normal_b_and_scales(
        weight_q4_0,
        K,
        N,
        b_packed_normal.data(),
        entry->scales_kn.data()
    );

    // 2. 用对应的 shape_entry->ctx 申请常驻 DMA 缓冲 mem_b（同 ctx 申请/绑定/释放，仅占 1 个 fd！）
    entry->owner_ctx = shape_entry->ctx;
    entry->mem_b     = rknn_create_mem(shape_entry->ctx, (uint32_t) entry->b_bytes);
    if (entry->mem_b == NULL) {
        delete entry;
        GGML_ABORT("%s: rknn_create_mem for B failed (bytes=%zu)\n", __func__, b_bytes);
    }

    // 3. 调用 SDK 切成硬件砖块写入常驻 mem_b
    rknn_matmul_info b_repack_info;
    std::memset(&b_repack_info, 0, sizeof(b_repack_info));
    b_repack_info.M             = 1;
    b_repack_info.K             = (int32_t) K;
    b_repack_info.N             = (int32_t) N;
    b_repack_info.type          = RKNN_FLOAT16_MM_INT4_TO_FLOAT16;
    b_repack_info.B_layout      = RKNN_MM_LAYOUT_NATIVE;
    b_repack_info.B_quant_type  = RKNN_QUANT_TYPE_PER_GROUP_SYM;
    b_repack_info.AC_layout     = RKNN_MM_LAYOUT_NATIVE;
    b_repack_info.AC_quant_type = RKNN_QUANT_TYPE_PER_LAYER_SYM;
    b_repack_info.group_size    = QK4_0;

    int ret = rknn_B_normal_layout_to_native_layout(
        b_packed_normal.data(),
        entry->mem_b->virt_addr,
        (int32_t) K,
        (int32_t) N,
        &b_repack_info
    );
    if (ret != RKNN_SUCC) {
        rknpu_destroy_weight_entry(entry);
        GGML_ABORT("%s: rknn_B_normal_layout_to_native_layout failed (ret=%d)\n", __func__, ret);
    }

    entry->last_used_step = ++ctx->access_step;
    ctx->weight_cache[key] = entry;
    ctx->cached_b_bytes += entry->b_bytes;

    return entry;
}

static int rknpu_select_m_bucket(int64_t chunk_m) {
    for (int b = 0; b < RKNPU_NUM_M_BUCKETS; b++) {
        if (chunk_m <= RKNPU_M_BUCKETS[b]) {
            return b;
        }
    }
    return RKNPU_NUM_M_BUCKETS - 1;
}

// 执行一张二维矩阵乘：二级缓存 + 共享 A/C 工作区 + 自动 128 行分块
static void rknpu_run_matmul_2d(
    ggml_backend_rknpu_context * ctx,
    const block_q4_0 *           weight_q4_0,
    const float *                input_f32,
    float *                      output_f32,
    int64_t                      M,
    int64_t                      K,
    int64_t                      N
) {
    // 1. 查二级缓存：先取共享的 (K, N) 形状上下文，再取本层常驻的 mem_b + scales_kn
    rknpu_shape_entry *  shape_entry  = rknpu_get_or_create_shape_entry(ctx, K, N);
    rknpu_weight_entry * weight_entry = rknpu_get_or_create_weight_entry(ctx, shape_entry, weight_q4_0, K, N);

    // 2. 若本形状上下文上次绑定的不是当前这层权重，则更新分组缩放因子 scales_kn
    if (shape_entry->last_weight_ptr != weight_q4_0 || shape_entry->last_weight_fp != weight_entry->fingerprint) {
        rknn_quant_params quant_params;
        std::memset(&quant_params, 0, sizeof(quant_params));
        std::memcpy(quant_params.name, shape_entry->io_attrs[0].B.name, RKNN_MAX_NAME_LEN);
        quant_params.scale     = weight_entry->scales_kn.data();
        quant_params.scale_len = (int32_t) weight_entry->scales_kn.size();

        int ret = rknn_matmul_set_quant_params(shape_entry->ctx, &quant_params);
        if (ret != RKNN_SUCC) {
            GGML_ABORT("%s: rknn_matmul_set_quant_params failed (ret=%d)\n", __func__, ret);
        }
        shape_entry->last_weight_ptr = weight_q4_0;
        shape_entry->last_weight_fp  = weight_entry->fingerprint;
    }

    // 3. 按最大桶 128 行自动分批执行
    for (int64_t m_offset = 0; m_offset < M; m_offset += RKNPU_MAX_BUCKET_M) {
        const int64_t chunk_m    = std::min(M - m_offset, RKNPU_MAX_BUCKET_M);
        const int     bucket_idx = rknpu_select_m_bucket(chunk_m);
        const int64_t bucket_m   = RKNPU_M_BUCKETS[bucket_idx];

        rknn_matmul_io_attr & bucket_io = shape_entry->io_attrs[bucket_idx];
        GGML_ASSERT(bucket_io.A.size <= RKNPU_SHARED_AC_BYTES);
        GGML_ASSERT(bucket_io.C.size <= RKNPU_SHARED_AC_BYTES);

        // 3.1 打包激活 A 到共享草稿纸 shared_mem_a（尾部自动补 0）
        const int64_t sub_k = (bucket_io.A.n_dims >= 3) ? (int64_t) bucket_io.A.dims[2] : K;
        rknpu_pack_a_f32_to_native_fp16(
            input_f32 + m_offset * K,
            chunk_m,
            bucket_m,
            K,
            sub_k,
            (ggml_fp16_t *) ctx->shared_mem_a->virt_addr
        );

        // 3.2 切换当前动态 M 档位并绑定：共享 A/C + 本层常驻权重 mem_b
        int ret = rknn_matmul_set_dynamic_shape(shape_entry->ctx, &shape_entry->shapes[bucket_idx]);
        if (ret != RKNN_SUCC) {
            GGML_ABORT("%s: rknn_matmul_set_dynamic_shape(M=%lld) failed (ret=%d)\n",
                       __func__, (long long) bucket_m, ret);
        }

        rknn_matmul_set_io_mem(shape_entry->ctx, ctx->shared_mem_a,   &bucket_io.A);
        rknn_matmul_set_io_mem(shape_entry->ctx, weight_entry->mem_b, &bucket_io.B);
        rknn_matmul_set_io_mem(shape_entry->ctx, ctx->shared_mem_c,   &bucket_io.C);

        // 3.3 触发 NPU 执行
        ret = rknn_matmul_run(shape_entry->ctx);
        if (ret != RKNN_SUCC) {
            GGML_ABORT("%s: rknn_matmul_run failed (M=%lld, K=%lld, N=%lld, ret=%d)\n",
                       __func__, (long long) bucket_m, (long long) K, (long long) N, ret);
        }

        // 3.4 从共享草稿纸 shared_mem_c 解包前 chunk_m 行结果写回 dst
        const int64_t sub_n = (bucket_io.C.n_dims >= 3) ? (int64_t) bucket_io.C.dims[2] : N;
        rknpu_unpack_c_native_fp16_to_f32(
            (const ggml_fp16_t *) ctx->shared_mem_c->virt_addr,
            chunk_m,
            bucket_m,
            N,
            sub_n,
            output_f32 + m_offset * N
        );
    }
}

// ggml MUL_MAT 算子总入口：处理高维广播(Batch / GQA)，逐平面调用二维 NPU 矩阵乘
static void ggml_backend_rknpu_mul_mat(ggml_backend_rknpu_context * ctx, struct ggml_tensor * dst) {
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

            rknpu_run_matmul_2d(ctx, weight_plane, input_plane, output_plane, M, K, N);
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
    if (ctx != NULL) {
        if (ctx->cache_hits > 0 || ctx->cache_misses > 0) {
            GGML_LOG_INFO(
                "%s: RKNPU cache summary — shapes=%zu, weights=%zu (%.1f MB), hits=%llu, misses=%llu\n",
                __func__,
                ctx->shape_cache.size(),
                ctx->weight_cache.size(),
                (double) ctx->cached_b_bytes / (1024.0 * 1024.0),
                (unsigned long long) ctx->cache_hits,
                (unsigned long long) ctx->cache_misses
            );
        }

        // 1. 先释放第 2 级所有权重 DMA 缓冲 mem_b（因为它们归属各自的 shape_entry->ctx）
        for (auto & kv : ctx->weight_cache) {
            rknpu_destroy_weight_entry(kv.second);
        }
        ctx->weight_cache.clear();
        ctx->cached_b_bytes = 0;

        // 2. 再销毁第 1 级所有形状上下文
        for (auto & kv : ctx->shape_cache) {
            rknpu_destroy_shape_entry(kv.second);
        }
        ctx->shape_cache.clear();

        // 3. 最后释放共享 A/C 工作区与锚点上下文
        if (ctx->shared_mem_a != NULL) {
            rknn_destroy_mem(ctx->anchor_ctx, ctx->shared_mem_a);
            ctx->shared_mem_a = NULL;
        }
        if (ctx->shared_mem_c != NULL) {
            rknn_destroy_mem(ctx->anchor_ctx, ctx->shared_mem_c);
            ctx->shared_mem_c = NULL;
        }
        if (ctx->anchor_ctx != 0) {
            rknn_matmul_destroy(ctx->anchor_ctx);
            ctx->anchor_ctx = 0;
        }

        delete ctx;
    }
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
    ctx->hardware_ready = rknpu_init_workspace(ctx);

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

// 硬件限制常量（RKNPU_W4A16_GROUP_SIZE / N_ALIGN / RKNPU_MAX_K=10240 / RKNPU_MAX_N=10240）已定义在文件顶部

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

    if (M < 1) {
        return false;
    }
    if (K < RKNPU_W4A16_GROUP_SIZE || K > RKNPU_MAX_K || (K % RKNPU_W4A16_GROUP_SIZE) != 0) {
        return false;
    }
    if (N < RKNPU_W4A16_N_ALIGN || N > RKNPU_MAX_N || (N % RKNPU_W4A16_N_ALIGN) != 0) {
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
