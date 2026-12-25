#include "plan/mx_plan_internal.hpp"

#include <algorithm>
#include <cstring>

using mx::plan::CompiledPlanOp;
using mx::plan::PlanOpKind;
using mx::plan::buf_fits;
using mx::plan::dtype_elem_size;
using mx::plan::mul_i64_safe;
using mx::plan::validate_plan_add;

namespace {

// P2-2 / P3-2: Built-in audited primitive ops registered in the generic op registry (zero mx_abi.h breakage).
// User-data binary payloads use explicit fixed-width little-endian int32/int64 fields.
struct Transpose2dArgs {
    int32_t rows;
    int32_t cols;
    int32_t in_dtype;
    int32_t out_dtype;
};

struct BroadcastAddChArgs {
    int32_t channels;
    int32_t hw;
    int32_t dtype;
    int32_t reserved;
};

struct ElemCastArgs {
    int64_t count;
    int32_t in_dtype;
    int32_t out_dtype;
};

struct ElemBinaryBcArgs {
    int32_t rows;
    int32_t cols;
    int32_t dtype;
    int32_t op_code; // 0=add, 1=sub, 2=mul, 3=div
    int32_t bc_mode; // 0=same, 1=row(C), 2=col(R), 3=scalar(1)
    int32_t reserved;
};

struct CopyBytesArgs {
    uint64_t bytes;
};

// Audit P0-1: In-graph sinusoidal embedding arguments (FP32 scalar array -> [count, dim] embedding).
struct SinCosEmbeddingArgs {
    int32_t count;
    int32_t dim;
    int32_t dtype;
    int32_t flip_sin_to_cos;
};

// Audit P0-1: CLIP QuickGELU activation arguments (element count + dtype).
struct QuickGeluArgs {
    int32_t count;
    int32_t dtype;
};

// Audit P1-4: General N-D primitive argument payloads (fixed-width little-endian, rank <= 8).
struct SoftmaxArgs {
    int32_t rows;
    int32_t cols;
    int32_t dtype;
    int32_t reserved;
};

struct PermuteArgs {
    int32_t rank;
    int32_t in_dtype;
    int32_t out_dtype;
    int32_t reserved;
    int32_t in_shape[8];
    int32_t perm[8];
};

struct SliceArgs {
    int32_t rank;
    int32_t dtype;
    int32_t reserved0;
    int32_t reserved1;
    int32_t in_shape[8];
    int32_t out_shape[8];
    int32_t starts[8];
    int32_t steps[8];
};

struct ElemBinaryNdArgs {
    int32_t rank;
    int32_t dtype;
    int32_t op_code;
    int32_t reserved;
    int32_t a_shape[8];
    int32_t b_shape[8];
    int32_t out_shape[8];
};

mx_status exec_builtin_copy_bytes(
    void* cuda_stream, const void* user_data, uint32_t num_buffers, void* const* device_ptrs) {
    if (num_buffers != 2 || !device_ptrs || !user_data) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CopyBytesArgs a{};
    std::memcpy(&a, user_data, sizeof(a));
    return mx::kernels::launch_copy_bytes(
        static_cast<cudaStream_t>(cuda_stream), device_ptrs[0], device_ptrs[1], a.bytes);
}

mx_status exec_builtin_transpose_2d(
    void* cuda_stream, const void* user_data, uint32_t num_buffers, void* const* device_ptrs) {
    if (num_buffers != 2 || !device_ptrs || !user_data) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    Transpose2dArgs a{};
    std::memcpy(&a, user_data, sizeof(a));
    return mx::kernels::launch_transpose_2d(
        static_cast<cudaStream_t>(cuda_stream), a.in_dtype, a.out_dtype, device_ptrs[0], device_ptrs[1], a.rows, a.cols);
}

mx_status exec_builtin_broadcast_add_ch(
    void* cuda_stream, const void* user_data, uint32_t num_buffers, void* const* device_ptrs) {
    if (num_buffers != 3 || !device_ptrs || !user_data) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    BroadcastAddChArgs a{};
    std::memcpy(&a, user_data, sizeof(a));
    return mx::kernels::launch_broadcast_add_ch(
        static_cast<cudaStream_t>(cuda_stream), a.dtype, device_ptrs[0], device_ptrs[1], device_ptrs[2], a.channels, a.hw);
}

mx_status exec_builtin_cast(
    void* cuda_stream, const void* user_data, uint32_t num_buffers, void* const* device_ptrs) {
    if (num_buffers != 2 || !device_ptrs || !user_data) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    ElemCastArgs a{};
    std::memcpy(&a, user_data, sizeof(a));
    return mx::kernels::launch_elem_cast(
        static_cast<cudaStream_t>(cuda_stream), a.in_dtype, a.out_dtype, device_ptrs[0], device_ptrs[1], a.count);
}

mx_status exec_builtin_elem_binary_bc(
    void* cuda_stream, const void* user_data, uint32_t num_buffers, void* const* device_ptrs) {
    if (num_buffers != 3 || !device_ptrs || !user_data) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    ElemBinaryBcArgs a{};
    std::memcpy(&a, user_data, sizeof(a));
    return mx::kernels::launch_elem_binary_bc(
        static_cast<cudaStream_t>(cuda_stream), a.dtype, device_ptrs[0], device_ptrs[1], device_ptrs[2],
        a.rows, a.cols, a.op_code, a.bc_mode);
}

mx_status exec_builtin_softmax(
    void* cuda_stream, const void* user_data, uint32_t num_buffers, void* const* device_ptrs) {
    if (num_buffers != 2 || !device_ptrs || !user_data) return MX_ERR_INVALID_ARGUMENT;
    SoftmaxArgs a{};
    std::memcpy(&a, user_data, sizeof(a));
    return mx::kernels::launch_softmax(
        static_cast<cudaStream_t>(cuda_stream), a.dtype, device_ptrs[0], device_ptrs[1], a.rows, a.cols);
}

mx_status exec_builtin_permute(
    void* cuda_stream, const void* user_data, uint32_t num_buffers, void* const* device_ptrs) {
    if (num_buffers != 2 || !device_ptrs || !user_data) return MX_ERR_INVALID_ARGUMENT;
    PermuteArgs a{};
    std::memcpy(&a, user_data, sizeof(a));
    return mx::kernels::launch_permute(
        static_cast<cudaStream_t>(cuda_stream), a.rank, a.in_dtype, a.out_dtype,
        device_ptrs[0], device_ptrs[1], a.in_shape, a.perm);
}

mx_status exec_builtin_slice(
    void* cuda_stream, const void* user_data, uint32_t num_buffers, void* const* device_ptrs) {
    if (num_buffers != 2 || !device_ptrs || !user_data) return MX_ERR_INVALID_ARGUMENT;
    SliceArgs a{};
    std::memcpy(&a, user_data, sizeof(a));
    return mx::kernels::launch_slice(
        static_cast<cudaStream_t>(cuda_stream), a.rank, a.dtype,
        device_ptrs[0], device_ptrs[1], a.in_shape, a.out_shape, a.starts, a.steps);
}

mx_status exec_builtin_elem_binary_nd(
    void* cuda_stream, const void* user_data, uint32_t num_buffers, void* const* device_ptrs) {
    if (num_buffers != 3 || !device_ptrs || !user_data) return MX_ERR_INVALID_ARGUMENT;
    ElemBinaryNdArgs a{};
    std::memcpy(&a, user_data, sizeof(a));
    return mx::kernels::launch_elem_binary_nd(
        static_cast<cudaStream_t>(cuda_stream), a.rank, a.dtype, a.op_code,
        device_ptrs[0], device_ptrs[1], device_ptrs[2], a.a_shape, a.b_shape, a.out_shape);
}

mx_status exec_builtin_sincos_embedding(
    void* cuda_stream, const void* user_data, uint32_t num_buffers, void* const* device_ptrs) {
    if (num_buffers != 2 || !device_ptrs || !user_data) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    SinCosEmbeddingArgs a{};
    std::memcpy(&a, user_data, sizeof(a));
    return mx::kernels::launch_sincos_embedding(
        static_cast<cudaStream_t>(cuda_stream), device_ptrs[0], device_ptrs[1], a.count, a.dim, a.flip_sin_to_cos);
}

mx_status exec_builtin_quick_gelu(
    void* cuda_stream, const void* user_data, uint32_t num_buffers, void* const* device_ptrs) {
    if (num_buffers != 2 || !device_ptrs || !user_data) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    QuickGeluArgs a{};
    std::memcpy(&a, user_data, sizeof(a));
    return mx::kernels::launch_quick_gelu(
        static_cast<cudaStream_t>(cuda_stream), a.dtype, device_ptrs[0], device_ptrs[1], static_cast<int64_t>(a.count));
}

void ensure_builtin_primitives_registered() noexcept {
    static std::once_flag s_once;
    std::call_once(s_once, []() {
        auto& reg = mx::plan::CustomOpRegistry::instance();
        reg.register_op("mx.primitive.transpose_2d", &exec_builtin_transpose_2d);
        reg.register_op("mx.primitive.broadcast_add_ch", &exec_builtin_broadcast_add_ch);
        reg.register_op("mx.primitive.cast", &exec_builtin_cast);
        reg.register_op("mx.primitive.elem_binary_bc", &exec_builtin_elem_binary_bc);
        reg.register_op("mx.primitive.copy", &exec_builtin_copy_bytes);
        reg.register_op("mx.primitive.softmax", &exec_builtin_softmax);
        reg.register_op("mx.primitive.permute", &exec_builtin_permute);
        reg.register_op("mx.primitive.slice", &exec_builtin_slice);
        reg.register_op("mx.primitive.elem_binary_nd", &exec_builtin_elem_binary_nd);
        reg.register_op("mx.primitive.sincos_embedding", &exec_builtin_sincos_embedding);
        reg.register_op("mx.primitive.quick_gelu", &exec_builtin_quick_gelu);
    });
}

mx_status validate_builtin_primitive_bounds(mx_ctx ctx, const mx_custom_op_desc* desc) noexcept {
    const std::string_view name(desc->op_name);
    if (name == "mx.primitive.transpose_2d") {
        if (desc->num_buffers != 2 || !desc->user_data || desc->user_data_size < sizeof(Transpose2dArgs)) {
            mx::detail::set_last_error("mx.primitive.transpose_2d requires 2 buffers and Transpose2dArgs");
            return MX_ERR_INVALID_ARGUMENT;
        }
        Transpose2dArgs a{};
        std::memcpy(&a, desc->user_data, sizeof(a));
        int64_t total = 0;
        const size_t in_es = dtype_elem_size(a.in_dtype);
        const size_t out_es = dtype_elem_size(a.out_dtype);
        if (!mul_i64_safe(a.rows, a.cols, &total) || in_es == 0 || out_es == 0 ||
            !buf_fits(ctx, desc->buffers[0], total, in_es) ||
            !buf_fits(ctx, desc->buffers[1], total, out_es)) {
            mx::detail::set_last_error("mx.primitive.transpose_2d buffer bounds exceeded");
            return MX_ERR_INVALID_ARGUMENT;
        }
        return MX_STATUS_OK;
    }
    if (name == "mx.primitive.broadcast_add_ch") {
        if (desc->num_buffers != 3 || !desc->user_data || desc->user_data_size < sizeof(BroadcastAddChArgs)) {
            mx::detail::set_last_error("mx.primitive.broadcast_add_ch requires 3 buffers and BroadcastAddChArgs");
            return MX_ERR_INVALID_ARGUMENT;
        }
        BroadcastAddChArgs a{};
        std::memcpy(&a, desc->user_data, sizeof(a));
        int64_t total = 0;
        const size_t es = dtype_elem_size(a.dtype);
        if (!mul_i64_safe(a.channels, a.hw, &total) || es == 0 ||
            !buf_fits(ctx, desc->buffers[0], total, es) ||
            !buf_fits(ctx, desc->buffers[1], a.channels, es) ||
            !buf_fits(ctx, desc->buffers[2], total, es)) {
            mx::detail::set_last_error("mx.primitive.broadcast_add_ch buffer bounds exceeded");
            return MX_ERR_INVALID_ARGUMENT;
        }
        return MX_STATUS_OK;
    }
    if (name == "mx.primitive.cast") {
        if (desc->num_buffers != 2 || !desc->user_data || desc->user_data_size < sizeof(ElemCastArgs)) {
            mx::detail::set_last_error("mx.primitive.cast requires 2 buffers and ElemCastArgs");
            return MX_ERR_INVALID_ARGUMENT;
        }
        ElemCastArgs a{};
        std::memcpy(&a, desc->user_data, sizeof(a));
        const size_t in_es = dtype_elem_size(a.in_dtype);
        const size_t out_es = dtype_elem_size(a.out_dtype);
        if (a.count <= 0 || in_es == 0 || out_es == 0 ||
            !buf_fits(ctx, desc->buffers[0], a.count, in_es) ||
            !buf_fits(ctx, desc->buffers[1], a.count, out_es)) {
            mx::detail::set_last_error("mx.primitive.cast buffer bounds exceeded");
            return MX_ERR_INVALID_ARGUMENT;
        }
        return MX_STATUS_OK;
    }
    if (name == "mx.primitive.elem_binary_bc") {
        if (desc->num_buffers != 3 || !desc->user_data || desc->user_data_size < sizeof(ElemBinaryBcArgs)) {
            mx::detail::set_last_error("mx.primitive.elem_binary_bc requires 3 buffers and ElemBinaryBcArgs");
            return MX_ERR_INVALID_ARGUMENT;
        }
        ElemBinaryBcArgs a{};
        std::memcpy(&a, desc->user_data, sizeof(a));
        int64_t total = 0;
        const size_t es = dtype_elem_size(a.dtype);
        if (!mul_i64_safe(a.rows, a.cols, &total) || es == 0 || a.op_code < 0 || a.op_code > 3 || a.bc_mode < 0 || a.bc_mode > 3) {
            mx::detail::set_last_error("mx.primitive.elem_binary_bc invalid args");
            return MX_ERR_INVALID_ARGUMENT;
        }
        int64_t b_elems = total;
        if (a.bc_mode == 1) b_elems = a.cols;
        else if (a.bc_mode == 2) b_elems = a.rows;
        else if (a.bc_mode == 3) b_elems = 1;
        if (!buf_fits(ctx, desc->buffers[0], total, es) ||
            !buf_fits(ctx, desc->buffers[1], b_elems, es) ||
            !buf_fits(ctx, desc->buffers[2], total, es)) {
            mx::detail::set_last_error("mx.primitive.elem_binary_bc buffer bounds exceeded");
            return MX_ERR_INVALID_ARGUMENT;
        }
        return MX_STATUS_OK;
    }
    if (name == "mx.primitive.copy") {
        if (desc->num_buffers != 2 || !desc->user_data || desc->user_data_size < sizeof(CopyBytesArgs)) {
            mx::detail::set_last_error("mx.primitive.copy requires 2 buffers and CopyBytesArgs");
            return MX_ERR_INVALID_ARGUMENT;
        }
        CopyBytesArgs a{};
        std::memcpy(&a, desc->user_data, sizeof(a));
        if (a.bytes == 0 ||
            !mx::plan::buf_fits_bytes(ctx, desc->buffers[0], a.bytes) ||
            !mx::plan::buf_fits_bytes(ctx, desc->buffers[1], a.bytes)) {
            mx::detail::set_last_error("mx.primitive.copy buffer bounds exceeded");
            return MX_ERR_INVALID_ARGUMENT;
        }
        return MX_STATUS_OK;
    }
    if (name == "mx.primitive.softmax") {
        if (desc->num_buffers != 2 || !desc->user_data || desc->user_data_size < sizeof(SoftmaxArgs)) {
            mx::detail::set_last_error("mx.primitive.softmax requires 2 buffers and SoftmaxArgs");
            return MX_ERR_INVALID_ARGUMENT;
        }
        SoftmaxArgs a{};
        std::memcpy(&a, desc->user_data, sizeof(a));
        int64_t total = 0;
        const size_t es = dtype_elem_size(a.dtype);
        if (a.rows <= 0 || a.cols <= 0 || es == 0 || !mul_i64_safe(a.rows, a.cols, &total) ||
            !buf_fits(ctx, desc->buffers[0], total, es) ||
            !buf_fits(ctx, desc->buffers[1], total, es)) {
            mx::detail::set_last_error("mx.primitive.softmax buffer bounds exceeded");
            return MX_ERR_INVALID_ARGUMENT;
        }
        return MX_STATUS_OK;
    }
    if (name == "mx.primitive.permute") {
        if (desc->num_buffers != 2 || !desc->user_data || desc->user_data_size < sizeof(PermuteArgs)) {
            mx::detail::set_last_error("mx.primitive.permute requires 2 buffers and PermuteArgs");
            return MX_ERR_INVALID_ARGUMENT;
        }
        PermuteArgs a{};
        std::memcpy(&a, desc->user_data, sizeof(a));
        int64_t total = 1;
        if (a.rank < 1 || a.rank > 8 || dtype_elem_size(a.in_dtype) == 0 || dtype_elem_size(a.out_dtype) == 0) {
            mx::detail::set_last_error("mx.primitive.permute invalid rank or dtype");
            return MX_ERR_INVALID_ARGUMENT;
        }
        bool seen[8] = {};
        for (int32_t d = 0; d < a.rank; ++d) {
            if (a.in_shape[d] <= 0 || a.perm[d] < 0 || a.perm[d] >= a.rank || seen[a.perm[d]] ||
                !mul_i64_safe(total, a.in_shape[d], &total)) {
                mx::detail::set_last_error("mx.primitive.permute invalid shape or permutation");
                return MX_ERR_INVALID_ARGUMENT;
            }
            seen[a.perm[d]] = true;
        }
        if (!buf_fits(ctx, desc->buffers[0], total, dtype_elem_size(a.in_dtype)) ||
            !buf_fits(ctx, desc->buffers[1], total, dtype_elem_size(a.out_dtype))) {
            mx::detail::set_last_error("mx.primitive.permute buffer bounds exceeded");
            return MX_ERR_INVALID_ARGUMENT;
        }
        return MX_STATUS_OK;
    }
    if (name == "mx.primitive.slice") {
        if (desc->num_buffers != 2 || !desc->user_data || desc->user_data_size < sizeof(SliceArgs)) {
            mx::detail::set_last_error("mx.primitive.slice requires 2 buffers and SliceArgs");
            return MX_ERR_INVALID_ARGUMENT;
        }
        SliceArgs a{};
        std::memcpy(&a, desc->user_data, sizeof(a));
        const size_t es = dtype_elem_size(a.dtype);
        int64_t in_total = 1, out_total = 1;
        if (a.rank < 1 || a.rank > 8 || es == 0) {
            mx::detail::set_last_error("mx.primitive.slice invalid rank or dtype");
            return MX_ERR_INVALID_ARGUMENT;
        }
        for (int32_t d = 0; d < a.rank; ++d) {
            if (a.in_shape[d] <= 0 || a.out_shape[d] < 0 || a.steps[d] == 0 ||
                !mul_i64_safe(in_total, a.in_shape[d], &in_total) ||
                !mul_i64_safe(out_total, a.out_shape[d], &out_total)) {
                mx::detail::set_last_error("mx.primitive.slice invalid shape or step");
                return MX_ERR_INVALID_ARGUMENT;
            }
            if (a.out_shape[d] > 0) {
                const int64_t last = static_cast<int64_t>(a.starts[d]) +
                                     static_cast<int64_t>(a.out_shape[d] - 1) * a.steps[d];
                const int64_t lo = std::min<int64_t>(a.starts[d], last);
                const int64_t hi = std::max<int64_t>(a.starts[d], last);
                if (lo < 0 || hi >= a.in_shape[d]) {
                    mx::detail::set_last_error("mx.primitive.slice indices out of range");
                    return MX_ERR_INVALID_ARGUMENT;
                }
            }
        }
        if (!buf_fits(ctx, desc->buffers[0], in_total, es) ||
            !buf_fits(ctx, desc->buffers[1], out_total, es)) {
            mx::detail::set_last_error("mx.primitive.slice buffer bounds exceeded");
            return MX_ERR_INVALID_ARGUMENT;
        }
        return MX_STATUS_OK;
    }
    if (name == "mx.primitive.sincos_embedding") {
        if (desc->num_buffers != 2 || !desc->user_data || desc->user_data_size < sizeof(SinCosEmbeddingArgs)) {
            mx::detail::set_last_error("mx.primitive.sincos_embedding requires 2 buffers and SinCosEmbeddingArgs");
            return MX_ERR_INVALID_ARGUMENT;
        }
        SinCosEmbeddingArgs a{};
        std::memcpy(&a, desc->user_data, sizeof(a));
        int64_t out_total = 0;
        if (a.count <= 0 || a.dim <= 0 || (a.dim % 2) != 0 || a.dtype != MX_DTYPE_F32 || a.flip_sin_to_cos < 0 || a.flip_sin_to_cos > 1 ||
            !mul_i64_safe(a.count, a.dim, &out_total) ||
            !buf_fits(ctx, desc->buffers[0], a.count, sizeof(float)) ||
            !buf_fits(ctx, desc->buffers[1], out_total, sizeof(float))) {
            mx::detail::set_last_error("mx.primitive.sincos_embedding invalid args or buffer bounds exceeded");
            return MX_ERR_INVALID_ARGUMENT;
        }
        return MX_STATUS_OK;
    }
    if (name == "mx.primitive.quick_gelu") {
        if (desc->num_buffers != 2 || !desc->user_data || desc->user_data_size < sizeof(QuickGeluArgs)) {
            mx::detail::set_last_error("mx.primitive.quick_gelu requires 2 buffers and QuickGeluArgs");
            return MX_ERR_INVALID_ARGUMENT;
        }
        QuickGeluArgs a{};
        std::memcpy(&a, desc->user_data, sizeof(a));
        const size_t es = dtype_elem_size(a.dtype);
        if (a.count <= 0 || es == 0 ||
            !buf_fits(ctx, desc->buffers[0], a.count, es) ||
            !buf_fits(ctx, desc->buffers[1], a.count, es)) {
            mx::detail::set_last_error("mx.primitive.quick_gelu invalid args or buffer bounds exceeded");
            return MX_ERR_INVALID_ARGUMENT;
        }
        return MX_STATUS_OK;
    }
    if (name == "mx.primitive.elem_binary_nd") {
        if (desc->num_buffers != 3 || !desc->user_data || desc->user_data_size < sizeof(ElemBinaryNdArgs)) {
            mx::detail::set_last_error("mx.primitive.elem_binary_nd requires 3 buffers and ElemBinaryNdArgs");
            return MX_ERR_INVALID_ARGUMENT;
        }
        ElemBinaryNdArgs a{};
        std::memcpy(&a, desc->user_data, sizeof(a));
        const size_t es = dtype_elem_size(a.dtype);
        int64_t a_total = 1, b_total = 1, out_total = 1;
        if (a.rank < 1 || a.rank > 8 || es == 0 || a.op_code < 0 || a.op_code > 3) {
            mx::detail::set_last_error("mx.primitive.elem_binary_nd invalid args");
            return MX_ERR_INVALID_ARGUMENT;
        }
        for (int32_t d = 0; d < a.rank; ++d) {
            if (a.out_shape[d] <= 0 || a.a_shape[d] <= 0 || a.b_shape[d] <= 0 ||
                (a.a_shape[d] != 1 && a.a_shape[d] != a.out_shape[d]) ||
                (a.b_shape[d] != 1 && a.b_shape[d] != a.out_shape[d]) ||
                !mul_i64_safe(a_total, a.a_shape[d], &a_total) ||
                !mul_i64_safe(b_total, a.b_shape[d], &b_total) ||
                !mul_i64_safe(out_total, a.out_shape[d], &out_total)) {
                mx::detail::set_last_error("mx.primitive.elem_binary_nd incompatible broadcast shapes");
                return MX_ERR_INVALID_ARGUMENT;
            }
        }
        if (!buf_fits(ctx, desc->buffers[0], a_total, es) ||
            !buf_fits(ctx, desc->buffers[1], b_total, es) ||
            !buf_fits(ctx, desc->buffers[2], out_total, es)) {
            mx::detail::set_last_error("mx.primitive.elem_binary_nd buffer bounds exceeded");
            return MX_ERR_INVALID_ARGUMENT;
        }
        return MX_STATUS_OK;
    }
    return MX_STATUS_OK;
}

} // namespace

extern "C" {

MX_API mx_status mx_register_custom_op(const char* op_name, mx_custom_op_fn fn) {
    mx::detail::set_last_error("");
    ensure_builtin_primitives_registered();
    if (op_name != nullptr && std::strncmp(op_name, "mx.primitive.", 13) == 0) {
        mx::detail::set_last_error("cannot overwrite reserved built-in mx.primitive.* operator");
        return MX_ERR_INVALID_ARGUMENT;
    }
    mx_status st = mx::plan::CustomOpRegistry::instance().register_op(op_name, fn);
    if (st != MX_STATUS_OK) {
        mx::detail::set_last_error("mx_register_custom_op failed: invalid op_name or callback");
    }
    return st;
}

MX_API mx_status mx_plan_add_custom_op(mx_plan plan, const mx_custom_op_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_custom_op_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->op_name == nullptr || desc->op_name[0] == '\0' || desc->num_buffers > 16) {
        mx::detail::set_last_error("invalid custom_op_desc op_name or num_buffers > 16");
        return MX_ERR_INVALID_ARGUMENT;
    }
    ensure_builtin_primitives_registered();
    mx_custom_op_fn fn = mx::plan::CustomOpRegistry::instance().lookup(desc->op_name);
    if (fn == nullptr) {
        mx::detail::set_last_error("custom op is not registered");
        return MX_ERR_UNSUPPORTED;
    }
    if (std::strncmp(desc->op_name, "mx.primitive.", 13) == 0) {
        st = validate_builtin_primitive_bounds(plan->ctx, desc);
        if (st != MX_STATUS_OK) return st;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::CustomOp;
    op.segment_id = desc->segment_id;
    op.custom_op_name = desc->op_name;
    op.custom_op_fn = fn;
    op.custom_num_buffers = desc->num_buffers;
    for (uint32_t i = 0; i < desc->num_buffers; ++i) {
        op.custom_device_ptrs[i] = desc->buffers[i] ? desc->buffers[i]->ptr : nullptr;
    }
    if (desc->user_data != nullptr && desc->user_data_size > 0) {
        const auto* bytes = static_cast<const uint8_t*>(desc->user_data);
        op.custom_user_data.assign(bytes, bytes + desc->user_data_size);
    }
    plan->ops.push_back(std::move(op));
    return MX_STATUS_OK;
}

MX_API mx_status mx_load_native_op_library(const char* library_path) {
    mx::detail::set_last_error("");
    if (library_path == nullptr || library_path[0] == '\0') {
        mx::detail::set_last_error("library_path is null or empty");
        return MX_ERR_INVALID_ARGUMENT;
    }
    void* lib = mx::platform::dl_open(library_path);
    if (lib == nullptr) {
        mx::detail::set_last_error("failed to load native op library");
        return MX_ERR_INVALID_ARGUMENT;
    }
    auto reg_entry = reinterpret_cast<mx_plugin_register_ops_fn>(
        mx::platform::dl_sym(lib, "mx_plugin_register_ops"));
    if (reg_entry == nullptr) {
        mx::platform::dl_close(lib);
        mx::detail::set_last_error("native op library missing exported symbol 'mx_plugin_register_ops'");
        return MX_ERR_UNSUPPORTED;
    }
    mx_status st = reg_entry(&mx_register_custom_op);
    if (st != MX_STATUS_OK) {
        mx::platform::dl_close(lib);
        return st;
    }
    // Keep library mapped for process lifetime so registered custom op function pointers remain valid.
    static std::mutex s_lib_mu;
    static std::vector<void*> s_loaded_libs;
    std::lock_guard<std::mutex> lock(s_lib_mu);
    s_loaded_libs.push_back(lib);
    return MX_STATUS_OK;
}

MX_API mx_status mx_ptx_module_load(mx_ctx ctx, const char* module_id, const void* ptx_bytes, uint64_t ptx_size) {
    mx::detail::set_last_error("");
    if (ctx == nullptr || module_id == nullptr || module_id[0] == '\0' || ptx_bytes == nullptr || ptx_size == 0) {
        mx::detail::set_last_error("invalid arguments to mx_ptx_module_load");
        return MX_ERR_INVALID_ARGUMENT;
    }
    const auto& drv = mx::platform::get_cuda_driver_api();
    if (!drv.is_ready()) {
        mx::detail::set_last_error("CUDA driver API unavailable for PTX module loading");
        return MX_ERR_UNSUPPORTED;
    }
    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(ptx)");
    if (st != MX_STATUS_OK) return st;

    // Ensure NUL-terminated PTX source buffer
    std::string ptx_src(static_cast<const char*>(ptx_bytes), static_cast<size_t>(ptx_size));
    void* mod = nullptr;
    const int32_t cu_res = drv.module_load_data_ex(&mod, ptx_src.c_str(), 0u, nullptr, nullptr);
    if (cu_res != 0 || mod == nullptr) {
        char errbuf[160];
        std::snprintf(errbuf, sizeof(errbuf), "cuModuleLoadDataEx failed for '%s' (CUresult=%d)", module_id, cu_res);
        mx::detail::set_last_error(errbuf);
        return MX_ERR_INVALID_ARGUMENT;
    }

    std::lock_guard<std::mutex> lock(ctx->ptx_mutex);
    auto it = ctx->ptx_modules.find(module_id);
    if (it != ctx->ptx_modules.end() && it->second != nullptr) {
        drv.module_unload(it->second);
    }
    ctx->ptx_modules[module_id] = mod;
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_ptx_kernel(mx_plan plan, const mx_ptx_kernel_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_ptx_kernel_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->module_id == nullptr || desc->module_id[0] == '\0' ||
        desc->kernel_name == nullptr || desc->kernel_name[0] == '\0' ||
        desc->grid_x == 0 || desc->grid_y == 0 || desc->grid_z == 0 ||
        desc->block_x == 0 || desc->block_y == 0 || desc->block_z == 0 ||
        desc->num_buffers > 16 || desc->scalar_arg_count > 8) {
        mx::detail::set_last_error("invalid mx_ptx_kernel_desc arguments");
        return MX_ERR_INVALID_ARGUMENT;
    }
    const auto& drv = mx::platform::get_cuda_driver_api();
    if (!drv.is_ready()) {
        mx::detail::set_last_error("CUDA driver API unavailable");
        return MX_ERR_UNSUPPORTED;
    }

    void* mod = nullptr;
    {
        std::lock_guard<std::mutex> lock(plan->ctx->ptx_mutex);
        auto it = plan->ctx->ptx_modules.find(desc->module_id);
        if (it != plan->ctx->ptx_modules.end()) mod = it->second;
    }
    if (mod == nullptr) {
        mx::detail::set_last_error("PTX module_id not loaded in context");
        return MX_ERR_INVALID_ARGUMENT;
    }

    void* func = nullptr;
    const int32_t cu_res = drv.module_get_function(&func, mod, desc->kernel_name);
    if (cu_res != 0 || func == nullptr) {
        char errbuf[160];
        std::snprintf(errbuf, sizeof(errbuf), "cuModuleGetFunction failed for '%s' (CUresult=%d)", desc->kernel_name, cu_res);
        mx::detail::set_last_error(errbuf);
        return MX_ERR_INVALID_ARGUMENT;
    }

    CompiledPlanOp op{};
    op.kind = PlanOpKind::PtxKernel;
    op.segment_id = desc->segment_id;
    op.ptx_function = func;
    op.ptx_grid[0] = desc->grid_x;
    op.ptx_grid[1] = desc->grid_y;
    op.ptx_grid[2] = desc->grid_z;
    op.ptx_block[0] = desc->block_x;
    op.ptx_block[1] = desc->block_y;
    op.ptx_block[2] = desc->block_z;
    op.ptx_shared_mem = desc->shared_mem_bytes;
    op.ptx_num_buffers = desc->num_buffers;
    for (uint32_t i = 0; i < desc->num_buffers; ++i) {
        op.ptx_device_ptrs[i] = desc->buffers[i] ? desc->buffers[i]->ptr : nullptr;
    }
    op.ptx_scalar_count = desc->scalar_arg_count;
    if (desc->scalar_arg_count > 0) {
        if (desc->scalar_args == nullptr) {
            mx::detail::set_last_error("scalar_args is null when scalar_arg_count > 0");
            return MX_ERR_INVALID_ARGUMENT;
        }
        uint32_t offset = 0;
        for (uint32_t i = 0; i < desc->scalar_arg_count; ++i) {
            const uint32_t sz = desc->scalar_arg_sizes[i];
            if (sz == 0 || sz > 16) {
                mx::detail::set_last_error("invalid scalar_arg_sizes entry (must be 1..16)");
                return MX_ERR_INVALID_ARGUMENT;
            }
            op.ptx_scalar_offsets[i] = offset;
            offset += sz;
        }
        const auto* bytes = static_cast<const uint8_t*>(desc->scalar_args);
        op.ptx_scalar_bytes.assign(bytes, bytes + offset);
    }
    plan->ops.push_back(std::move(op));
    return MX_STATUS_OK;
}

} // extern "C"
