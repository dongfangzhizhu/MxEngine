#include "plan/mx_plan_internal.hpp"
#include "plan/mx_plan_abi_detail.hpp"

#include <algorithm>
#include <cstring>

using mx::plan::CompiledPlanOp;
using mx::plan::PlanOpKind;
using mx::plan::buf_fits;
using mx::plan::buf_fits_bytes;
using mx::plan::dtype_elem_size;
using mx::plan::mul_i64_safe;
using mx::plan::validate_plan_add;

namespace {

// Audit P1-2: private execution payload structs for the built-in tensor primitives.
// These remain the stable internal ABI between built-in primitive lowering (which packs
// them into CompiledPlanOp::custom_user_data) and the exec_builtin_* kernel thunks.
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

// Audit P1-2: pack a typed built-in primitive into a CompiledPlanOp::CustomOp payload.
// CustomOpRegistry is NOT involved: the exec thunk + args bytes are bound directly.
template <typename TArgs>
void push_builtin_custom_op(
    mx_plan plan, int32_t segment_id, const char* name, mx_custom_op_fn fn,
    const TArgs& args, uint32_t num_buffers, const mx_buf* buffers) {
    CompiledPlanOp op{};
    op.kind = PlanOpKind::CustomOp;
    op.segment_id = segment_id;
    op.custom_op_name = name;
    op.custom_op_fn = fn;
    op.custom_num_buffers = num_buffers;
    for (uint32_t i = 0; i < num_buffers; ++i) {
        op.custom_device_ptrs[i] = buffers[i] ? buffers[i]->ptr : nullptr;
    }
    const auto* bytes = reinterpret_cast<const uint8_t*>(&args);
    op.custom_user_data.assign(bytes, bytes + sizeof(TArgs));
    plan->ops.push_back(std::move(op));
}

// Audit P1-2: reserve the whole "mx." namespace for engine built-ins.
bool is_reserved_mx_name(const char* name) noexcept {
    // "mx." is 3 chars; strncmp stops at the first difference or NUL, so short names never match.
    return name != nullptr && std::strncmp(name, "mx.", 3) == 0;
}

} // namespace

namespace mx::plan::abi_detail {

// ---- Typed built-in tensor primitives (formerly "mx.primitive.*" CustomOpRegistry entries) ----
// Validation semantics are identical to the former validate_builtin_primitive_bounds branches.

mx_status add_builtin_transpose_2d(mx_plan plan, const mx_transpose_2d_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_transpose_2d_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t total = 0;
    const size_t in_es = dtype_elem_size(desc->in_dtype);
    const size_t out_es = dtype_elem_size(desc->out_dtype);
    if (!mul_i64_safe(desc->rows, desc->cols, &total) || in_es == 0 || out_es == 0 ||
        !buf_fits(plan->ctx, desc->x, total, in_es) ||
        !buf_fits(plan->ctx, desc->out, total, out_es)) {
        mx::detail::set_last_error("mx_transpose_2d_desc invalid args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    Transpose2dArgs a{};
    a.rows = desc->rows;
    a.cols = desc->cols;
    a.in_dtype = desc->in_dtype;
    a.out_dtype = desc->out_dtype;
    const mx_buf bufs[2] = { desc->x, desc->out };
    push_builtin_custom_op(plan, desc->segment_id, "builtin.transpose_2d", &exec_builtin_transpose_2d, a, 2, bufs);
    return MX_STATUS_OK;
}

mx_status add_builtin_copy(mx_plan plan, const mx_copy_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_copy_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->bytes == 0 ||
        !buf_fits_bytes(plan->ctx, desc->x, desc->bytes) ||
        !buf_fits_bytes(plan->ctx, desc->out, desc->bytes)) {
        mx::detail::set_last_error("mx_copy_desc invalid args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CopyBytesArgs a{};
    a.bytes = desc->bytes;
    const mx_buf bufs[2] = { desc->x, desc->out };
    push_builtin_custom_op(plan, desc->segment_id, "builtin.copy", &exec_builtin_copy_bytes, a, 2, bufs);
    return MX_STATUS_OK;
}

mx_status add_builtin_cast(mx_plan plan, const mx_cast_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_cast_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    const size_t in_es = dtype_elem_size(desc->in_dtype);
    const size_t out_es = dtype_elem_size(desc->out_dtype);
    if (desc->count <= 0 || in_es == 0 || out_es == 0 ||
        !buf_fits(plan->ctx, desc->x, desc->count, in_es) ||
        !buf_fits(plan->ctx, desc->out, desc->count, out_es)) {
        mx::detail::set_last_error("mx_cast_desc invalid args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    ElemCastArgs a{};
    a.count = desc->count;
    a.in_dtype = desc->in_dtype;
    a.out_dtype = desc->out_dtype;
    const mx_buf bufs[2] = { desc->x, desc->out };
    push_builtin_custom_op(plan, desc->segment_id, "builtin.cast", &exec_builtin_cast, a, 2, bufs);
    return MX_STATUS_OK;
}

mx_status add_builtin_softmax(mx_plan plan, const mx_softmax_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_softmax_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t total = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if (desc->rows <= 0 || desc->cols <= 0 || es == 0 || !mul_i64_safe(desc->rows, desc->cols, &total) ||
        !buf_fits(plan->ctx, desc->x, total, es) ||
        !buf_fits(plan->ctx, desc->out, total, es)) {
        mx::detail::set_last_error("mx_softmax_desc invalid args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    SoftmaxArgs a{};
    a.rows = desc->rows;
    a.cols = desc->cols;
    a.dtype = desc->dtype;
    const mx_buf bufs[2] = { desc->x, desc->out };
    push_builtin_custom_op(plan, desc->segment_id, "builtin.softmax", &exec_builtin_softmax, a, 2, bufs);
    return MX_STATUS_OK;
}

mx_status add_builtin_permute(mx_plan plan, const mx_permute_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_permute_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t total = 1;
    const size_t in_es = dtype_elem_size(desc->in_dtype);
    const size_t out_es = dtype_elem_size(desc->out_dtype);
    if (desc->rank < 1 || desc->rank > 8 || in_es == 0 || out_es == 0) {
        mx::detail::set_last_error("mx_permute_desc invalid rank or dtype");
        return MX_ERR_INVALID_ARGUMENT;
    }
    bool seen[8] = {};
    for (int32_t d = 0; d < desc->rank; ++d) {
        if (desc->in_shape[d] <= 0 || desc->perm[d] < 0 || desc->perm[d] >= desc->rank || seen[desc->perm[d]] ||
            !mul_i64_safe(total, desc->in_shape[d], &total)) {
            mx::detail::set_last_error("mx_permute_desc invalid shape or permutation");
            return MX_ERR_INVALID_ARGUMENT;
        }
        seen[desc->perm[d]] = true;
    }
    if (!buf_fits(plan->ctx, desc->x, total, in_es) ||
        !buf_fits(plan->ctx, desc->out, total, out_es)) {
        mx::detail::set_last_error("mx_permute_desc buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    PermuteArgs a{};
    a.rank = desc->rank;
    a.in_dtype = desc->in_dtype;
    a.out_dtype = desc->out_dtype;
    std::memcpy(a.in_shape, desc->in_shape, sizeof(a.in_shape));
    std::memcpy(a.perm, desc->perm, sizeof(a.perm));
    const mx_buf bufs[2] = { desc->x, desc->out };
    push_builtin_custom_op(plan, desc->segment_id, "builtin.permute", &exec_builtin_permute, a, 2, bufs);
    return MX_STATUS_OK;
}

mx_status add_builtin_slice(mx_plan plan, const mx_slice_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_slice_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    const size_t es = dtype_elem_size(desc->dtype);
    int64_t in_total = 1, out_total = 1;
    if (desc->rank < 1 || desc->rank > 8 || es == 0) {
        mx::detail::set_last_error("mx_slice_desc invalid rank or dtype");
        return MX_ERR_INVALID_ARGUMENT;
    }
    for (int32_t d = 0; d < desc->rank; ++d) {
        if (desc->in_shape[d] <= 0 || desc->out_shape[d] < 0 || desc->steps[d] == 0 ||
            !mul_i64_safe(in_total, desc->in_shape[d], &in_total) ||
            !mul_i64_safe(out_total, desc->out_shape[d], &out_total)) {
            mx::detail::set_last_error("mx_slice_desc invalid shape or step");
            return MX_ERR_INVALID_ARGUMENT;
        }
        if (desc->out_shape[d] > 0) {
            const int64_t last = static_cast<int64_t>(desc->starts[d]) +
                                 static_cast<int64_t>(desc->out_shape[d] - 1) * desc->steps[d];
            const int64_t lo = std::min<int64_t>(desc->starts[d], last);
            const int64_t hi = std::max<int64_t>(desc->starts[d], last);
            if (lo < 0 || hi >= desc->in_shape[d]) {
                mx::detail::set_last_error("mx_slice_desc indices out of range");
                return MX_ERR_INVALID_ARGUMENT;
            }
        }
    }
    if (!buf_fits(plan->ctx, desc->x, in_total, es) ||
        !buf_fits(plan->ctx, desc->out, out_total, es)) {
        mx::detail::set_last_error("mx_slice_desc buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    SliceArgs a{};
    a.rank = desc->rank;
    a.dtype = desc->dtype;
    std::memcpy(a.in_shape, desc->in_shape, sizeof(a.in_shape));
    std::memcpy(a.out_shape, desc->out_shape, sizeof(a.out_shape));
    std::memcpy(a.starts, desc->starts, sizeof(a.starts));
    std::memcpy(a.steps, desc->steps, sizeof(a.steps));
    const mx_buf bufs[2] = { desc->x, desc->out };
    push_builtin_custom_op(plan, desc->segment_id, "builtin.slice", &exec_builtin_slice, a, 2, bufs);
    return MX_STATUS_OK;
}

mx_status add_builtin_broadcast_add_ch(mx_plan plan, const mx_broadcast_add_ch_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_broadcast_add_ch_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t total = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if (!mul_i64_safe(desc->channels, desc->hw, &total) || es == 0 ||
        !buf_fits(plan->ctx, desc->x, total, es) ||
        !buf_fits(plan->ctx, desc->bias, desc->channels, es) ||
        !buf_fits(plan->ctx, desc->out, total, es)) {
        mx::detail::set_last_error("mx_broadcast_add_ch_desc invalid args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    BroadcastAddChArgs a{};
    a.channels = desc->channels;
    a.hw = desc->hw;
    a.dtype = desc->dtype;
    const mx_buf bufs[3] = { desc->x, desc->bias, desc->out };
    push_builtin_custom_op(plan, desc->segment_id, "builtin.broadcast_add_ch", &exec_builtin_broadcast_add_ch, a, 3, bufs);
    return MX_STATUS_OK;
}

mx_status add_builtin_elem_binary_bc(mx_plan plan, const mx_elem_binary_bc_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_elem_binary_bc_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t total = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if (!mul_i64_safe(desc->rows, desc->cols, &total) || es == 0 ||
        desc->op_code < 0 || desc->op_code > 3 || desc->bc_mode < 0 || desc->bc_mode > 3) {
        mx::detail::set_last_error("mx_elem_binary_bc_desc invalid args");
        return MX_ERR_INVALID_ARGUMENT;
    }
    int64_t b_elems = total;
    if (desc->bc_mode == 1) b_elems = desc->cols;
    else if (desc->bc_mode == 2) b_elems = desc->rows;
    else if (desc->bc_mode == 3) b_elems = 1;
    if (!buf_fits(plan->ctx, desc->a, total, es) ||
        !buf_fits(plan->ctx, desc->b, b_elems, es) ||
        !buf_fits(plan->ctx, desc->out, total, es)) {
        mx::detail::set_last_error("mx_elem_binary_bc_desc buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    ElemBinaryBcArgs a{};
    a.rows = desc->rows;
    a.cols = desc->cols;
    a.dtype = desc->dtype;
    a.op_code = desc->op_code;
    a.bc_mode = desc->bc_mode;
    const mx_buf bufs[3] = { desc->a, desc->b, desc->out };
    push_builtin_custom_op(plan, desc->segment_id, "builtin.elem_binary_bc", &exec_builtin_elem_binary_bc, a, 3, bufs);
    return MX_STATUS_OK;
}

mx_status add_builtin_elem_binary_nd(mx_plan plan, const mx_elem_binary_nd_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_elem_binary_nd_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    const size_t es = dtype_elem_size(desc->dtype);
    int64_t a_total = 1, b_total = 1, out_total = 1;
    if (desc->rank < 1 || desc->rank > 8 || es == 0 || desc->op_code < 0 || desc->op_code > 3) {
        mx::detail::set_last_error("mx_elem_binary_nd_desc invalid args");
        return MX_ERR_INVALID_ARGUMENT;
    }
    for (int32_t d = 0; d < desc->rank; ++d) {
        if (desc->out_shape[d] <= 0 || desc->a_shape[d] <= 0 || desc->b_shape[d] <= 0 ||
            (desc->a_shape[d] != 1 && desc->a_shape[d] != desc->out_shape[d]) ||
            (desc->b_shape[d] != 1 && desc->b_shape[d] != desc->out_shape[d]) ||
            !mul_i64_safe(a_total, desc->a_shape[d], &a_total) ||
            !mul_i64_safe(b_total, desc->b_shape[d], &b_total) ||
            !mul_i64_safe(out_total, desc->out_shape[d], &out_total)) {
            mx::detail::set_last_error("mx_elem_binary_nd_desc incompatible broadcast shapes");
            return MX_ERR_INVALID_ARGUMENT;
        }
    }
    if (!buf_fits(plan->ctx, desc->a, a_total, es) ||
        !buf_fits(plan->ctx, desc->b, b_total, es) ||
        !buf_fits(plan->ctx, desc->out, out_total, es)) {
        mx::detail::set_last_error("mx_elem_binary_nd_desc buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    ElemBinaryNdArgs a{};
    a.rank = desc->rank;
    a.dtype = desc->dtype;
    a.op_code = desc->op_code;
    std::memcpy(a.a_shape, desc->a_shape, sizeof(a.a_shape));
    std::memcpy(a.b_shape, desc->b_shape, sizeof(a.b_shape));
    std::memcpy(a.out_shape, desc->out_shape, sizeof(a.out_shape));
    const mx_buf bufs[3] = { desc->a, desc->b, desc->out };
    push_builtin_custom_op(plan, desc->segment_id, "builtin.elem_binary_nd", &exec_builtin_elem_binary_nd, a, 3, bufs);
    return MX_STATUS_OK;
}

mx_status add_builtin_sincos_embedding(mx_plan plan, const mx_sincos_embedding_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_sincos_embedding_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t out_total = 0;
    if (desc->count <= 0 || desc->dim <= 0 || (desc->dim % 2) != 0 || desc->dtype != MX_DTYPE_F32 ||
        desc->flip_sin_to_cos < 0 || desc->flip_sin_to_cos > 1 ||
        !mul_i64_safe(desc->count, desc->dim, &out_total) ||
        !buf_fits(plan->ctx, desc->x, desc->count, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->out, out_total, sizeof(float))) {
        mx::detail::set_last_error("mx_sincos_embedding_desc invalid args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    SinCosEmbeddingArgs a{};
    a.count = desc->count;
    a.dim = desc->dim;
    a.dtype = desc->dtype;
    a.flip_sin_to_cos = desc->flip_sin_to_cos;
    const mx_buf bufs[2] = { desc->x, desc->out };
    push_builtin_custom_op(plan, desc->segment_id, "builtin.sincos_embedding", &exec_builtin_sincos_embedding, a, 2, bufs);
    return MX_STATUS_OK;
}

mx_status add_builtin_quick_gelu(mx_plan plan, const mx_elem_unary_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_elem_unary_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->dtype != MX_DTYPE_BF16 && desc->dtype != MX_DTYPE_F32) {
        mx::detail::set_last_error("mx_elem_unary_desc quick_gelu supports bf16 and f32 only");
        return MX_ERR_UNSUPPORTED;
    }
    const size_t es = dtype_elem_size(desc->dtype);
    // QuickGeluArgs carries a 32-bit count (legacy layout); reject values that would wrap.
    if (desc->count <= 0 || desc->count > INT32_MAX || es == 0 ||
        !buf_fits(plan->ctx, desc->x, desc->count, es) ||
        !buf_fits(plan->ctx, desc->out, desc->count, es)) {
        mx::detail::set_last_error("mx_elem_unary_desc invalid args or buffer bounds exceeded (quick_gelu)");
        return MX_ERR_INVALID_ARGUMENT;
    }
    QuickGeluArgs a{};
    a.count = static_cast<int32_t>(desc->count);
    a.dtype = desc->dtype;
    const mx_buf bufs[2] = { desc->x, desc->out };
    push_builtin_custom_op(plan, desc->segment_id, "builtin.quick_gelu", &exec_builtin_quick_gelu, a, 2, bufs);
    return MX_STATUS_OK;
}

} // namespace mx::plan::abi_detail

extern "C" {

MX_API mx_status mx_register_custom_op(const char* op_name, mx_custom_op_fn fn) {
    mx::detail::set_last_error("");
    if (is_reserved_mx_name(op_name)) {
        mx::detail::set_last_error("mx_register_custom_op: 'mx.' prefix is reserved for engine built-in ops; use typed ABI v2 families (mx_plan_add_linear/conv/norm/activation/binary/attention/layout/embedding/quantize/transform/state)");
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
    if (is_reserved_mx_name(desc->op_name)) {
        mx::detail::set_last_error("mx_plan_add_custom_op: 'mx.' prefix is reserved; built-in primitives now use typed ABI v2 family functions (mx_plan_add_layout/binary/activation/embedding)");
        return MX_ERR_INVALID_ARGUMENT;
    }
    mx_custom_op_fn fn = mx::plan::CustomOpRegistry::instance().lookup(desc->op_name);
    if (fn == nullptr) {
        mx::detail::set_last_error("custom op is not registered");
        return MX_ERR_UNSUPPORTED;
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
