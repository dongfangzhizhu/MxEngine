#include "plan/mx_plan_internal.hpp"

using mx::plan::CompiledPlanOp;
using mx::plan::PlanOpKind;
using mx::plan::validate_plan_add;

extern "C" {

MX_API mx_status mx_register_custom_op(const char* op_name, mx_custom_op_fn fn) {
    mx::detail::set_last_error("");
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
