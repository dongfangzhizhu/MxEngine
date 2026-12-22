#pragma once

#include "mxengine/mx_abi.h"

#include <mutex>
#include <string>
#include <unordered_map>

namespace mx::plan {

/// Thread-safe extensible custom-op registry (Audit P2-02).
/// Allows model plugins and custom CUDA libraries to register named execution callbacks
/// that integrate directly into compiled mx_plan instances and CUDA Graph capture without
/// editing mx_plan.cpp.
class CustomOpRegistry final {
public:
    static CustomOpRegistry& instance() noexcept {
        static CustomOpRegistry reg;
        return reg;
    }

    mx_status register_op(const char* op_name, mx_custom_op_fn fn) noexcept {
        if (op_name == nullptr || op_name[0] == '\0' || fn == nullptr) {
            return MX_ERR_INVALID_ARGUMENT;
        }
        try {
            std::lock_guard<std::mutex> lock(mu_);
            handlers_[std::string(op_name)] = fn;
            return MX_STATUS_OK;
        } catch (...) {
            return MX_ERR_RESOURCE_EXHAUSTED;
        }
    }

    mx_custom_op_fn lookup(const std::string& op_name) const noexcept {
        try {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = handlers_.find(op_name);
            return (it != handlers_.end()) ? it->second : nullptr;
        } catch (...) {
            return nullptr;
        }
    }

private:
    mutable std::mutex mu_;
    std::unordered_map<std::string, mx_custom_op_fn> handlers_;
};

} // namespace mx::plan
