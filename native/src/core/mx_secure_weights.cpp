#include "core/mx_internal.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#else
#include <dlfcn.h>
#endif

namespace {

// Secure memory wipe that cannot be optimized out by compiler (Audit H08, I03).
void secure_wipe(void* ptr, size_t len) noexcept {
    if (!ptr || len == 0) return;
#if defined(_WIN32)
    SecureZeroMemory(ptr, len);
#else
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    for (size_t i = 0; i < len; ++i) p[i] = 0;
#endif
}

// ============================================================================
// Audited OS Cryptography Dynamic Bindings (Audit I03 — ZERO hand-rolled crypto!)
//   - Windows: FIPS-140-2 Windows CNG (bcrypt.dll) for AES-256-GCM;
//              optional dynamic OpenSSL 3 / libsodium for ChaCha20-Poly1305 & Ed25519.
//   - Linux:   System OpenSSL 3 (libcrypto.so.3) for AES-256-GCM,
//              ChaCha20-Poly1305, and constant-time EVP_PKEY_ED25519.
// ============================================================================
struct OpenSslApi {
    bool loaded = false;
    void* (*evp_cipher_ctx_new)() = nullptr;
    void  (*evp_cipher_ctx_free)(void*) = nullptr;
    const void* (*evp_aes_256_gcm)() = nullptr;
    const void* (*evp_chacha20_poly1305)() = nullptr;
    int   (*evp_decrypt_init_ex)(void*, const void*, void*, const uint8_t*, const uint8_t*) = nullptr;
    int   (*evp_cipher_ctx_ctrl)(void*, int, int, void*) = nullptr;
    int   (*evp_decrypt_update)(void*, uint8_t*, int*, const uint8_t*, int) = nullptr;
    int   (*evp_decrypt_final_ex)(void*, uint8_t*, int*) = nullptr;
    void* (*evp_pkey_new_raw_pub)(int, void*, const uint8_t*, size_t) = nullptr;
    void  (*evp_pkey_free)(void*) = nullptr;
    void* (*evp_md_ctx_new)() = nullptr;
    void  (*evp_md_ctx_free)(void*) = nullptr;
    int   (*evp_digest_verify_init)(void*, void**, const void*, void*, void*) = nullptr;
    int   (*evp_digest_verify)(void*, const uint8_t*, size_t, const uint8_t*, size_t) = nullptr;
    void  (*openssl_cleanse)(void*, size_t) = nullptr;
};

static const OpenSslApi& get_openssl() noexcept {
    static OpenSslApi api = []() {
        OpenSslApi a{};
#if defined(_WIN32)
        HMODULE lib = LoadLibraryA("libcrypto-3-x64.dll");
        if (!lib) lib = LoadLibraryA("libcrypto-3.dll");
        auto sym = [&](const char* name) -> void* { return lib ? reinterpret_cast<void*>(GetProcAddress(lib, name)) : nullptr; };
#else
        void* lib = dlopen("libcrypto.so.3", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libcrypto.so", RTLD_LAZY | RTLD_LOCAL);
        auto sym = [&](const char* name) -> void* { return lib ? dlsym(lib, name) : nullptr; };
#endif
        if (!lib) return a;
        a.evp_cipher_ctx_new = reinterpret_cast<void* (*)()>(sym("EVP_CIPHER_CTX_new"));
        a.evp_cipher_ctx_free = reinterpret_cast<void (*)(void*)>(sym("EVP_CIPHER_CTX_free"));
        a.evp_aes_256_gcm = reinterpret_cast<const void* (*)()>(sym("EVP_aes_256_gcm"));
        a.evp_chacha20_poly1305 = reinterpret_cast<const void* (*)()>(sym("EVP_chacha20_poly1305"));
        a.evp_decrypt_init_ex = reinterpret_cast<int (*)(void*, const void*, void*, const uint8_t*, const uint8_t*)>(sym("EVP_DecryptInit_ex"));
        a.evp_cipher_ctx_ctrl = reinterpret_cast<int (*)(void*, int, int, void*)>(sym("EVP_CIPHER_CTX_ctrl"));
        a.evp_decrypt_update = reinterpret_cast<int (*)(void*, uint8_t*, int*, const uint8_t*, int)>(sym("EVP_DecryptUpdate"));
        a.evp_decrypt_final_ex = reinterpret_cast<int (*)(void*, uint8_t*, int*)>(sym("EVP_DecryptFinal_ex"));
        a.evp_pkey_new_raw_pub = reinterpret_cast<void* (*)(int, void*, const uint8_t*, size_t)>(sym("EVP_PKEY_new_raw_public_key"));
        a.evp_pkey_free = reinterpret_cast<void (*)(void*)>(sym("EVP_PKEY_free"));
        a.evp_md_ctx_new = reinterpret_cast<void* (*)()>(sym("EVP_MD_CTX_new"));
        a.evp_md_ctx_free = reinterpret_cast<void (*)(void*)>(sym("EVP_MD_CTX_free"));
        a.evp_digest_verify_init = reinterpret_cast<int (*)(void*, void**, const void*, void*, void*)>(sym("EVP_DigestVerifyInit"));
        a.evp_digest_verify = reinterpret_cast<int (*)(void*, const uint8_t*, size_t, const uint8_t*, size_t)>(sym("EVP_DigestVerify"));
        a.openssl_cleanse = reinterpret_cast<void (*)(void*, size_t)>(sym("OPENSSL_cleanse"));
        a.loaded = (a.evp_cipher_ctx_new && a.evp_cipher_ctx_free && a.evp_aes_256_gcm &&
                    a.evp_decrypt_init_ex && a.evp_cipher_ctx_ctrl && a.evp_decrypt_update && a.evp_decrypt_final_ex);
        return a;
    }();
    return api;
}

#if defined(_WIN32)
mx_status decrypt_aes256_gcm_cng_to_vram(
    mx_ctx ctx,
    mx_buf dst_device,
    const uint8_t* ciphertext,
    uint64_t bytes,
    const uint8_t* key32,
    const uint8_t* nonce12,
    const uint8_t* tag16) noexcept
{
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_KEY_HANDLE key = nullptr;
    NTSTATUS nts = BCryptOpenAlgorithmProvider(&alg, BCRYPT_AES_ALGORITHM, nullptr, 0);
    if (nts != 0) {
        mx::detail::set_last_error("Windows CNG BCryptOpenAlgorithmProvider(AES) failed");
        return MX_ERR_INTERNAL_BUG;
    }
    nts = BCryptSetProperty(
        alg, BCRYPT_CHAINING_MODE,
        reinterpret_cast<PUCHAR>(const_cast<wchar_t*>(BCRYPT_CHAIN_MODE_GCM)),
        static_cast<ULONG>(sizeof(BCRYPT_CHAIN_MODE_GCM)), 0);
    if (nts != 0) {
        BCryptCloseAlgorithmProvider(alg, 0);
        mx::detail::set_last_error("Windows CNG BCryptSetProperty(GCM) failed");
        return MX_ERR_INTERNAL_BUG;
    }
    nts = BCryptGenerateSymmetricKey(alg, &key, nullptr, 0, const_cast<PUCHAR>(key32), 32, 0);
    if (nts != 0) {
        BCryptCloseAlgorithmProvider(alg, 0);
        mx::detail::set_last_error("Windows CNG BCryptGenerateSymmetricKey failed");
        return MX_ERR_INTERNAL_BUG;
    }

    // Allocate non-pageable pinned plaintext staging buffer (never hits pagefile or .NET managed heap!)
    void* pinned_plain = nullptr;
    cudaError_t ce = cudaHostAlloc(&pinned_plain, static_cast<size_t>(bytes), cudaHostAllocDefault);
    if (ce != cudaSuccess) {
        BCryptDestroyKey(key);
        BCryptCloseAlgorithmProvider(alg, 0);
        return mx::detail::map_cuda_error(ce, "cudaHostAlloc(cng_aes_gcm)");
    }

    BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO auth{};
    BCRYPT_INIT_AUTH_MODE_INFO(auth);
    auth.pbNonce = const_cast<PUCHAR>(nonce12);
    auth.cbNonce = 12;
    auth.pbTag = const_cast<PUCHAR>(tag16);
    auth.cbTag = 16;

    ULONG out_len = 0;
    nts = BCryptDecrypt(
        key,
        const_cast<PUCHAR>(ciphertext),
        static_cast<ULONG>(bytes),
        &auth,
        nullptr, 0,
        static_cast<PUCHAR>(pinned_plain),
        static_cast<ULONG>(bytes),
        &out_len,
        0);

    BCryptDestroyKey(key);
    BCryptCloseAlgorithmProvider(alg, 0);

    if (nts != 0 || out_len != static_cast<ULONG>(bytes)) {
        secure_wipe(pinned_plain, static_cast<size_t>(bytes));
        cudaFreeHost(pinned_plain);
        mx::detail::set_last_error("Windows CNG AES-256-GCM authentication tag verification failed (tampered or wrong key)");
        return MX_ERR_INVALID_ARGUMENT;
    }

    ce = cudaMemcpyAsync(dst_device->ptr, pinned_plain, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, ctx->compute_stream);
    cudaError_t se = (ce == cudaSuccess) ? cudaStreamSynchronize(ctx->compute_stream) : ce;
    secure_wipe(pinned_plain, static_cast<size_t>(bytes));
    cudaFreeHost(pinned_plain);
    if (se != cudaSuccess) {
        return mx::detail::map_cuda_error(se, "cudaMemcpyAsync(cng_aes_gcm)");
    }
    return MX_STATUS_OK;
}
#endif

mx_status decrypt_openssl_aead_to_vram(
    mx_ctx ctx,
    mx_buf dst_device,
    int32_t alg,
    const uint8_t* ciphertext,
    uint64_t bytes,
    const uint8_t* key32,
    const uint8_t* nonce12,
    const uint8_t* tag16) noexcept
{
    const OpenSslApi& ssl = get_openssl();
    if (!ssl.loaded) {
        mx::detail::set_last_error("OpenSSL 3 libcrypto is not installed on this host");
        return MX_ERR_UNSUPPORTED;
    }
    const void* cipher = (alg == 1) ? (ssl.evp_chacha20_poly1305 ? ssl.evp_chacha20_poly1305() : nullptr)
                                    : ssl.evp_aes_256_gcm();
    if (!cipher) {
        mx::detail::set_last_error("Requested AEAD cipher is not supported by OpenSSL libcrypto");
        return MX_ERR_UNSUPPORTED;
    }

    void* pinned_plain = nullptr;
    cudaError_t ce = cudaHostAlloc(&pinned_plain, static_cast<size_t>(bytes), cudaHostAllocDefault);
    if (ce != cudaSuccess) {
        return mx::detail::map_cuda_error(ce, "cudaHostAlloc(openssl_aead)");
    }

    // OpenSSL EVP_CTRL_AEAD_SET_IVLEN = 0x9, EVP_CTRL_AEAD_SET_TAG = 0x11
    constexpr int kEvpCtrlAeadSetIvlen = 0x9;
    constexpr int kEvpCtrlAeadSetTag = 0x11;
    void* evp = ssl.evp_cipher_ctx_new();
    bool ok = false;
    if (evp) {
        int out_len = 0;
        int fin_len = 0;
        if (ssl.evp_decrypt_init_ex(evp, cipher, nullptr, nullptr, nullptr) == 1 &&
            ssl.evp_cipher_ctx_ctrl(evp, kEvpCtrlAeadSetIvlen, 12, nullptr) == 1 &&
            ssl.evp_decrypt_init_ex(evp, nullptr, nullptr, key32, nonce12) == 1)
        {
            uint64_t off = 0;
            bool upd_ok = true;
            while (off < bytes) {
                int chunk = static_cast<int>(std::min<uint64_t>(bytes - off, 1ULL << 30));
                int written = 0;
                if (ssl.evp_decrypt_update(evp, static_cast<uint8_t*>(pinned_plain) + off, &written, ciphertext + off, chunk) != 1) {
                    upd_ok = false;
                    break;
                }
                off += static_cast<uint64_t>(chunk);
                out_len += written;
            }
            if (upd_ok &&
                ssl.evp_cipher_ctx_ctrl(evp, kEvpCtrlAeadSetTag, 16, const_cast<uint8_t*>(tag16)) == 1 &&
                ssl.evp_decrypt_final_ex(evp, static_cast<uint8_t*>(pinned_plain) + off, &fin_len) == 1)
            {
                ok = true;
            }
        }
        ssl.evp_cipher_ctx_free(evp);
    }

    if (!ok) {
        if (ssl.openssl_cleanse) ssl.openssl_cleanse(pinned_plain, static_cast<size_t>(bytes));
        else secure_wipe(pinned_plain, static_cast<size_t>(bytes));
        cudaFreeHost(pinned_plain);
        mx::detail::set_last_error("OpenSSL 3 AEAD authentication tag verification failed (tampered or wrong key)");
        return MX_ERR_INVALID_ARGUMENT;
    }

    ce = cudaMemcpyAsync(dst_device->ptr, pinned_plain, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, ctx->compute_stream);
    cudaError_t se = (ce == cudaSuccess) ? cudaStreamSynchronize(ctx->compute_stream) : ce;
    if (ssl.openssl_cleanse) ssl.openssl_cleanse(pinned_plain, static_cast<size_t>(bytes));
    else secure_wipe(pinned_plain, static_cast<size_t>(bytes));
    cudaFreeHost(pinned_plain);
    if (se != cudaSuccess) {
        return mx::detail::map_cuda_error(se, "cudaMemcpyAsync(openssl_aead)");
    }
    return MX_STATUS_OK;
}

} // namespace

extern "C" {

MX_API mx_status mx_buf_upload_encrypted_aead(
    mx_ctx ctx,
    mx_buf dst_device,
    int32_t alg,
    const uint8_t* ciphertext,
    uint64_t bytes,
    const uint8_t* key32,
    const uint8_t* nonce12,
    const uint8_t* tag16)
{
    mx::detail::set_last_error("");
    if (!ctx || !dst_device || !ciphertext || !key32 || !nonce12 || !tag16 || bytes == 0) {
        mx::detail::set_last_error("invalid arguments to mx_buf_upload_encrypted_aead");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (bytes > dst_device->size_bytes) {
        mx::detail::set_last_error("encrypted payload exceeds destination GPU buffer size");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (alg != 0 && alg != 1) {
        mx::detail::set_last_error("mx_buf_upload_encrypted_aead supports alg=0 (AES-256-GCM) or alg=1 (ChaCha20-Poly1305)");
        return MX_ERR_UNSUPPORTED;
    }

#if defined(_WIN32)
    if (alg == 0) {
        return decrypt_aes256_gcm_cng_to_vram(ctx, dst_device, ciphertext, bytes, key32, nonce12, tag16);
    }
    return decrypt_openssl_aead_to_vram(ctx, dst_device, alg, ciphertext, bytes, key32, nonce12, tag16);
#else
    return decrypt_openssl_aead_to_vram(ctx, dst_device, alg, ciphertext, bytes, key32, nonce12, tag16);
#endif
}

MX_API mx_status mx_buf_upload_encrypted_chacha20(
    mx_ctx ctx,
    mx_buf dst_device,
    const uint8_t* ciphertext,
    uint64_t bytes,
    const uint8_t* key32,
    const uint8_t* nonce12,
    const uint8_t* tag16)
{
    return mx_buf_upload_encrypted_aead(ctx, dst_device, /*alg=1 ChaCha20-Poly1305*/ 1, ciphertext, bytes, key32, nonce12, tag16);
}

MX_API mx_status mx_crypto_ed25519_verify(
    const uint8_t* pubkey32,
    const uint8_t* msg,
    uint64_t msg_len,
    const uint8_t* sig64,
    int32_t* out_valid)
{
    mx::detail::set_last_error("");
    if (!pubkey32 || !sig64 || !out_valid || (msg_len > 0 && !msg)) {
        mx::detail::set_last_error("invalid arguments to mx_crypto_ed25519_verify");
        return MX_ERR_INVALID_ARGUMENT;
    }
    *out_valid = 0;

    const OpenSslApi& ssl = get_openssl();
    if (!ssl.loaded || !ssl.evp_pkey_new_raw_pub || !ssl.evp_md_ctx_new || !ssl.evp_digest_verify_init || !ssl.evp_digest_verify) {
        mx::detail::set_last_error("OpenSSL 3 EVP_PKEY_ED25519 not available on this host");
        return MX_ERR_UNSUPPORTED;
    }

    // OpenSSL NID_ED25519 = 1087
    constexpr int kEvpPkeyEd25519 = 1087;
    void* pkey = ssl.evp_pkey_new_raw_pub(kEvpPkeyEd25519, nullptr, pubkey32, 32);
    if (!pkey) {
        mx::detail::set_last_error("OpenSSL rejected invalid Ed25519 public key");
        return MX_STATUS_OK; // out_valid remains 0
    }
    void* mdctx = ssl.evp_md_ctx_new();
    if (!mdctx) {
        ssl.evp_pkey_free(pkey);
        return MX_ERR_RESOURCE_EXHAUSTED;
    }

    if (ssl.evp_digest_verify_init(mdctx, nullptr, nullptr, nullptr, pkey) == 1 &&
        ssl.evp_digest_verify(mdctx, sig64, 64, msg, static_cast<size_t>(msg_len)) == 1)
    {
        *out_valid = 1;
    }

    ssl.evp_md_ctx_free(mdctx);
    ssl.evp_pkey_free(pkey);
    return MX_STATUS_OK;
}

} // extern "C"
