#include "core/mx_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace {

// Guaranteed compiler-resistant memory wipe so decrypted plaintext weights NEVER linger in host RAM (Audit H08)
void secure_wipe(void* ptr, size_t len) noexcept {
    if (!ptr || len == 0) return;
#if defined(_WIN32)
    SecureZeroMemory(ptr, len);
#else
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    while (len--) *p++ = 0;
#endif
}

// Self-contained RFC-8439 ChaCha20 + Poly1305 AEAD (zero external crypto dependency, AGENTS.md C-04)
inline uint32_t rotl32(uint32_t v, int n) noexcept { return (v << n) | (v >> (32 - n)); }

inline uint32_t load_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void store_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void qr(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) noexcept {
    a += b; d ^= a; d = rotl32(d, 16);
    c += d; b ^= c; b = rotl32(b, 12);
    a += b; d ^= a; d = rotl32(d, 8);
    c += d; b ^= c; b = rotl32(b, 7);
}

void chacha20_block(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12], uint8_t out[64]) noexcept {
    uint32_t state[16] = {
        0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
        load_le32(key + 0),  load_le32(key + 4),  load_le32(key + 8),  load_le32(key + 12),
        load_le32(key + 16), load_le32(key + 20), load_le32(key + 24), load_le32(key + 28),
        counter, load_le32(nonce + 0), load_le32(nonce + 4), load_le32(nonce + 8)
    };
    uint32_t w[16];
    std::memcpy(w, state, sizeof(w));
    for (int i = 0; i < 10; ++i) {
        qr(w[0], w[4], w[8],  w[12]);
        qr(w[1], w[5], w[9],  w[13]);
        qr(w[2], w[6], w[10], w[14]);
        qr(w[3], w[7], w[11], w[15]);
        qr(w[0], w[5], w[10], w[15]);
        qr(w[1], w[6], w[11], w[12]);
        qr(w[2], w[7], w[8],  w[13]);
        qr(w[3], w[4], w[9],  w[14]);
    }
    for (int i = 0; i < 16; ++i) store_le32(out + i * 4, w[i] + state[i]);
    secure_wipe(state, sizeof(state));
    secure_wipe(w, sizeof(w));
}

// RFC-8439 Poly1305 (radix 2^26, portable 64-bit arithmetic)
struct Poly1305State {
    uint32_t r[5]{};
    uint32_t h[5]{};
    uint32_t pad[4]{};
};

void poly1305_init(Poly1305State& st, const uint8_t key32[32]) noexcept {
    st.r[0] = (load_le32(key32 + 0)) & 0x3ffffffu;
    st.r[1] = (load_le32(key32 + 3) >> 2) & 0x3ffff03u;
    st.r[2] = (load_le32(key32 + 6) >> 4) & 0x3ffc0ffu;
    st.r[3] = (load_le32(key32 + 9) >> 6) & 0x3f03fffu;
    st.r[4] = (load_le32(key32 + 12) >> 8) & 0x00fffffu;
    std::memset(st.h, 0, sizeof(st.h));
    st.pad[0] = load_le32(key32 + 16);
    st.pad[1] = load_le32(key32 + 20);
    st.pad[2] = load_le32(key32 + 24);
    st.pad[3] = load_le32(key32 + 28);
}

void poly1305_block(Poly1305State& st, const uint8_t* m, size_t len, bool is_final_partial) noexcept {
    uint8_t tmp[16]{};
    const uint8_t* src = m;
    uint32_t hibit = 1u << 24;
    if (len < 16) {
        std::memcpy(tmp, m, len);
        tmp[len] = 1;
        src = tmp;
        hibit = is_final_partial ? 0u : (1u << 24);
    }

    uint32_t h0 = st.h[0] + (load_le32(src + 0) & 0x3ffffffu);
    uint32_t h1 = st.h[1] + ((load_le32(src + 3) >> 2) & 0x3ffffffu);
    uint32_t h2 = st.h[2] + ((load_le32(src + 6) >> 4) & 0x3ffffffu);
    uint32_t h3 = st.h[3] + ((load_le32(src + 9) >> 6) & 0x3ffffffu);
    uint32_t h4 = st.h[4] + ((load_le32(src + 12) >> 8) | hibit);

    uint32_t r0 = st.r[0], r1 = st.r[1], r2 = st.r[2], r3 = st.r[3], r4 = st.r[4];
    uint32_t s1 = r1 * 5, s2 = r2 * 5, s3 = r3 * 5, s4 = r4 * 5;

    uint64_t d0 = (uint64_t)h0 * r0 + (uint64_t)h1 * s4 + (uint64_t)h2 * s3 + (uint64_t)h3 * s2 + (uint64_t)h4 * s1;
    uint64_t d1 = (uint64_t)h0 * r1 + (uint64_t)h1 * r0 + (uint64_t)h2 * s4 + (uint64_t)h3 * s3 + (uint64_t)h4 * s2;
    uint64_t d2 = (uint64_t)h0 * r2 + (uint64_t)h1 * r1 + (uint64_t)h2 * r0 + (uint64_t)h3 * s4 + (uint64_t)h4 * s3;
    uint64_t d3 = (uint64_t)h0 * r3 + (uint64_t)h1 * r2 + (uint64_t)h2 * r1 + (uint64_t)h3 * r0 + (uint64_t)h4 * s4;
    uint64_t d4 = (uint64_t)h0 * r4 + (uint64_t)h1 * r3 + (uint64_t)h2 * r2 + (uint64_t)h3 * r1 + (uint64_t)h4 * r0;

    uint32_t c = static_cast<uint32_t>(d0 >> 26); h0 = static_cast<uint32_t>(d0) & 0x3ffffffu;
    d1 += c; c = static_cast<uint32_t>(d1 >> 26); h1 = static_cast<uint32_t>(d1) & 0x3ffffffu;
    d2 += c; c = static_cast<uint32_t>(d2 >> 26); h2 = static_cast<uint32_t>(d2) & 0x3ffffffu;
    d3 += c; c = static_cast<uint32_t>(d3 >> 26); h3 = static_cast<uint32_t>(d3) & 0x3ffffffu;
    d4 += c; c = static_cast<uint32_t>(d4 >> 26); h4 = static_cast<uint32_t>(d4) & 0x3ffffffu;
    h0 += c * 5; c = h0 >> 26; h0 &= 0x3ffffffu;
    h1 += c;

    st.h[0] = h0; st.h[1] = h1; st.h[2] = h2; st.h[3] = h3; st.h[4] = h4;
}

void poly1305_finish(Poly1305State& st, uint8_t tag[16]) noexcept {
    uint32_t h0 = st.h[0], h1 = st.h[1], h2 = st.h[2], h3 = st.h[3], h4 = st.h[4];
    uint32_t c = h1 >> 26; h1 &= 0x3ffffffu;
    h2 += c; c = h2 >> 26; h2 &= 0x3ffffffu;
    h3 += c; c = h3 >> 26; h3 &= 0x3ffffffu;
    h4 += c; c = h4 >> 26; h4 &= 0x3ffffffu;
    h0 += c * 5; c = h0 >> 26; h0 &= 0x3ffffffu;
    h1 += c;

    uint32_t g0 = h0 + 5; c = g0 >> 26; g0 &= 0x3ffffffu;
    uint32_t g1 = h1 + c; c = g1 >> 26; g1 &= 0x3ffffffu;
    uint32_t g2 = h2 + c; c = g2 >> 26; g2 &= 0x3ffffffu;
    uint32_t g3 = h3 + c; c = g3 >> 26; g3 &= 0x3ffffffu;
    uint32_t g4 = h4 + c - (1u << 26);

    uint32_t mask = (g4 >> 31) - 1u;
    g0 &= mask; g1 &= mask; g2 &= mask; g3 &= mask; g4 &= mask;
    mask = ~mask;
    h0 = (h0 & mask) | g0; h1 = (h1 & mask) | g1; h2 = (h2 & mask) | g2; h3 = (h3 & mask) | g3; h4 = (h4 & mask) | g4;

    h0 = (h0) | (h1 << 26);
    h1 = (h1 >> 6) | (h2 << 20);
    h2 = (h2 >> 12) | (h3 << 14);
    h3 = (h3 >> 18) | (h4 << 8);

    uint64_t f = (uint64_t)h0 + st.pad[0]; h0 = static_cast<uint32_t>(f);
    f = (uint64_t)h1 + st.pad[1] + (f >> 32); h1 = static_cast<uint32_t>(f);
    f = (uint64_t)h2 + st.pad[2] + (f >> 32); h2 = static_cast<uint32_t>(f);
    f = (uint64_t)h3 + st.pad[3] + (f >> 32); h3 = static_cast<uint32_t>(f);

    store_le32(tag + 0, h0);
    store_le32(tag + 4, h1);
    store_le32(tag + 8, h2);
    store_le32(tag + 12, h3);
    secure_wipe(&st, sizeof(st));
}

bool verify_poly1305_aead_tag(
    const uint8_t key[32],
    const uint8_t nonce[12],
    const uint8_t* ciphertext,
    uint64_t ct_len,
    const uint8_t expected_tag[16]) noexcept
{
    uint8_t otk[64]{};
    chacha20_block(key, 0u, nonce, otk);
    Poly1305State poly{};
    poly1305_init(poly, otk);
    secure_wipe(otk, sizeof(otk));

    // AAD is empty; stream ciphertext in 16-byte blocks with zero-padding to 16-byte boundary (RFC-8439 §2.8)
    uint64_t off = 0;
    while (off + 16 <= ct_len) {
        poly1305_block(poly, ciphertext + off, 16, false);
        off += 16;
    }
    if (off < ct_len) {
        uint8_t padded[16]{};
        std::memcpy(padded, ciphertext + off, static_cast<size_t>(ct_len - off));
        poly1305_block(poly, padded, 16, false);
    }

    uint8_t lens[16]{}; // aad_len (8B LE = 0) || ct_len (8B LE)
    for (int i = 0; i < 8; ++i) lens[8 + i] = static_cast<uint8_t>((ct_len >> (i * 8)) & 0xFFu);
    poly1305_block(poly, lens, 16, false);

    uint8_t actual_tag[16]{};
    poly1305_finish(poly, actual_tag);

    uint8_t diff = 0;
    for (int i = 0; i < 16; ++i) diff |= static_cast<uint8_t>(actual_tag[i] ^ expected_tag[i]);
    secure_wipe(actual_tag, sizeof(actual_tag));
    return diff == 0;
}

} // namespace

extern "C" {

// Audit H08: Authenticated ChaCha20-Poly1305 streaming weight decryptor.
// Verifies Poly1305 tag first (constant-time), then decrypts in 4 MiB non-pageable pinned chunks
// directly into GPU VRAM via cudaMemcpyAsync and immediately wipes every plaintext byte via SecureZeroMemory.
MX_API mx_status mx_buf_upload_encrypted_chacha20(
    mx_ctx ctx,
    mx_buf dst_device,
    const uint8_t* ciphertext,
    uint64_t bytes,
    const uint8_t* key32,
    const uint8_t* nonce12,
    const uint8_t* tag16)
{
    mx::detail::set_last_error("");
    if (!ctx || !dst_device || !ciphertext || !key32 || !nonce12 || !tag16 || bytes == 0) {
        mx::detail::set_last_error("mx_buf_upload_encrypted_chacha20: invalid argument");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (dst_device->owner != ctx || dst_device->pool == MX_POOL_PINNED_STAGING || bytes > dst_device->size_bytes) {
        mx::detail::set_last_error("mx_buf_upload_encrypted_chacha20: destination buffer invalid or too small");
        return MX_ERR_INVALID_ARGUMENT;
    }

    if (!verify_poly1305_aead_tag(key32, nonce12, ciphertext, bytes, tag16)) {
        mx::detail::set_last_error("mx_buf_upload_encrypted_chacha20: Poly1305 authentication tag mismatch (tampered or wrong key)");
        return MX_ERR_INVALID_ARGUMENT;
    }

    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(enc_upload)");
    if (st != MX_STATUS_OK) return st;

    constexpr uint64_t kChunkBytes = 4ULL * 1024ULL * 1024ULL; // 4 MiB non-pageable pinned chunk
    const uint64_t alloc_chunk = std::min<uint64_t>(bytes, kChunkBytes);
    uint8_t* pinned_plain = nullptr;
    st = mx::detail::map_cuda_error(
        cudaHostAlloc(&pinned_plain, static_cast<size_t>(alloc_chunk), cudaHostAllocDefault),
        "cudaHostAlloc(enc_plain_chunk)");
    if (st != MX_STATUS_OK) return st;

    uint8_t keystream[64]{};
    uint32_t block_counter = 1u; // RFC-8439: counter 0 is Poly1305 OTK, encryption starts at counter 1
    uint64_t offset = 0;

    while (offset < bytes) {
        const uint64_t chunk = std::min<uint64_t>(alloc_chunk, bytes - offset);
        uint64_t pos = 0;
        while (pos < chunk) {
            chacha20_block(key32, block_counter++, nonce12, keystream);
            const uint64_t n = std::min<uint64_t>(64ULL, chunk - pos);
            for (uint64_t j = 0; j < n; ++j) {
                pinned_plain[pos + j] = static_cast<uint8_t>(ciphertext[offset + pos + j] ^ keystream[j]);
            }
            pos += n;
        }
        st = mx::detail::map_cuda_error(
            cudaMemcpyAsync(
                static_cast<uint8_t*>(dst_device->ptr) + offset,
                pinned_plain,
                static_cast<size_t>(chunk),
                cudaMemcpyHostToDevice,
                ctx->compute_stream),
            "cudaMemcpyAsync(enc_weight_chunk)");
        if (st == MX_STATUS_OK) {
            st = mx::detail::map_cuda_error(cudaStreamSynchronize(ctx->compute_stream), "sync(enc_weight_chunk)");
        }
        // Immediately wipe non-pageable plaintext chunk before next chunk or exit!
        secure_wipe(pinned_plain, static_cast<size_t>(chunk));
        if (st != MX_STATUS_OK) break;
        offset += chunk;
    }

    secure_wipe(keystream, sizeof(keystream));
    cudaFreeHost(pinned_plain);
    return st;
}

} // extern "C"
