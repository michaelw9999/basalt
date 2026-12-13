#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace parity {

// Byte fingerprints compare independent builds; they supplement exact buffer comparisons, not replace them.
inline uint64_t fnv1a(const void* data, size_t bytes, uint64_t hash = 0xcbf29ce484222325ull) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        hash ^= p[i];
        hash *= 0x100000001b3ull;
    }
    return hash;
}

struct Fingerprint {
    uint64_t hash = 0xcbf29ce484222325ull;
    size_t bytes = 0;

    void add(const void* data, size_t count) {
        hash = fnv1a(data, count, hash);
        bytes += count;
    }
    void print(const char* name) const {
        std::printf(" %s=%016llx %s_bytes=%zu", name, (unsigned long long) hash, name, bytes);
    }
};

}  // namespace parity
