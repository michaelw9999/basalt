// Physical-prefix certificates and strided extents are checked without a device.
#include "basalt/core/backing_prefix.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <new>
#include <thread>
#include <vector>

namespace {
int failures = 0;
int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

void epochs() {
    using namespace basalt::core;
    BackingEpoch a, b;
    check(a.value() && b.value() && a.value() != b.value(), "different mappings have distinct epochs");
    BackingPrefixCache cache;
    uint64_t bytes = 77;
    check(!cache.get(a.value(), b.value(), bytes) && bytes == 0, "an empty certificate is a miss");
    cache.put(a.value(), b.value(), 4096);
    check(cache.get(a.value(), b.value(), bytes) && bytes == 4096, "an unchanged pair reuses its certificate");
    check(!cache.get(b.value(), a.value(), bytes), "the cache key identifies both ordered mappings");
    a.invalidate();
    check(!cache.get(a.value(), b.value(), bytes), "a source remapping invalidates the certificate");
    cache.put(a.value(), b.value(), 0);
    check(cache.get(a.value(), b.value(), bytes) && bytes == 0, "an unrelated pair caches a zero prefix");
    b.invalidate();
    check(!cache.get(a.value(), b.value(), bytes), "a destination remapping invalidates a cached miss");
    cache.put(a.value(), b.value(), 4096);
    cache.clear();
    check(!cache.get(a.value(), b.value(), bytes), "explicit clearing discards a certificate");
    for (auto pair : {std::array<uint64_t, 2>{0, 0}, {1, 0}, {0, 1}}) {
        cache.put(pair[0], pair[1], 4096);
        check(!cache.get(pair[0], pair[1], bytes) && bytes == 0, "a saturated epoch always misses");
    }

    alignas(BackingEpoch) unsigned char storage[sizeof(BackingEpoch)];
    auto* first = new (storage) BackingEpoch;
    const uint64_t old = first->value();
    cache.put(old, b.value(), 4096);
    first->~BackingEpoch();
    auto* replacement = new (storage) BackingEpoch;
    check(replacement->value() != old && !cache.get(replacement->value(), b.value(), bytes),
          "reusing the same host address cannot revive a destroyed mapping's certificate");
    replacement->~BackingEpoch();

    const uint64_t max = std::numeric_limits<uint64_t>::max();
    std::atomic<uint64_t> near_end{max - 3};
    for (uint64_t expected = max - 3; expected != max; ++expected)
        check(backing_detail::next_epoch(near_end) == expected, "the last unique epochs are issued once");
    for (int i = 0; i < 8; ++i)
        check(backing_detail::next_epoch(near_end) == 0 && near_end.load() == max,
              "exhaustion saturates without wrapping to an earlier epoch");

    std::array<std::array<uint64_t, 1024>, 8> issued{};
    std::array<std::thread, 8> workers;
    for (size_t i = 0; i < workers.size(); ++i)
        workers[i] = std::thread([&, i] {
            for (uint64_t& value : issued[i]) {
                BackingEpoch e;
                value = e.value();
            }
        });
    for (auto& worker : workers) worker.join();
    std::vector<uint64_t> sorted;
    for (const auto& row : issued) sorted.insert(sorted.end(), row.begin(), row.end());
    std::sort(sorted.begin(), sorted.end());
    check(sorted.front() != 0, "concurrent allocations get cacheable epochs");
    for (size_t i = 1; i < sorted.size(); ++i)
        check(sorted[i - 1] != sorted[i], "concurrent allocations never share an epoch");
}

void rows() {
    using basalt::core::backing_prefix_rows;
    for (uint64_t extent = 0; extent < 96; ++extent)
        for (uint64_t offset = 0; offset < 24; ++offset)
            for (uint64_t stride = 0; stride < 24; ++stride)
                for (uint64_t width = 0; width < 24; ++width) {
                    uint64_t expected = 0;
                    if (stride && width && width <= stride)
                        for (uint64_t at = offset; at + width <= extent; at += stride) ++expected;
                    check(backing_prefix_rows(extent, offset, stride, width) == expected,
                          "each returned strided row lies wholly within the physical prefix");
                }
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    check(backing_prefix_rows(max, 0, 1, 1) == max, "a maximal packed span does not overflow");
    check(backing_prefix_rows(max, max - 8, 16, 8) == 1, "the final complete row at the address limit is included");
    check(backing_prefix_rows(max, max - 8, 16, 9) == 0, "a boundary-straddling row is excluded");
    check(backing_prefix_rows(max, max, 16, 1) == 0, "an offset at the exclusive end is excluded");
    for (uint64_t width : std::array<uint64_t, 5>{64, 128, 256, 2048, 4096}) {
        const uint64_t stride = 20 * width;
        for (uint64_t tenant = 0; tenant < 20; ++tenant)
            for (uint64_t prefix : {uint64_t(2) << 20, uint64_t(6) << 20, uint64_t(256) << 20}) {
                const uint64_t offset = tenant * width;
                const uint64_t n = backing_prefix_rows(prefix, offset, stride, width);
                check(n && offset + (n - 1) * stride + width <= prefix,
                      "grouped code and scale tenants end within their own shared granules");
                check(offset + n * stride + width > prefix,
                      "the next grouped row would leave its own physical prefix");
            }
    }
}

// The reference mapping ledger exercises cache invalidation across arbitrary sharing trees.
struct Mapping {
    basalt::core::BackingEpoch epoch;
    std::vector<uint64_t> pages;
};

void lifecycles() {
    using basalt::core::BackingPrefixCache;
    std::array<Mapping, 6> mappings;
    std::array<std::array<BackingPrefixCache, 6>, 6> caches;
    uint64_t next_page = 1, random = 42, misses = 0;
    const auto choose = [&] { random = random * 6364136223846793005ull + 1442695040888963407ull; return random; };
    const auto prefix = [](const Mapping& a, const Mapping& b) {
        size_t i = 0;
        for (; i < std::min(a.pages.size(), b.pages.size()) && a.pages[i] == b.pages[i]; ++i) {}
        return (uint64_t) i;
    };
    const auto query = [&](size_t a, size_t b) {
        uint64_t n = 0;
        if (!caches[a][b].get(mappings[a].epoch.value(), mappings[b].epoch.value(), n)) {
            ++misses;
            n = prefix(mappings[a], mappings[b]);
            caches[a][b].put(mappings[a].epoch.value(), mappings[b].epoch.value(), n);
        }
        return n;
    };
    for (int step = 0; step < 2400; ++step) {
        const size_t a = choose() % mappings.size();
        const size_t b = (a + 1 + choose() % (mappings.size() - 1)) % mappings.size();
        Mapping& to = mappings[a];
        Mapping& from = mappings[b];
        const int op = step % 6;
        if (op == 0) {
            for (size_t i = 0; i < mappings.size(); ++i) if (i != a) (void) query(a, i);
            const uint64_t before = misses;
            for (size_t i = 0, n = 1 + choose() % 16; i < n; ++i) to.pages.push_back(next_page++);
            for (size_t i = 0; i < mappings.size(); ++i) if (i != a) {
                check(query(a, i) == prefix(to, mappings[i]), "a private append preserves every common prefix");
            }
            check(misses == before, "private growth needs no physical-page discovery");
        } else {
            to.epoch.invalidate();
            const size_t cut = to.pages.empty() ? 0 : choose() % (to.pages.size() + 1);
            if (op == 1) {
                from.epoch.invalidate();
                const size_t shared = from.pages.empty() ? 0 : 1 + choose() % from.pages.size();
                if (to.pages.size() < shared) to.pages.resize(shared);
                std::copy_n(from.pages.begin(), shared, to.pages.begin());
            } else if (op == 2) {
                to.pages.resize(cut);
            } else if (op == 3) {
                for (size_t i = cut; i < to.pages.size(); ++i) to.pages[i] = next_page++;
            } else if (op == 4) {
                to.pages.clear();
            }
            // op 5 models a mutation refused after invalidation, with the old mapping retained.
        }
        for (size_t i = 0; i < mappings.size(); ++i)
            for (size_t j = 0; j < mappings.size(); ++j)
                if (i != j) check(query(i, j) == prefix(mappings[i], mappings[j]),
                                  "cached physical prefixes match the complete ledger after every lifecycle transition");
    }
}
}  // namespace

int main() {
    epochs();
    rows();
    lifecycles();
    std::printf("backing_prefix_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
