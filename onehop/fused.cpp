// Fused inference for the 26-site signed-key reader. Only the two supplied hints select a route.
// Slots 0..25 index records in the current sample, 26 is an empty inbox slot.
#include <cstdint>
#include <cstddef>

extern "C" int predict(const float *q, const float *records, const std::uint8_t *hints,
                       const std::uint8_t *routes, const float *kernel,
                       std::uint8_t *answer, std::size_t batch) {
    for (std::size_t row = 0; row != 26; ++row) {
        const auto *directory = routes + row * 36 * 4;
        for (std::size_t b = 0; b < batch; ++b) {
            const std::size_t n = row * batch + b;
            if (hints[n] >= 36) return 1;
            const auto *ids = directory + 4 * hints[n];
            const auto *query = q + n * 8;
            float total = 0;
            for (int k = 0; k < 4; ++k) {
                if (ids[k] == 26) continue;
                if (ids[k] > 26) return 2;
                const auto *r = records + (26*n + ids[k])*8;
                unsigned mask = 0;
                for (int j = 0; j < 5; ++j)
                    mask |= unsigned(r[j] != query[j]) << j;
                total += r[5] * kernel[mask];
            }
            answer[n] = total > 0;
        }
    }
    return 0;
}

// Alternative wire format: one unsigned byte for each key or signed record.
// score[0..31] carries a negative value, score[32..63] a positive one.
extern "C" int packed(const std::uint8_t *q, const std::uint8_t *records,
                      const std::uint8_t *hints, const std::uint8_t *routes,
                      const float *score, std::uint8_t *answer, std::size_t batch) {
    for (std::size_t row = 0; row != 26; ++row) {
        const auto *directory = routes + row * 36 * 4;
        const bool three = directory[3] == 26;
        for (std::size_t b = 0; b < batch; ++b) {
            const std::size_t n = row * batch + b;
            if (hints[n] >= 36 || q[n] >= 32) return 1;
            const auto *ids = directory + 4 * hints[n];
            const auto *r = records + 26*n;
            // The wrapper copies the route table. Check all selected offsets
            // here so the native call never indexes outside a sample.
            if (ids[0] >= 26 || ids[1] >= 26 || ids[2] >= 26 ||
                (three ? ids[3] != 26 : ids[3] >= 26)) return 2;
            const unsigned a=r[ids[0]], c=r[ids[1]], d=r[ids[2]], e=three ? 0 : r[ids[3]];
            if ((a | c | d | e) >= 64) return 3;
            const unsigned key = q[n];
            float total = score[key ^ a] + score[key ^ c] + score[key ^ d];
            if (!three) total += score[key ^ e];
            answer[n] = total > 0;
        }
    }
    return 0;
}
