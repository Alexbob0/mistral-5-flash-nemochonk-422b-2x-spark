// Fixed 64-value groups. Per-group header stores byte offset, mode and bias.
// Each adaptive payload uses 0, 1, 2, 3, 4 or 8 bits per exponent.
// Values at the same bit position form one 64-bit plane.
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

int encode(const uint8_t *input, int n, int adaptive, uint8_t *data) {
    if (n <= 0 || n > 344064 || n % 64) return -1;
    int pos = n / 16;
    for (int i = 0; i < n; i += 64) {
        int lo = 255, hi = 0;
        for (int j = 0; j < 64; ++j) {
            int v = input[i + j];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        int width = 0;
        while ((1 << width) <= hi - lo) ++width;
        if (!adaptive) width = width <= 2 ? 2 : 8;
        if (width > 4) width = 8;
        uint32_t h = ((uint32_t)pos << 12) | (width << 8) | lo;
        memcpy(data + i / 16, &h, 4);
        if (width == 8) memcpy(data + pos, input + i, 64);
        else for (int b = 0; b < width; ++b) {
            uint64_t plane = 0;
            for (int j = 0; j < 64; ++j)
                plane |= (uint64_t)(((input[i + j] - lo) >> b) & 1) << j;
            memcpy(data + pos + 8 * b, &plane, 8);
        }
        pos += width * 8;
    }
    return pos;
}

int decode(const uint8_t *data, int size, int n, uint8_t *output) {
    if (n <= 0 || n > 344064 || n % 64 || size < n / 16) return -1;
    int cursor = n / 16;
    for (int i = 0; i < n; i += 64) {
        uint32_t h;
        memcpy(&h, data + i / 16, 4);
        int start = h >> 12, bits = (h >> 8) & 15;
        if (start != cursor || (bits > 4 && bits != 8) || start + bits * 8 > size) return -2;
        if (bits == 8) memcpy(output + i, data + start, 64);
        else for (int j = 0; j < 64; ++j) {
            int v = h & 255;
            for (int b = 0; b < bits; ++b)
                v += ((data[start + 8 * b + j / 8] >> (j % 8)) & 1) << b;
            if (v > 255) return -3;
            output[i + j] = v;
        }
        cursor += bits * 8;
    }
    return cursor == size ? 0 : -4;
}

int test(const uint8_t *input, int n, int adaptive) {
    uint8_t *buf = malloc(365568), *out = malloc(344064);
    if (!buf || !out) { free(buf); free(out); return -1; }
    int size = encode(input, n, adaptive, buf);
    if (size <= 0 || decode(buf, size, n, out) || memcmp(input, out, n) ||
        decode(buf, size - 1, n, out) == 0) size = -1;
    free(buf);
    free(out);
    return size;
}
