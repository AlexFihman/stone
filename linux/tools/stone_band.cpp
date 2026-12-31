// stone_band: like stone_height for the first rows of an unfinished stone_strips
// run: rows 0..ROWS, all columns, QX x QY cells per pixel (y can be stretched).
// Usage: stone_band DIR N H ROWS QX QY out.ppm   (ROWS a multiple of H, finished strips)
#include <zstd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static void hsv(float h, float s, float v, float* c)
{
    const float k[3] = {5, 3, 1};
    for (int a = 0; a < 3; ++a) {
        const float q = std::fmod(k[a] + h * 6, 6.f);
        c[a] = v - v * s * std::max(0.f, std::min({q, 4 - q, 1.f}));
    }
}

int main(int argc, char** argv)
{
    if (argc != 8) { std::fprintf(stderr, "usage: stone_band DIR N H ROWS QX QY out.ppm\n"); return 2; }
    const std::string dir = argv[1];
const int n = std::atoi(argv[2]), H = std::atoi(argv[3]), R = std::atoi(argv[4]);
    const int qx = std::atoi(argv[5]), qy = std::atoi(argv[6]), L = 4096;
    int B = 64;
    while (H % B) --B;
    if (n <= 0 || R <= 0 || R > n || R % H || qx <= 0 || qy <= 0 || R % qy) { std::fprintf(stderr, "bad sizes\n"); return 2; }
    const int W = (n + qx - 1) / qx, HP = R / qy;
    const float lo = -5, hi = 1; // log2 ratio range of the lookup table
    std::vector<float> lut(3 * L);
    for (int a = 0; a < L; ++a) {
        const float r = lo + (hi - lo) * a / (L - 1), t = std::max(0.f, (r + 1) / 2);
        const float fade = r < -1 ? (r - lo) / (-1 - lo) : 1;
        hsv(.72f * (1 - t), .95f, fade * (.25f + .75f * std::min(1.f, 1.6f * t + .2f)), &lut[3 * a]);
    }
    std::vector<double> img(std::size_t(W) * HP * 3);
    std::vector<std::uint32_t> cnt(std::size_t(W) * HP);
    for (int y0 = 0; y0 < R; y0 += H) {
        const int h = std::min(H, n - y0), groups = (n - y0 + B - 1) / B;
        std::FILE* f = std::fopen((dir + "/out_" + std::to_string(y0) + ".zst").c_str(), "rb");
        if (!f) { std::perror("open strip"); return 1; }
        bool bad = false;
#pragma omp parallel for schedule(dynamic, 1) ordered reduction(|| : bad)
        for (int g = 0; g < groups; ++g) {
            std::uint64_t hd[2] = {0, 0};
            std::vector<char> z;
            bool ok;
#pragma omp ordered
            {
                ok = std::fread(hd, 1, 16, f) == 16;
                if (ok) { z.resize(hd[1]); ok = std::fread(z.data(), 1, z.size(), f) == z.size(); }
            }
            std::vector<unsigned char> raw(hd[0]);
            if (ok) ok = ZSTD_decompress(raw.data(), raw.size(), z.data(), z.size()) == raw.size();
            if (!ok) { bad = true; continue; }
            const int x0 = y0 + g * B, x1 = std::min(n, x0 + B);
            const std::size_t cells = raw.size() / 3;
            // Sum this block on its own, then add it to the picture.
            const int c0 = x0 / qx, c1 = (x1 - 1) / qx, r0 = y0 / qy, nr = (y0 + h - 1) / qy - r0 + 1;
            std::vector<float> sum(std::size_t(c1 - c0 + 1) * nr * 4);
            for (int j = x0; j < x1; ++j)
                for (int r = 0; r < h && y0 + r <= j; ++r) {
                    const std::size_t c = std::size_t(j - x0) * h + r;
                    const int k = raw[c] | raw[cells + c] << 8 | raw[2 * cells + c] << 16;
                    const float l = std::log2(std::max(float(k), .03f) / std::max(j, 1));
                    const float* col = &lut[3 * int(std::min(1.f, std::max(0.f, (l - lo) / (hi - lo))) * (L - 1))];
                    float* t = &sum[4 * (std::size_t(j / qx - c0) * nr + (y0 + r) / qy - r0)];
                    for (int m = 0; m < 3; ++m) t[m] += col[m];
                    t[3] += 1;
                    if (j < R && j != y0 + r) { // mirror cell: column y0+r, row j
                        const std::size_t at = std::size_t(j / qy) * W + (y0 + r) / qx;
#pragma omp atomic
                        ++cnt[at];
                        for (int m = 0; m < 3; ++m) {
#pragma omp atomic
                            img[3 * at + m] += col[m];
                        }
                    }
                }
            for (int p = c0; p <= c1; ++p)
                for (int r = 0; r < nr; ++r) {
                    const float* t = &sum[4 * (std::size_t(p - c0) * nr + r)];
                    const std::size_t at = std::size_t(r0 + r) * W + p;
#pragma omp atomic
                    cnt[at] += std::uint32_t(t[3]);
                    for (int m = 0; m < 3; ++m) {
#pragma omp atomic
                        img[3 * at + m] += t[m];
                    }
                }
        }
        std::fclose(f);
        if (bad) { std::fprintf(stderr, "strip %d: truncated or corrupt\n", y0); return 1; }
        std::fprintf(stderr, "strip %d done\n", y0);
    }
    std::FILE* f = std::fopen(argv[7], "wb");
    if (!f) { std::perror(argv[7]); return 1; }
    std::fprintf(f, "P6\n%d %d\n255\n", W, HP);
    std::vector<unsigned char> row(3 * W);
    bool ok = true;
    for (int y = HP - 1; y >= 0; --y) {
        for (int x = 0; x < W; ++x) {
            const std::size_t at = std::size_t(y) * W + x;
            for (int m = 0; m < 3; ++m)
                row[3 * x + m] = (unsigned char)(255 * std::min(1., img[3 * at + m] / std::max(1u, cnt[at])));
        }
        ok = ok && std::fwrite(row.data(), 1, row.size(), f) == row.size();
    }
    return std::fclose(f) == 0 && ok ? 0 : 1;
}
