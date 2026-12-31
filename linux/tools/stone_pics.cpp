// stone_pics: stone_star + stone_starlight + stone_height + stone_zoom in one pass
// over stone_strips output (each block is read once, in parallel through the .idx).
// Outputs, same formats as the single tools:
//   OUT_star.u32 (+ .dist, -ball, -ball.dist)   STARPX^2 directions on the sphere
//   OUT_light.f64 (+ -ball)                       STARPX^2 x RGB starlight
//   OUT_height.ppm                                HEIGHTPX^2 height map
//   OUT_zoom.f32                                  bins x ZOOMPX x ZOOMPX/2 cuts x+y+z = s
// Usage: stone_pics DIR N H STARPX HEIGHTPX ZOOMPX S0 RATIO OUT
// Build: g++ -O3 -march=native -fopenmp stone_pics.cpp -lzstd
#include <fcntl.h>
#include <unistd.h>
#include <zstd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using u32 = std::uint32_t;
using u64 = std::uint64_t;

static void hsv(float h, float s, float v, float* c)
{
    const float k[3] = {5, 3, 1};
    for (int a = 0; a < 3; ++a) {
        const float q = std::fmod(k[a] + h * 6, 6.f);
        c[a] = v - v * s * std::max(0.f, std::min({q, 4 - q, 1.f}));
    }
}

template <class T> static void atomic_add(T& x, T v)
{
#pragma omp atomic
    x += v;
}

static void save(const std::string& path, const void* p, std::size_t bytes)
{
    std::FILE* f = std::fopen(path.c_str(), "wb");
    const bool ok = f && std::fwrite(p, 1, bytes, f) == bytes;
    if (!f || std::fclose(f) != 0 || !ok) { std::perror(path.c_str()); std::exit(1); }
}

int main(int argc, char** argv)
{
    if (argc != 10) {
        std::fprintf(stderr, "usage: stone_pics DIR N H STARPX HEIGHTPX ZOOMPX S0 RATIO OUT\n");
        return 2;
    }
    const std::string dir = argv[1], out = argv[9];
    const int n = std::atoi(argv[2]), H = std::atoi(argv[3]);
    const int P = std::atoi(argv[4]), HP = std::atoi(argv[5]), ZP = std::atoi(argv[6]);
    const double s0 = std::atof(argv[7]), lr = std::log(std::atof(argv[8]));
    int B = std::min(64, H);
    while (H % B) --B; // the column block of stone_strips

    // --- star / starlight (as stone_star, stone_starlight)
    const double zoom = 0.68, s2 = 1 / std::sqrt(2.), s3 = 1 / std::sqrt(3.), s6 = 1 / std::sqrt(6.);
    const std::size_t SP = std::size_t(P) * P;
    std::vector<u32> hist(SP), bhist(SP);
    std::vector<u64> dist(SP), bdist(SP);
    std::vector<double> img(SP * 3), bimg(SP * 3);
    const u64 iball = u64(std::sqrt(2.) * n);
    const double ball = std::sqrt(2.) * n, rmax = std::sqrt(6.) * n;
    auto light = [](double r, double R, double* c) {
        const double t = std::min(1., r / R), w = R / r * (R / r);
        c[0] = w * std::max(0., 1 - 2 * t);
        c[1] = w * (1 - std::fabs(2 * t - 1));
        c[2] = w * std::max(0., 2 * t - 1);
    };

    // --- height (as stone_height)
    const int q = HP > 0 ? (n + HP - 1) / HP : 0, L = 4096;
    if (HP <= 0 || (n + q - 1) / q != HP || B % q || H % q) { std::fprintf(stderr, "height: sizes do not divide\n"); return 2; }
    const float lo = -5, hi = 1;
    std::vector<float> lut(3 * L);
    for (int a = 0; a < L; ++a) {
        const float r = lo + (hi - lo) * a / (L - 1), t = std::max(0.f, (r + 1) / 2);
        const float fade = r < -1 ? (r - lo) / (-1 - lo) : 1;
        hsv(.72f * (1 - t), .95f, fade * (.25f + .75f * std::min(1.f, 1.6f * t + .2f)), &lut[3 * a]);
    }
    const std::size_t HSZ = std::size_t(HP) * HP;
    std::vector<float> himg(HSZ * 3);
    std::vector<u32> hcnt(HSZ);

    // --- zoom (as stone_zoom)
    std::vector<int> bin(2 * std::size_t(n), -1);
    for (long s = long(std::ceil(s0)); s < 2L * n; ++s) bin[s] = int(std::log(s / s0) / lr);
    const int F = bin.back() + 1, HW = ZP / 2;
    const std::size_t plane = std::size_t(ZP) * HW;
    std::vector<float> zimg(plane * F);
    const double sc = .95 * ZP / .874, cy = -.03;
    std::fprintf(stderr, "memory: star %.1f GB, height %.1f GB, zoom %.1f GB (%d bins)\n",
                 SP * 72 / 1e9, HSZ * 16 / 1e9, plane * F * 4 / 1e9, F);

    static const int o[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    u64 points = 0, zpoints = 0;
    for (int y0 = 0; y0 < n; y0 += H) {
        const int h = std::min(H, n - y0), groups = (n - y0 + B - 1) / B;
        const std::string name = dir + "/out_" + std::to_string(y0) + ".zst";
        const int fd = open(name.c_str(), O_RDONLY);
        std::vector<u64> off(groups);
        {
            std::FILE* ix = std::fopen((name + ".idx").c_str(), "rb");
            if (fd < 0 || !ix || std::fread(off.data(), 8, groups, ix) != std::size_t(groups)) { std::perror(name.c_str()); return 1; }
            std::fclose(ix);
        }
        posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        bool bad = false;
#pragma omp parallel reduction(+ : points, zpoints) reduction(|| : bad)
        {
            // Points that follow each other in a column mostly land on the same pixel:
            // gather them here and add to the shared images once per run.
            struct Acc { long at = -1; u32 c = 0, bc = 0; u64 d = 0, bd = 0; double a[3] = {}, b[3] = {}; };
            struct ZAcc { long at = -1; float c = 0; };
            Acc acc[6];
            ZAcc zacc[3];
            auto flush = [&](Acc& A) {
                if (A.at < 0) return;
                const std::size_t at = A.at;
                atomic_add(hist[at], A.c);
                atomic_add(dist[at], A.d);
                if (A.bc) { atomic_add(bhist[at], A.bc); atomic_add(bdist[at], A.bd); }
                for (int c = 0; c < 3; ++c) {
                    atomic_add(img[at * 3 + c], A.a[c]);
                    if (A.b[c] != 0) atomic_add(bimg[at * 3 + c], A.b[c]);
                }
                A = Acc();
            };
            auto zflush = [&](ZAcc& Z) {
                if (Z.at >= 0) atomic_add(zimg[Z.at], Z.c);
                Z = ZAcc();
            };
            std::vector<char> z;
            std::vector<unsigned char> raw;
#pragma omp for schedule(dynamic, 1)
            for (int g = 0; g < groups; ++g) {
                u64 hd[2] = {0, 0};
                bool ok = pread(fd, hd, 16, off_t(off[g])) == 16;
                if (ok) { z.resize(hd[1]); ok = pread(fd, z.data(), hd[1], off_t(off[g] + 16)) == ssize_t(hd[1]); }
                if (ok) { raw.resize(hd[0]); ok = ZSTD_decompress(raw.data(), raw.size(), z.data(), z.size()) == raw.size(); }
                if (!ok) { bad = true; continue; }
                const int x0 = y0 + g * B, x1 = std::min(n, x0 + B);
                const std::size_t cells = raw.size() / 3;
                for (int j = x0; j < x1; ++j)
                    for (int r = 0; r < h && y0 + r <= j; ++r) {
                        const std::size_t c = std::size_t(j - x0) * h + r;
                        const int k = raw[c] | raw[cells + c] << 8 | raw[2 * cells + c] << 16;
                        const int i = y0 + r;
                        {   // height: column groups do not share pixels, no atomics
                            const float l = std::log2(std::max(float(k), .03f) / std::max(j, 1));
                            const int a = int(std::min(1.f, std::max(0.f, (l - lo) / (hi - lo))) * (L - 1));
                            const std::size_t at = std::size_t(i / q) * HP + j / q;
                            ++hcnt[at];
                            for (int m = 0; m < 3; ++m) himg[3 * at + m] += lut[3 * a + m];
                        }
                        if (k < j) continue;
                        const long s = long(i) + j + k;
                        if (s < 2L * n && bin[s] >= 0) {
                            ++zpoints;
                            const std::size_t fr = plane * bin[s];
                            const double qq = 1. / s, a = i * qq, b = j * qq, d = k * qq;
                            const double v[3][3] = {{a, b, d}, {a, d, b}, {b, d, a}};
                            for (int t = 0; t < 3; ++t) {
                                const int px = int(sc * (v[t][1] - v[t][0]) * s2);
                                const int py = int(std::floor(ZP / 2. - sc * ((2 * v[t][2] - v[t][0] - v[t][1]) * s6 - cy)));
                                if (px >= HW || py < 0 || py >= ZP) continue;
                                const long at = long(fr + std::size_t(py) * HW + px);
                                if (zacc[t].at != at) { zflush(zacc[t]); zacc[t].at = at; }
                                zacc[t].c += 1;
                            }
                        }
                        if (k == 0) continue; // each triple once
                        ++points;
                        const double qr = 1 / std::sqrt(double(i) * i + double(j) * j + double(k) * k);
                        const double dd = 1 / qr;
                        const u64 r_ = u64(1 / qr + 0.5);
                        double ca[3], cb[3];
                        light(dd, rmax, ca);
                        light(dd, ball, cb);
                        const double p[3] = {i * qr, j * qr, k * qr};
                        const double m = std::sqrt(2 / (1 + (p[0] + p[1] + p[2]) * s3)) / zoom;
                        for (int t = 0; t < 6; ++t) {
                            const double X = (p[o[t][1]] - p[o[t][0]]) * s2;
                            const double Y = (2 * p[o[t][2]] - p[o[t][0]] - p[o[t][1]]) * s6;
                            const int px = int(std::floor((1 + X * m) * P / 2)), py = int(std::floor((1 - Y * m) * P / 2));
                            if (px < 0 || py < 0 || px >= P || py >= P) continue;
                            const long at = long(py) * P + px;
                            Acc& A = acc[t];
                            if (A.at != at) { flush(A); A.at = at; }
                            ++A.c;
                            A.d += r_;
                            if (r_ <= iball) { ++A.bc; A.bd += r_; }
                            for (int cc = 0; cc < 3; ++cc) {
                                A.a[cc] += ca[cc];
                                if (dd <= ball) A.b[cc] += cb[cc];
                            }
                        }
                    }
            }
            for (auto& A : acc) flush(A);
            for (auto& Z : zacc) zflush(Z);
        }
        close(fd);
        if (bad) { std::fprintf(stderr, "strip %d: truncated or corrupt\n", y0); return 1; }
        std::fprintf(stderr, "strip %d done, %llu triples\n", y0, (unsigned long long)points);
    }

    save(out + "_star.u32", hist.data(), SP * 4);
    save(out + "_star.u32.dist", dist.data(), SP * 8);
    save(out + "_star.u32-ball", bhist.data(), SP * 4);
    save(out + "_star.u32-ball.dist", bdist.data(), SP * 8);
    save(out + "_light.f64", img.data(), SP * 24);
    save(out + "_light.f64-ball", bimg.data(), SP * 24);
    save(out + "_zoom.f32", zimg.data(), plane * F * 4);
    {
        std::FILE* f = std::fopen((out + "_height.ppm").c_str(), "wb");
        if (!f) { std::perror("height"); return 1; }
        std::fprintf(f, "P6\n%d %d\n255\n", HP, HP);
        std::vector<unsigned char> row(3 * std::size_t(HP));
        bool ok = true;
        for (int y = HP - 1; y >= 0; --y) {
            for (int x = 0; x < HP; ++x) {
                const std::size_t at = std::size_t(std::min(x, y)) * HP + std::max(x, y);
                for (int m = 0; m < 3; ++m)
                    row[3 * x + m] = (unsigned char)(255 * std::min(1.f, himg[3 * at + m] / std::max(1u, hcnt[at])));
            }
            ok = ok && std::fwrite(row.data(), 1, row.size(), f) == row.size();
        }
        if (std::fclose(f) != 0 || !ok) { std::perror("height"); return 1; }
    }
    std::printf("bins %d triples %llu zoom-triples %llu\n", F, (unsigned long long)points, (unsigned long long)zpoints);
    return 0;
}
