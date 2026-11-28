// Bounded CUDA parity probe for the SD-SwiGLU kernels (sd-prelu(gate) times up).
// No model, dataset, training loop or checkpoints. Device buffers: about 30 MiB.
// The largest size exceeds 1024 blocks of 256 packs, so the backward kernel runs
// its capped-grid, grid-stride reduction as it does at training shapes.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "llmc/activation_select.cuh"

cudaDeviceProp deviceProp;

static void require(bool ok, const char* name, int i = -1, double actual = 0, double expected = 0) {
    if (!ok) {
        fprintf(stderr, "FAIL %s at %d: %.12g vs %.12g\n", name, i, actual, expected);
        exit(EXIT_FAILURE);
    }
}
static void close(double actual, double expected, const char* name, int i, double atol = 2e-6) {
    require(std::isfinite(actual) && std::abs(actual - expected) <= atol + .009 * std::abs(expected),
            name, i, actual, expected);
}
static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
static double clipped(double x) { return std::max(-20., std::min(20., x)); }

int main() {
    static_assert(sizeof(floatX) == 2, "this probe compares BF16 kernels");
    cudaCheck(cudaGetDeviceProperties(&deviceProp, 0));
    cudaStream_t stream;
    cudaCheck(cudaStreamCreate(&stream));
    constexpr int capacity = 2621448, guard = 8, stride = SDPRELU_PARAMS_PER_LAYER;
    static_assert(capacity / 8 > 1024 * 256, "largest size must exceed the backward grid cap");
    const size_t bytes = (capacity + guard) * sizeof(floatX);
    floatX *z, *u, *go, *out, *dz, *du, *theta, *dtheta;
    float* raw;
    for (auto p : {&z, &u, &go, &out, &dz, &du}) cudaCheck(cudaMalloc((void**)p, bytes));
    cudaCheck(cudaMalloc((void**)&theta, stride * sizeof(floatX)));
    cudaCheck(cudaMalloc((void**)&dtheta, stride * sizeof(floatX)));
    cudaCheck(cudaMalloc((void**)&raw, 2 * sizeof(float)));
    for (int n : {8, 2064, 32776, capacity}) {
        std::vector<floatX> hz(n + guard), hu(n + guard), hg(n + guard), result(n + guard);
        std::vector<double> value(n), gz(n), gu(n), gscale(n);
        for (int i = 0; i < n; ++i) {
            hz[i] = (floatX)((i % 33 - 16) / 2.f);
            hu[i] = (floatX)(((i * 13) % 37 - 18) / 4.f);
            hg[i] = (floatX)(((i * 7) % 29 - 11) / 8.f);
        }
        hz[0] = (floatX)-80.f; hz[1] = (floatX)80.f; hz[2] = (floatX)0.f;
        cudaCheck(cudaMemcpy(z, hz.data(), (n + guard) * sizeof(floatX), cudaMemcpyHostToDevice));
        cudaCheck(cudaMemcpy(u, hu.data(), (n + guard) * sizeof(floatX), cudaMemcpyHostToDevice));
        cudaCheck(cudaMemcpy(go, hg.data(), (n + guard) * sizeof(floatX), cudaMemcpyHostToDevice));
        for (float ta : {-40.f, -.69314718f, 2.f, 40.f}) {
            for (float tb : {-.43275213f, 0.f, 2.f}) {
                std::vector<floatX> ht(stride, (floatX)0.f), dt(stride, (floatX)42.f);
                ht[0] = (floatX)ta; ht[1] = (floatX)tb;
                const double t0 = (float)ht[0], t1 = (float)ht[1];
                const double a = (double)SDPRELU_ALPHA_MAX * sigmoid(clipped(t0));
                const double b = SDPRELU_BETA_MIN + std::max(t1, 0.) + std::log1p(std::exp(-std::abs(t1)));
                const double da = t0 > -20. && t0 < 20. ? a * (1. - a / SDPRELU_ALPHA_MAX) : 0.;
                const double db = sigmoid(t1);
                double ga = 0., gb = 0., abs_ga = 0., abs_gb = 0.;
                for (int i = 0; i < n; ++i) {
                    const double x = (float)hz[i], up = (float)hu[i], grad = (float)hg[i];
                    const double t = b * x, s = sigmoid(clipped(t));
                    const double ds = t > -20. && t < 20. ? s * (1. - s) : 0.;
                    const double q = a + (1. - a) * s;
                    const double m = x * q; // multiplier: sd-prelu(z)
                    value[i] = m * up;
                    gz[i] = grad * up * (q + x * (1. - a) * b * ds);
                    gu[i] = grad * m;
                    gscale[i] = std::abs(grad * up);
                    const double ca = grad * up * x * (1. - s) * da;
                    const double cb = grad * up * (1. - a) * x * x * ds * db;
                    ga += ca; gb += cb; abs_ga += std::abs(ca); abs_gb += std::abs(cb);
                }
                cudaCheck(cudaMemcpy(theta, ht.data(), stride * sizeof(floatX), cudaMemcpyHostToDevice));
                cudaCheck(cudaMemcpy(dtheta, dt.data(), stride * sizeof(floatX), cudaMemcpyHostToDevice));
                std::fill(result.begin(), result.end(), (floatX)777.f);
                for (auto p : {out, dz, du}) cudaCheck(cudaMemcpy(p, result.data(), (n + guard) * sizeof(floatX), cudaMemcpyHostToDevice));
                sdswiglu_forward(out, z, u, theta, SDPRELU_ALPHA_MAX, SDPRELU_BETA_MIN, n, stream);
                sdswiglu_backward(dz, du, dtheta, go, z, u, theta, SDPRELU_ALPHA_MAX,
                                  SDPRELU_BETA_MIN, n, 0, stride, raw, stream);
                cudaCheck(cudaStreamSynchronize(stream));
                int which = 0;
                for (auto p : {out, dz, du}) {
                    cudaCheck(cudaMemcpy(result.data(), p, (n + guard) * sizeof(floatX), cudaMemcpyDeviceToHost));
                    const auto& expected = which == 0 ? value : which == 1 ? gz : gu;
                    for (int i = 0; i < n; ++i) {
                        // The gate gradient sums two terms of opposite sign for z < 0, so its
                        // absolute tolerance scales with the size of the terms.
                        close((float)result[i], expected[i], which == 0 ? "forward" : which == 1 ? "gate gradient" : "up gradient", i,
                              which == 1 ? 2e-6 + 1e-5 * gscale[i] : 2e-6);
                        if (which == 0) {
                            const float actual = (float)result[i], x = (float)hz[i], up = (float)hu[i];
                            require(actual * x * up >= 0.f, "output has the sign of gate*up", i);
                            require(std::abs(actual) <= std::abs(x * up) * 1.004f + 1e-6f, "multiplier bounded by |gate|", i);
                            if (x == 0.f) require(actual == 0.f, "zero gate gives zero output", i);
                            // a ~ 0, b ~ 1 is SwiGLU: silu(gate) * up.
                            if (ta == -40.f && tb == -.43275213f)
                                close(actual, (double)x * sigmoid(clipped(b * (double)x)) * up, "swiglu limit", i, 1e-5 * std::abs(x * up) + 2e-6);
                        }
                    }
                    for (int i = n; i < n + guard; ++i) require((float)result[i] == (float)(floatX)777.f, "tail guard", i);
                    ++which;
                }
                cudaCheck(cudaMemcpy(dt.data(), dtheta, stride * sizeof(floatX), cudaMemcpyDeviceToHost));
                close((float)dt[0], ga, "theta_a gradient", 0, 2e-6 * abs_ga + 1e-6);
                close((float)dt[1], gb, "theta_b gradient", 1, 2e-6 * abs_gb + 1e-6);
                const double before_a = (float)dt[0], before_b = (float)dt[1];
                sdswiglu_backward(dz, du, dtheta, go, z, u, theta, SDPRELU_ALPHA_MAX,
                                  SDPRELU_BETA_MIN, n, 1, stride, raw, stream);
                cudaCheck(cudaStreamSynchronize(stream));
                cudaCheck(cudaMemcpy(dt.data(), dtheta, stride * sizeof(floatX), cudaMemcpyDeviceToHost));
                close((float)dt[0], before_a + ga, "theta_a accumulation", 0, 2e-6 * abs_ga + 1e-6);
                close((float)dt[1], before_b + gb, "theta_b accumulation", 1, 2e-6 * abs_gb + 1e-6);
                for (int i = 2; i < stride; ++i) require((float)dt[i] == 0.f, "zero scalar padding", i);
            }
        }
    }
    for (auto p : {z, u, go, out, dz, du, theta, dtheta}) cudaCheck(cudaFree(p));
    cudaCheck(cudaFree(raw));
    cudaCheck(cudaStreamDestroy(stream));
    puts("SD-SwiGLU CUDA parity OK: z-factor multiplier, swiglu limit, forward, both input gradients, both scalar gradients, accumulation, padding, tails");
}
