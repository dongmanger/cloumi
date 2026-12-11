// Helix SSM 串行递归融合算子（forward + backward，CPU）
//
// 对应 nucleus/helix.py 中 HelixSSM.forward 的数学，但用串行递归实现，
// 避免并行化前缀和方案里材料化 [B,T,D,N] 中间张量（B_bar/bx/S）的内存开销。
//
// 数学（与 helix.py 完全一致）：
//   A_bar_t[d]        = exp(dt_t[d] * a[d])          (a[d] < 0 => A_bar ∈ (0,1))
//   h_t[d,n]          = A_bar_t[d] * h_{t-1}[d,n] + dt_t[d] * Bv_t[n] * x_t[d]
//   y_t[d]            = sum_n Cv_t[n] * h_t[d,n] + Dv[d] * x_t[d]
//
// 状态 h 的每个 (d, n) 分量独立演化，可按 (b, d) 并行：每个 (b,d) 是一个
// 沿时间 t 的 N 维向量递归，状态内存 O(B·D·N)（与序列长度 T 无关）。
//
// backward（BPTT，对每个 (b,d) 反向串行递归）：
//   给定 g_t = dL/dy_t，反向递推 dL/dh_t：
//     dh_t = g_t·Cv_t + A_bar_{t+1}·dh_{t+1}        (dh_T = 0)
//   各梯度：
//     dCv_t[n] = g_t · h_t[n]
//     dBv_t[n] = dh_t[n] · (dt_t·x_t)
//     dL/dx_t  = (dh_t·Bv_t)·dt_t + g_t·Dv
//     dL/ddt_t = (dh_t·h_{t-1})·a·A_bar_t + (dh_t·Bv_t)·x_t
//     dL/da   += Σ_t (dh_t·h_{t-1})·dt_t·A_bar_t
//     dL/dDv  += Σ_t g_t·x_t
//
// backward 通过“重算 h 序列 + 反向递归”实现：先正向重跑一遍并把 h_t 存到
// 本地缓冲（每线程 T·N floats），再反向递推；forward 阶段仍不材料化任何
// 中间张量。
#include <torch/extension.h>
#include <cmath>
#include <vector>

torch::Tensor helix_ssm_fwd(torch::Tensor x, torch::Tensor Bv, torch::Tensor Cv,
                            torch::Tensor dt, torch::Tensor a, torch::Tensor Dv) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "仅支持 float32");
    TORCH_CHECK(x.dim() == 3, "x 必须是 [B,T,D]");
    TORCH_CHECK(Bv.dim() == 3 && Bv.size(0) == x.size(0) && Bv.size(1) == x.size(1),
                "Bv 必须是 [B,T,N]");
    TORCH_CHECK(Cv.sizes() == Bv.sizes(), "Cv 必须与 Bv 同形状");
    TORCH_CHECK(dt.sizes() == x.sizes(), "dt 必须与 x 同形状");
    TORCH_CHECK(a.size(0) == x.size(2), "a 长度必须等于 D");
    TORCH_CHECK(Dv.size(0) == x.size(2), "Dv 长度必须等于 D");

    const int64_t B = x.size(0), T = x.size(1), D = x.size(2), N = Bv.size(2);

    auto y = torch::empty_like(x);

    const float* xp = x.data_ptr<float>();
    const float* bvp = Bv.data_ptr<float>();
    const float* cvp = Cv.data_ptr<float>();
    const float* dtp = dt.data_ptr<float>();
    const float* ap = a.data_ptr<float>();
    const float* dvp = Dv.data_ptr<float>();
    float* yp = y.data_ptr<float>();

    const int64_t total = B * D;
    #pragma omp parallel
    {
        std::vector<float> h(N, 0.0f);   // 每线程一个状态缓冲，避免反复分配
        #pragma omp for schedule(static)
        for (int64_t bd = 0; bd < total; ++bd) {
            const int64_t b = bd / D;
            const int64_t d = bd % D;
            const float aa = ap[d];
            const float dv = dvp[d];
            std::fill(h.begin(), h.end(), 0.0f);

            const float* x_row = xp + (b * T) * D;    // [T,D]
            const float* dt_row = dtp + (b * T) * D;  // [T,D]
            const float* bv_row = bvp + (b * T) * N;  // [T,N]
            const float* cv_row = cvp + (b * T) * N;  // [T,N]
            float* y_row = yp + (b * T) * D;          // [T,D]

            for (int64_t t = 0; t < T; ++t) {
                const float xd = x_row[t * D + d];
                const float dtt = dt_row[t * D + d];
                const float A_bar = std::exp(dtt * aa);
                const float* bvt = bv_row + t * N;
                const float* cvt = cv_row + t * N;
                float acc = 0.0f;
                for (int64_t n = 0; n < N; ++n) {
                    h[n] = A_bar * h[n] + dtt * bvt[n] * xd;
                    acc += cvt[n] * h[n];
                }
                y_row[t * D + d] = acc + dv * xd;
            }
        }
    }
    return y;
}

std::vector<torch::Tensor> helix_ssm_bwd(torch::Tensor grad_y, torch::Tensor x,
                                         torch::Tensor Bv, torch::Tensor Cv,
                                         torch::Tensor dt, torch::Tensor a, torch::Tensor Dv) {
    TORCH_CHECK(grad_y.scalar_type() == torch::kFloat32, "仅支持 float32");
    TORCH_CHECK(grad_y.dim() == 3, "grad_y 必须是 [B,T,D]");

    const int64_t B = x.size(0), T = x.size(1), D = x.size(2), N = Bv.size(2);

    auto gx = torch::empty_like(x);
    auto gBv = torch::zeros_like(Bv);   // Bv/Cv 被 D 个通道共享，需跨 d 累加
    auto gCv = torch::zeros_like(Cv);
    auto gdt = torch::empty_like(dt);
    auto ga = torch::zeros_like(a);
    auto gDv = torch::zeros_like(Dv);

    const float* gyp = grad_y.data_ptr<float>();
    const float* xp = x.data_ptr<float>();
    const float* bvp = Bv.data_ptr<float>();
    const float* cvp = Cv.data_ptr<float>();
    const float* dtp = dt.data_ptr<float>();
    const float* ap = a.data_ptr<float>();
    const float* dvp = Dv.data_ptr<float>();
    float* gxp = gx.data_ptr<float>();
    float* gbvp = gBv.data_ptr<float>();
    float* gcvp = gCv.data_ptr<float>();
    float* gdtp = gdt.data_ptr<float>();
    float* gap = ga.data_ptr<float>();
    float* gdvp = gDv.data_ptr<float>();

    const int64_t total = B * D;
    #pragma omp parallel
    {
        std::vector<float> hs((size_t)T * N);   // 重算出的 h 序列
        std::vector<float> h(N);                // 正向递归状态
        std::vector<float> dh(N);               // 反向递归状态 dL/dh_t
        #pragma omp for schedule(static)
        for (int64_t bd = 0; bd < total; ++bd) {
            const int64_t b = bd / D;
            const int64_t d = bd % D;
            const float aa = ap[d];
            const float dv = dvp[d];

            const float* x_row = xp + (b * T) * D;
            const float* dt_row = dtp + (b * T) * D;
            const float* bv_row = bvp + (b * T) * N;
            const float* cv_row = cvp + (b * T) * N;
            const float* gy_row = gyp + (b * T) * D;
            float* gx_row = gxp + (b * T) * D;
            float* gdt_row = gdtp + (b * T) * D;
            float* gbv_row = gbvp + (b * T) * N;
            float* gcv_row = gcvp + (b * T) * N;

            // 1) 正向重算，保存 h 序列
            std::fill(h.begin(), h.end(), 0.0f);
            for (int64_t t = 0; t < T; ++t) {
                const float xd = x_row[t * D + d];
                const float dtt = dt_row[t * D + d];
                const float A_bar = std::exp(dtt * aa);
                const float ud = dtt * xd;
                const float* bvt = bv_row + t * N;
                for (int64_t n = 0; n < N; ++n) {
                    h[n] = A_bar * h[n] + ud * bvt[n];
                    hs[t * N + n] = h[n];
                }
            }

            // 2) 反向递归
            std::fill(dh.begin(), dh.end(), 0.0f);
            float ga_local = 0.0f, gdv_local = 0.0f;
            for (int64_t t = T - 1; t >= 0; --t) {
                const float xd = x_row[t * D + d];
                const float dtt = dt_row[t * D + d];
                const float gy = gy_row[t * D + d];
                const float A_bar = std::exp(dtt * aa);
                const float ud = dtt * xd;
                const float Anext = (t < T - 1) ? std::exp(dt_row[(t + 1) * D + d] * aa) : 0.0f;
                const float* bvt = bv_row + t * N;
                const float* cvt = cv_row + t * N;
                float* gbv = gbv_row + t * N;
                float* gcv = gcv_row + t * N;

                float ddot_hprev = 0.0f;   // dh_t · h_{t-1}
                float ddot_bv = 0.0f;      // dh_t · Bv_t
                const float* hprev = (t > 0) ? &hs[(t - 1) * N] : nullptr;
                for (int64_t n = 0; n < N; ++n) {
                    dh[n] = gy * cvt[n] + Anext * dh[n];
                    const float ht = hs[t * N + n];
                    const float gcv_val = gy * ht;
                    const float gbv_val = dh[n] * ud;
                    #pragma omp atomic
                    gcv[n] += gcv_val;
                    #pragma omp atomic
                    gbv[n] += gbv_val;
                    const float hp = (t > 0) ? hprev[n] : 0.0f;
                    ddot_hprev += dh[n] * hp;
                    ddot_bv += dh[n] * bvt[n];
                }
                gdt_row[t * D + d] = ddot_hprev * aa * A_bar + ddot_bv * xd;
                ga_local += ddot_hprev * dtt * A_bar;
                gx_row[t * D + d] = ddot_bv * dtt + gy * dv;
                gdv_local += gy * xd;
            }

            #pragma omp atomic
            gap[d] += ga_local;
            #pragma omp atomic
            gdvp[d] += gdv_local;
        }
    }
    return {gx, gBv, gCv, gdt, ga, gDv};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &helix_ssm_fwd, "Helix SSM fused forward (serial recurrence, CPU)");
    m.def("bwd", &helix_ssm_bwd, "Helix SSM fused backward (BPTT, CPU)");
}
