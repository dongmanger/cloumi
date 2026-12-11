// Helix SSM 融合算子（HIP / AMD GPU，forward + backward）
//
// 与 csrc/ssm_fused.cpp 相同的数学（串行递归），但跑在 AMD GPU 上：
//   每个 (b, d) 一个 thread，串行 T 步，状态 h[N] 存寄存器，
//   不材料化 [B,T,D,N] 中间张量 —— 显存从 O(B·T·D·N) 降到 O(B·D·N)。
//
//   递归：h_t[d,n] = exp(dt_t[d]·a[d])·h_{t-1}[d,n] + (dt_t[d]·x_t[d])·Bv_t[n]
//         y_t[d]   = Σ_n Cv_t[n]·h_t[d,n] + Dv[d]·x_t[d]
//
// backward（BPTT）：先正向重算并缓存 h 序列（本地 T·N），再反向递归
//   dh_t = g_t·Cv_t + A_bar_{t+1}·dh_{t+1}，见 ssm_fused.cpp 中的完整推导。
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <cmath>

#define CHECK_HIP(x) TORCH_CHECK((x) == hipSuccess, "HIP error: ", hipGetErrorString(x))

#define MAX_STATE 32   // d_state 上限（当前 32）
#define MAX_T 256      // 训练序列长度上限（覆盖 max_seq=160，留余量）

__global__ void helix_ssm_fwd_kernel(
    const float* __restrict__ x,     // [B,T,D]
    const float* __restrict__ Bv,    // [B,T,N]
    const float* __restrict__ Cv,    // [B,T,N]
    const float* __restrict__ dt,    // [B,T,D]
    const float* __restrict__ a,     // [D]
    const float* __restrict__ Dv,    // [D]
    float* __restrict__ y,           // [B,T,D]
    int B, int T, int D, int N)
{
    int bd = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * D;
    if (bd >= total) return;
    int b = bd / D;
    int d = bd % D;

    float aa = a[d];
    float dv = Dv[d];

    float h[MAX_STATE];
    #pragma unroll
    for (int n = 0; n < MAX_STATE; n++) h[n] = 0.0f;

    long stride_b = (long)T * D;
    long stride_bt = (long)T * N;

    for (int t = 0; t < T; t++) {
        long off = stride_b * b + (long)t * D + d;   // x[b,t,d] / dt[b,t,d] / y[b,t,d]
        float xd = x[off];
        float dtt = dt[off];
        float A_bar = __expf(dtt * aa);
        float ud = dtt * xd;
        const float* bvt = Bv + stride_bt * b + (long)t * N;
        const float* cvt = Cv + stride_bt * b + (long)t * N;
        float acc = 0.0f;
        for (int n = 0; n < N; n++) {
            h[n] = A_bar * h[n] + ud * bvt[n];
            acc += cvt[n] * h[n];
        }
        y[off] = acc + dv * xd;
    }
}

__global__ void helix_ssm_bwd_kernel(
    const float* __restrict__ grad_y, // [B,T,D]
    const float* __restrict__ x,      // [B,T,D]
    const float* __restrict__ Bv,     // [B,T,N]
    const float* __restrict__ Cv,     // [B,T,N]
    const float* __restrict__ dt,     // [B,T,D]
    const float* __restrict__ a,      // [D]
    const float* __restrict__ Dv,     // [D]
    float* __restrict__ gx,           // [B,T,D]
    float* __restrict__ gBv,          // [B,T,N]
    float* __restrict__ gCv,          // [B,T,N]
    float* __restrict__ gdt,          // [B,T,D]
    float* __restrict__ ga,           // [D]
    float* __restrict__ gDv,          // [D]
    int B, int T, int D, int N)
{
    int bd = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * D;
    if (bd >= total) return;
    int b = bd / D;
    int d = bd % D;

    float aa = a[d];
    float dv = Dv[d];

    float hs[MAX_T * MAX_STATE];
    float h[MAX_STATE];
    float dh[MAX_STATE];
    #pragma unroll
    for (int n = 0; n < MAX_STATE; n++) { h[n] = 0.0f; dh[n] = 0.0f; }

    long stride_b = (long)T * D;
    long stride_bt = (long)T * N;

    // 1) 正向重算，缓存 h 序列
    for (int t = 0; t < T; t++) {
        long off = stride_b * b + (long)t * D + d;
        float xd = x[off];
        float dtt = dt[off];
        float A_bar = __expf(dtt * aa);
        float ud = dtt * xd;
        const float* bvt = Bv + stride_bt * b + (long)t * N;
        for (int n = 0; n < N; n++) {
            h[n] = A_bar * h[n] + ud * bvt[n];
            hs[t * N + n] = h[n];
        }
    }

    // 2) 反向递归
    float ga_local = 0.0f, gdv_local = 0.0f;
    for (int t = T - 1; t >= 0; t--) {
        long off = stride_b * b + (long)t * D + d;
        float xd = x[off];
        float dtt = dt[off];
        float gy = grad_y[off];
        float A_bar = __expf(dtt * aa);
        float ud = dtt * xd;
        float Anext = (t < T - 1) ? __expf(dt[stride_b * b + (long)(t + 1) * D + d] * aa) : 0.0f;
        const float* bvt = Bv + stride_bt * b + (long)t * N;
        const float* cvt = Cv + stride_bt * b + (long)t * N;
        float* gbv = gBv + stride_bt * b + (long)t * N;
        float* gcv = gCv + stride_bt * b + (long)t * N;

        float ddot_hprev = 0.0f;
        float ddot_bv = 0.0f;
        for (int n = 0; n < N; n++) {
            dh[n] = gy * cvt[n] + Anext * dh[n];
            float ht = hs[t * N + n];
            atomicAdd(&gcv[n], gy * ht);
            atomicAdd(&gbv[n], dh[n] * ud);
            float hp = (t > 0) ? hs[(t - 1) * N + n] : 0.0f;
            ddot_hprev += dh[n] * hp;
            ddot_bv += dh[n] * bvt[n];
        }
        gdt[off] = ddot_hprev * aa * A_bar + ddot_bv * xd;
        ga_local += ddot_hprev * dtt * A_bar;
        gx[off] = ddot_bv * dtt + gy * dv;
        gdv_local += gy * xd;
    }

    atomicAdd(&ga[d], ga_local);
    atomicAdd(&gDv[d], gdv_local);
}

torch::Tensor helix_ssm_fwd(torch::Tensor x, torch::Tensor Bv, torch::Tensor Cv,
                            torch::Tensor dt, torch::Tensor a, torch::Tensor Dv) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "only float32");
    int B = (int)x.size(0), T = (int)x.size(1), D = (int)x.size(2);
    int N = (int)Bv.size(2);
    TORCH_CHECK(N <= MAX_STATE, "d_state must be <= ", MAX_STATE);

    auto y = torch::empty_like(x);

    int total = B * D;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    hipStream_t stream = at::cuda::getCurrentHIPStream();
   hipLaunchKernelGGL(( helix_ssm_fwd_kernel), dim3(blocks), dim3(threads), 0, stream, 
        x.data_ptr<float>(), Bv.data_ptr<float>(), Cv.data_ptr<float>(),
        dt.data_ptr<float>(), a.data_ptr<float>(), Dv.data_ptr<float>(),
        y.data_ptr<float>(), B, T, D, N);
    CHECK_HIP(hipGetLastError());
    return y;
}

std::vector<torch::Tensor> helix_ssm_bwd(torch::Tensor grad_y, torch::Tensor x,
                                         torch::Tensor Bv, torch::Tensor Cv,
                                         torch::Tensor dt, torch::Tensor a, torch::Tensor Dv) {
    TORCH_CHECK(grad_y.is_cuda(), "grad_y must be CUDA/HIP");
    TORCH_CHECK(grad_y.scalar_type() == torch::kFloat32, "only float32");
    int B = (int)x.size(0), T = (int)x.size(1), D = (int)x.size(2);
    int N = (int)Bv.size(2);
    TORCH_CHECK(N <= MAX_STATE, "d_state must be <= ", MAX_STATE);
    TORCH_CHECK(T <= MAX_T, "T must be <= ", MAX_T, " (got ", T, ")");

    auto gx = torch::empty_like(x);
    auto gBv = torch::zeros_like(Bv);   // Bv/Cv 被 D 个通道共享，需跨 d 累加
    auto gCv = torch::zeros_like(Cv);
    auto gdt = torch::empty_like(dt);
    auto ga = torch::zeros_like(a);
    auto gDv = torch::zeros_like(Dv);

    int total = B * D;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    hipStream_t stream = at::cuda::getCurrentHIPStream();
   hipLaunchKernelGGL(( helix_ssm_bwd_kernel), dim3(blocks), dim3(threads), 0, stream, 
        grad_y.data_ptr<float>(), x.data_ptr<float>(), Bv.data_ptr<float>(),
        Cv.data_ptr<float>(), dt.data_ptr<float>(), a.data_ptr<float>(),
        Dv.data_ptr<float>(), gx.data_ptr<float>(), gBv.data_ptr<float>(),
        gCv.data_ptr<float>(), gdt.data_ptr<float>(), ga.data_ptr<float>(),
        gDv.data_ptr<float>(), B, T, D, N);
    CHECK_HIP(hipGetLastError());
    return {gx, gBv, gCv, gdt, ga, gDv};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &helix_ssm_fwd, "Helix SSM fused forward (HIP)");
    m.def("bwd", &helix_ssm_bwd, "Helix SSM fused backward (HIP)");
}
