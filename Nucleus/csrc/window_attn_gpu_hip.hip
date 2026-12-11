// Helix 窗口注意力融合算子（HIP / AMD GPU，forward + backward）
//
// 目标：消除 helix.py::_window_attn 里 unfold 造成的 W 倍 K/V 拷贝与 [B,H,T,hd,W]
// 中间张量。这里每个 thread 处理一个 (b,h,t) 的 query，对因果窗口 [t-W+1, t]
// 内的 K/V 做「在线 softmax」，不物化 band —— 显存从 O(B·T·D·W) 降到 O(B·T·D)。
// 复杂度仍是 O(T·W)（线性），不引入 O(T²) 全注意力。
//
// forward：per-query 两遍（先 scores+max，再 softmax 归一 + 加权 V），acc[hd] 存寄存器。
// backward：per-query 重算 scores/attn（不依赖 forward 存的中间量，等价 recompute），
//   dQ[t] 每 thread 独占直接写；dK[s]/dV[s] 被多个 query 共享，用 atomicAdd 累加。
//
// 数学与 helix.py 的 unfold 版严格一致（float32）。
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <cmath>

#define CHECK_HIP(x) TORCH_CHECK((x) == hipSuccess, "HIP error: ", hipGetErrorString(x))

#define MAX_W 64    // window 上限
#define MAX_HD 128  // head_dim 上限

__global__ void window_attn_fwd_kernel(
    const float* __restrict__ q,    // [B,H,T,hd]
    const float* __restrict__ k,    // [B,H,T,hd]
    const float* __restrict__ v,    // [B,H,T,hd]
    float* __restrict__ o,          // [B,H,T,hd]
    int B, int H, int T, int hd, int W, float scale)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * T;
    if (idx >= total) return;
    int t = idx % T;
    int bh = idx / T;               // b*H + h

    long plane = (long)T * hd;
    const float* q_bh = q + (long)bh * plane;
    const float* k_bh = k + (long)bh * plane;
    const float* v_bh = v + (long)bh * plane;

    const float* qt = q_bh + (long)t * hd;
    int s0 = t - W + 1;
    if (s0 < 0) s0 = 0;
    int nw = t - s0 + 1;            // 窗口内实际 key 数（<= W）

    // 1) scores + max
    float scores[MAX_W];
    float m = -1e30f;
    for (int i = 0; i < nw; i++) {
        int s = s0 + i;
        const float* ks = k_bh + (long)s * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; d++) dot += qt[d] * ks[d];
        float sc = dot * scale;
        scores[i] = sc;
        if (sc > m) m = sc;
    }

    // 2) softmax 归一 + 加权 V
    float acc[MAX_HD];
    for (int d = 0; d < hd; d++) acc[d] = 0.0f;
    float l = 0.0f;
    for (int i = 0; i < nw; i++) {
        int s = s0 + i;
        float p = __expf(scores[i] - m);
        l += p;
        const float* vs = v_bh + (long)s * hd;
        for (int d = 0; d < hd; d++) acc[d] += p * vs[d];
    }

    float inv_l = 1.0f / l;
    float* ot = o + (long)bh * plane + (long)t * hd;
    for (int d = 0; d < hd; d++) ot[d] = acc[d] * inv_l;
}

__global__ void window_attn_bwd_kernel(
    const float* __restrict__ q,        // [B,H,T,hd]
    const float* __restrict__ k,        // [B,H,T,hd]
    const float* __restrict__ v,        // [B,H,T,hd]
    const float* __restrict__ grad_o,   // [B,H,T,hd]
    float* __restrict__ gq,             // [B,H,T,hd]（每 thread 独占 t）
    float* __restrict__ gk,             // [B,H,T,hd]（atomicAdd）
    float* __restrict__ gv,             // [B,H,T,hd]（atomicAdd）
    int B, int H, int T, int hd, int W, float scale)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * T;
    if (idx >= total) return;
    int t = idx % T;
    int bh = idx / T;

    long plane = (long)T * hd;
    const float* q_bh = q + (long)bh * plane;
    const float* k_bh = k + (long)bh * plane;
    const float* v_bh = v + (long)bh * plane;
    const float* go_bh = grad_o + (long)bh * plane;

    const float* qt = q_bh + (long)t * hd;
    const float* got = go_bh + (long)t * hd;
    int s0 = t - W + 1;
    if (s0 < 0) s0 = 0;
    int nw = t - s0 + 1;

    // 1) 重算 scores + max
    float scores[MAX_W];
    float m = -1e30f;
    for (int i = 0; i < nw; i++) {
        int s = s0 + i;
        const float* ks = k_bh + (long)s * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; d++) dot += qt[d] * ks[d];
        scores[i] = dot * scale;
        if (scores[i] > m) m = scores[i];
    }

    // 2) 归一化 attn（exp 形式，未除 l）+ l + D = sum p·dot(dO, v_s)
    float attn[MAX_W];
    float l = 0.0f;
    for (int i = 0; i < nw; i++) {
        attn[i] = __expf(scores[i] - m);
        l += attn[i];
    }
    float inv_l = 1.0f / l;
    float D = 0.0f;
    for (int i = 0; i < nw; i++) {
        int s = s0 + i;
        const float* vs = v_bh + (long)s * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; d++) dot += got[d] * vs[d];
        D += attn[i] * dot;
    }
    D *= inv_l;   // 归一化后的 Σ p_s·dot(dO, v_s)

    // 3) dQ（独占）+ dK/dV（atomic）
    float gq_local[MAX_HD];
    for (int d = 0; d < hd; d++) gq_local[d] = 0.0f;

    for (int i = 0; i < nw; i++) {
        int s = s0 + i;
        const float* vs = v_bh + (long)s * hd;
        const float* ks = k_bh + (long)s * hd;
        float dot_ov = 0.0f;
        for (int d = 0; d < hd; d++) dot_ov += got[d] * vs[d];
        float p = attn[i] * inv_l;
        float dS = p * (dot_ov - D);
        for (int d = 0; d < hd; d++) gq_local[d] += dS * ks[d] * scale;

        float* gks = gk + (long)bh * plane + (long)s * hd;
        float* gvs = gv + (long)bh * plane + (long)s * hd;
        for (int d = 0; d < hd; d++) {
            atomicAdd(&gks[d], dS * qt[d] * scale);
            atomicAdd(&gvs[d], p * got[d]);
        }
    }

    float* gqt = gq + (long)bh * plane + (long)t * hd;
    for (int d = 0; d < hd; d++) gqt[d] = gq_local[d];
}

torch::Tensor window_attn_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                              int64_t W, double scale) {
    TORCH_CHECK(q.is_cuda(), "q must be CUDA/HIP");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32, "only float32");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "q/k/v must be contiguous");
    int B = (int)q.size(0), H = (int)q.size(1), T = (int)q.size(2), hd = (int)q.size(3);
    TORCH_CHECK((int)W <= MAX_W, "window must be <= ", MAX_W, " (got ", (int)W, ")");
    TORCH_CHECK(hd <= MAX_HD, "head_dim must be <= ", MAX_HD, " (got ", hd, ")");

    auto o = torch::empty_like(q);

    int total = B * H * T;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    hipStream_t stream = at::cuda::getCurrentHIPStream();
   hipLaunchKernelGGL(( window_attn_fwd_kernel), dim3(blocks), dim3(threads), 0, stream, 
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
        o.data_ptr<float>(), B, H, T, hd, (int)W, (float)scale);
    CHECK_HIP(hipGetLastError());
    return o;
}

std::vector<torch::Tensor> window_attn_bwd(torch::Tensor grad_o, torch::Tensor q,
                                           torch::Tensor k, torch::Tensor v,
                                           int64_t W, double scale) {
    TORCH_CHECK(grad_o.is_cuda(), "grad_o must be CUDA/HIP");
    TORCH_CHECK(grad_o.scalar_type() == torch::kFloat32, "only float32");
    TORCH_CHECK(grad_o.is_contiguous() && q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "tensors must be contiguous");
    int B = (int)q.size(0), H = (int)q.size(1), T = (int)q.size(2), hd = (int)q.size(3);
    TORCH_CHECK((int)W <= MAX_W, "window must be <= ", MAX_W, " (got ", (int)W, ")");
    TORCH_CHECK(hd <= MAX_HD, "head_dim must be <= ", MAX_HD, " (got ", hd, ")");

    auto gq = torch::empty_like(q);
    auto gk = torch::zeros_like(k);   // 跨 query 共享，需 atomic 累加
    auto gv = torch::zeros_like(v);

    int total = B * H * T;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    hipStream_t stream = at::cuda::getCurrentHIPStream();
   hipLaunchKernelGGL(( window_attn_bwd_kernel), dim3(blocks), dim3(threads), 0, stream, 
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
        grad_o.data_ptr<float>(), gq.data_ptr<float>(), gk.data_ptr<float>(),
        gv.data_ptr<float>(), B, H, T, hd, (int)W, (float)scale);
    CHECK_HIP(hipGetLastError());
    return {gq, gk, gv};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &window_attn_fwd, "Helix window-attention fused forward (HIP)");
    m.def("bwd", &window_attn_bwd, "Helix window-attention fused backward (HIP)");
}
