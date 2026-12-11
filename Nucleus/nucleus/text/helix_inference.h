#ifndef HELIX_INFERENCE_H
#define HELIX_INFERENCE_H

// ============================================================
// Helix 推理内核（C++）—— Nucleus 自研骨干的边缘部署算子
//
// 这是 backend.py 升级路径「PyTorch -> C 专用内核」的 Helix 实现。
// 与 helix.py 的 PyTorch 版一一对应，但采用「串行递归 + 固定状态」的
// 内存友好形式，适配 ESP32 / R329 等低内存设备。
//
// 关键结构差异（相比 Mini-Transformer 的 transformer_inference.h）：
//   1. SSM 串行递归：h_t = A_bar_t·h_{t-1} + B_bar_t·x_t，
//      状态是固定 [D_INNER × D_STATE] 向量，无 KV cache、内存与序列无关；
//   2. 窗口注意力：只对最近 WINDOW 个 token 做因果 softmax（KV cache 有界）；
//   3. 门控融合：out = (y_global + y_local) * silu(z)。
//
// 环境：默认面向 ESP32/Arduino（PROGMEM + pgm_read_*）。
//       编译时定义 HELIX_HOST_TEST 可在 PC 上运行（用于 golden 验证）。
// ============================================================

#ifdef HELIX_HOST_TEST
  // PC 测试环境：pgm_read_* 退化为普通解引用，PROGMEM 为空宏
  #include <stdint.h>
  #include <string.h>
  #include <math.h>
  #include <stdlib.h>
  #define PROGMEM
  #define pgm_read_byte(x)  (*(const uint8_t*)(x))
  #define pgm_read_word(x)  (*(const uint16_t*)(x))
  #define pgm_read_dword(x) (*(const uint32_t*)(x))
  static inline uint32_t esp_random() { return (uint32_t)rand(); }
#else
  #include <Arduino.h>
  #include <pgmspace.h>
  #include "esp_random.h"
#endif

#include "helix_model_data.h"

// ============================================================
// 内存池（堆分配，避免栈溢出）
// ============================================================
#define HX_MEM_POOL_SIZE (192 * 1024)

class HxMemoryPool {
private:
  uint8_t pool[HX_MEM_POOL_SIZE];
  uint32_t ptr;
public:
  HxMemoryPool() : ptr(0) {}
  void* alloc(uint32_t size) {
    if (ptr + size > HX_MEM_POOL_SIZE) return nullptr;
    void* p = &pool[ptr];
    ptr += (size + 3) & ~3u;  // 4-byte align
    return p;
  }
  void reset() { ptr = 0; }
  uint32_t used() const { return ptr; }
};

// ============================================================
// 特殊 token 约定（与 chinese_vocab.h 一致）
// ============================================================
#define HELIX_PAD_TOKEN 0
#define HELIX_UNK_TOKEN 1
#define HELIX_SOS_TOKEN 2
#define HELIX_EOS_TOKEN 3

// top-k 采样上限（与 transformer_inference.h 的 MAX_TOP_K 对齐）
#define HELIX_MAX_TOP_K 64

// ============================================================
// 词表辅助：token <-> UTF-8（基于 helix_model_data.h 的字节表 + 偏移表）
// ============================================================
// token i 的文本 = helix_vocab_bytes[helix_vocab_off[i] .. off[i+1]-1]
static void helix_token_to_utf8(uint32_t token, char *buf, uint8_t &len) {
  if (token < 4 || token >= HELIX_VOCAB) {
    buf[0] = '?'; len = 1; return;
  }
  uint16_t s = pgm_read_word(&helix_vocab_off[token]);
  uint16_t e = pgm_read_word(&helix_vocab_off[token + 1]);
  len = (uint8_t)(e - s);
  if (len > 4) len = 4;
  for (uint8_t k = 0; k < len; k++) {
    buf[k] = (char)pgm_read_byte(&helix_vocab_bytes[s + k]);
  }
}

static uint32_t helix_utf8_char_to_token(const char *str, uint16_t &consumed) {
  uint8_t first = (uint8_t)str[0];
  consumed = 1;
  uint8_t clen = 1;
  if (first >= 0xE0 && first < 0xF0) { consumed = 3; clen = 3; }
  else if (first >= 0xC0 && first < 0xE0) { consumed = 2; clen = 2; }

  for (uint32_t i = 4; i < HELIX_VOCAB; i++) {
    uint16_t s = pgm_read_word(&helix_vocab_off[i]);
    uint16_t e = pgm_read_word(&helix_vocab_off[i + 1]);
    if ((uint16_t)(e - s) != clen) continue;
    bool match = true;
    for (uint8_t k = 0; k < clen; k++) {
      if (pgm_read_byte(&helix_vocab_bytes[s + k]) != (uint8_t)str[k]) {
        match = false; break;
      }
    }
    if (match) return i;
  }
  return HELIX_UNK_TOKEN;
}

static uint16_t helix_tokenize_utf8(const char *text, uint32_t *tokens, uint16_t max_tokens) {
  uint16_t count = 0;
  uint16_t i = 0;
  while (text[i] != '\0' && count < max_tokens) {
    uint16_t consumed;
    tokens[count++] = helix_utf8_char_to_token(&text[i], consumed);
    i += consumed;
  }
  return count;
}

// ============================================================
// Helix 推理引擎
// ============================================================
class HelixInference {
private:
  HxMemoryPool mem;

  // ---- 全局通路 SSM 状态：[LAYERS * D_INNER * D_STATE] ----
  float *ssm_state;

  // ---- 局部通路窗口 KV cache：[LAYERS * KV_HEADS * WINDOW * HEAD_DIM]（GQA）----
  float *k_cache;
  float *v_cache;

  // ---- 预计算的每通道衰减标量 a[d]：[LAYERS * D_INNER] ----
  float *a_decay;

  // ---- 临时缓冲 ----
  float *x_buf;        // [EMBED]     当前 token 的隐藏状态（残差流）
  float *ln_out;       // [EMBED]     LayerNorm 输出
  float *x_in;         // [D_INNER]   全局/局部通路输入
  float *z_buf;        // [D_INNER]   门控 z
  float *xz_proj;      // [2*D_INNER] in_proj 输出（也复用为门控融合缓冲）
  float *ssm_xz;       // [2*D_STATE + D_INNER] SSM 投影输出
  float *dt_buf;       // [D_INNER]   Δ（softplus 后）
  float *ssm_y;        // [D_INNER]   SSM 输出
  float *attn_down;    // [Q_RANK]              Q 低秩投影中间量（HELIX_Q_RANK>0 时）
  float *attn_q;       // [D_INNER]             Q 投影输出（n_heads * head_dim）
  float *attn_kv;      // [2*KV_HEADS*HEAD_DIM] K/V 投影输出（GQA 下按 kv_heads 拆分）
  float *attn_out;     // [D_INNER]             窗口注意力输出
  float *attn_scores;  // [WINDOW]              注意力分数
  float *logits_buf;   // [VOCAB]     输出 logits

  uint32_t seq_len;    // 当前已处理 token 数（窗口注意力用）

  // ---- 采样配置 ----
  float    temperature;
  float    temp_start;
  float    temp_end;
  bool     anneal_enabled;
  uint32_t top_k;
  uint32_t max_gen_tokens;   // infer() 单次最大生成 token 数

  // ---- 数值工具 ----

#if HELIX_WEIGHT_BITS == 4
  // INT4 矩阵×向量：W∈[rows×cols] 打包（每字节 2 个 int4，低 4 位在前），
  // scale 为 per-channel [rows]。y = W @ x（每行用自己的 scale）。
  void matVec(const uint8_t *W, const float *scale, const float *x, float *y,
              uint32_t rows, uint32_t cols) {
    uint32_t pc = cols >> 1;
    for (uint32_t i = 0; i < rows; i++) {
      float sum = 0.0f;
      const uint8_t *row = &W[i * pc];
      for (uint32_t j = 0; j < cols; j += 2) {
        uint8_t b = pgm_read_byte(&row[j >> 1]);
        sum += (float)((int8_t)((b & 0x0F) - 8)) * x[j]
             + (float)((int8_t)((b >> 4) - 8)) * x[j + 1];
      }
      y[i] = sum * scale[i];
    }
  }

  // INT4 矩阵×向量 + int32 bias（bias scale = 1/1024）
  void matVecBias(const uint8_t *W, const float *scale, const float *x,
                  const int32_t *bias, float *y, uint32_t rows, uint32_t cols,
                  float b_scale) {
    uint32_t pc = cols >> 1;
    for (uint32_t i = 0; i < rows; i++) {
      float sum = 0.0f;
      const uint8_t *row = &W[i * pc];
      for (uint32_t j = 0; j < cols; j += 2) {
        uint8_t b = pgm_read_byte(&row[j >> 1]);
        sum += (float)((int8_t)((b & 0x0F) - 8)) * x[j]
             + (float)((int8_t)((b >> 4) - 8)) * x[j + 1];
      }
      y[i] = sum * scale[i] + (float)(int32_t)pgm_read_dword(&bias[i]) * b_scale;
    }
  }
  #define HX_MATVEC(W, X, Y, R, C, SCALE)          matVec(W, SCALE, X, Y, R, C)
  #define HX_MATVEC_BIAS(W, X, B, Y, R, C, WS, BS) matVecBias(W, WS, X, B, Y, R, C, BS)
#else
  // INT8 矩阵×向量：y = W @ x，W∈[rows×cols] INT8（行主序），x∈[cols]
  void matVec(const int8_t *W, const float *x, float *y,
              uint32_t rows, uint32_t cols, float scale) {
    for (uint32_t i = 0; i < rows; i++) {
      float sum = 0.0f;
      const int8_t *row = &W[i * cols];
      for (uint32_t j = 0; j < cols; j++) {
        sum += (float)(int8_t)pgm_read_byte(&row[j]) * x[j];
      }
      y[i] = sum * scale;
    }
  }

  // INT8 矩阵×向量 + int32 bias（bias scale = 1/1024）
  void matVecBias(const int8_t *W, const float *x, const int32_t *bias,
                  float *y, uint32_t rows, uint32_t cols,
                  float w_scale, float b_scale) {
    for (uint32_t i = 0; i < rows; i++) {
      float sum = 0.0f;
      const int8_t *row = &W[i * cols];
      for (uint32_t j = 0; j < cols; j++) {
        sum += (float)(int8_t)pgm_read_byte(&row[j]) * x[j];
      }
      y[i] = sum * w_scale + (float)(int32_t)pgm_read_dword(&bias[i]) * b_scale;
    }
  }
  #define HX_MATVEC(W, X, Y, R, C, SCALE)          matVec(W, X, Y, R, C, SCALE)
  #define HX_MATVEC_BIAS(W, X, B, Y, R, C, WS, BS) matVecBias(W, X, B, Y, R, C, WS, BS)
#endif

  // SILU：x * sigmoid(x)，数值稳定（分段避免 expf 溢出）
  float silu(float x) {
    if (x >= 0.0f) {
      return x / (1.0f + expf(-x));
    }
    float ex = expf(x);
    return x * ex / (1.0f + ex);
  }

  // Sigmoid：数值稳定
  float sigmoid(float x) {
    if (x >= 0.0f) {
      return 1.0f / (1.0f + expf(-x));
    }
    float ex = expf(x);
    return ex / (1.0f + ex);
  }

  // Softplus：log(1 + exp(x))，数值稳定
  float softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
  }

  // Stable softmax
  void softmax(float *x, uint32_t len) {
    if (len == 0) return;
    float max_val = x[0];
    for (uint32_t i = 1; i < len; i++) {
      if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < len; i++) {
      x[i] = expf(x[i] - max_val);
      sum += x[i];
    }
    if (sum > 0.0f) {
      for (uint32_t i = 0; i < len; i++) x[i] /= sum;
    }
  }

  // FrozenState：把 SSM 递推状态按对称逐张量量化到 bits 位（与 backend.fake_quantize 一致）。
  // 训练端在分块 scan 的块间递推后量化校准；串行推理端每步量化（MCU 上状态常驻低精度，
  // 省状态访存带宽）。bits>=32 时退化为恒等。
  void quantizeState(float *h, uint32_t n, uint32_t bits) {
    if (bits >= 32) return;
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
      float a = fabsf(h[i]);
      if (a > max_abs) max_abs = a;
    }
    float qmin = -(float)(1u << (bits - 1));
    float qmax = (float)((1u << (bits - 1)) - 1);
    float scale = max_abs / qmax;
    if (scale < 1e-8f) scale = 1e-8f;
    for (uint32_t i = 0; i < n; i++) {
      float q = roundf(h[i] / scale);
      if (q < qmin) q = qmin;
      if (q > qmax) q = qmax;
      h[i] = q * scale;
    }
  }

  // LayerNorm：y = (x - mean)/sqrt(var + eps) * w + b（w/b 为 int16，scale 1/256）
  void layerNorm(const float *x, const int16_t *w, const int16_t *b,
                 float *y, uint32_t len) {
    float mean = 0.0f;
    for (uint32_t i = 0; i < len; i++) mean += x[i];
    mean /= (float)len;

    float var = 0.0f;
    for (uint32_t i = 0; i < len; i++) {
      float d = x[i] - mean;
      var += d * d;
    }
    var /= (float)len;

    float inv_std = 1.0f / sqrtf(var + 1e-5f);
    for (uint32_t i = 0; i < len; i++) {
      float wi = (float)(int16_t)pgm_read_word(&w[i]) / 256.0f;
      float bi = (float)(int16_t)pgm_read_word(&b[i]) / 256.0f;
      y[i] = (x[i] - mean) * inv_std * wi + bi;
    }
  }

  // ---- 核心算子 ----

  // 全局通路：多尺度选择性 SSM 串行递归（单层、单 token）
  // 输入 x_in[D_INNER]，输出 y_out[D_INNER]。
  // 与 helix.py HelixSSM.forward 的 log-space 前缀和数学等价，但用串行递归
  // （固定状态、O(D·N) 每步，适配 MCU）。
  void ssmStep(uint32_t layer, const float *x_in, float *y_out) {
    const uint32_t D = HELIX_D_INNER;
    const uint32_t N = HELIX_D_STATE;

    // 1) xz = x_proj(x_in)：[2N + D]，拆出 Bv/Cv/Δ 输入
    HX_MATVEC(helix_x_proj_w[layer], x_in, ssm_xz,
           2 * N + D, D, helix_x_proj_scale[layer]);
    // Bv = ssm_xz[0:N]，Cv = ssm_xz[N:2N]，dt_in = ssm_xz[2N:2N+D]

    // 2) Δ = softplus(dt_proj(dt_in))
    HX_MATVEC_BIAS(helix_dt_proj_w[layer], &ssm_xz[2 * N], helix_dt_bias[layer],
               dt_buf, D, D, helix_dt_proj_scale[layer], 1.0f / 1024.0f);
    for (uint32_t d = 0; d < D; d++) dt_buf[d] = softplus(dt_buf[d]);

    // 3) 串行递归：h_t[d,n] = A_bar_t[d]·h_{t-1}[d,n] + B_bar_t[d,n]·x_t[d]
    //    y_t[d] = Σ_n C_t[n]·h_t[d,n] + D[d]·x_t[d]
    float *h = &ssm_state[layer * D * N];
    const float *a = &a_decay[layer * D];
    const float *Dv = helix_D[layer];
    for (uint32_t d = 0; d < D; d++) {
      float A_bar = expf(dt_buf[d] * a[d]);   // ∈(0,1)，状态稳定
      float xd = x_in[d];
      float *hd = &h[d * N];
      float acc = 0.0f;
      for (uint32_t n = 0; n < N; n++) {
        hd[n] = A_bar * hd[n] + dt_buf[d] * ssm_xz[n] * xd;   // B_bar = Δ·Bv
        acc += ssm_xz[N + n] * hd[n];                          // Cv·h_t
      }
      y_out[d] = acc + Dv[d] * xd;
    }

#if HELIX_FROZEN_STATE
    // FrozenState：串行推理每步量化状态（省 MCU 状态访存带宽，训练端已校准）
    quantizeState(h, D * N, HELIX_STATE_BITS);
#endif
  }

  // 局部通路：滑动窗口精确 softmax 注意力（单层、单 token）
  // 输入 x_in[D_INNER]，输出 y_out[D_INNER]。
  // 只对最近 WINDOW 个 token 做因果 softmax（KV cache 有界）。
  void windowAttn(uint32_t layer, const float *x_in, float *y_out) {
    const uint32_t D = HELIX_D_INNER;
    const uint32_t H = HELIX_N_HEADS;
    const uint32_t KH = HELIX_KV_HEADS;
    const uint32_t hd = HELIX_HEAD_DIM;
    const uint32_t W = HELIX_WINDOW;
    const uint32_t g = H / KH;          // GQA：每组 g 个 query head 共享一组 KV

    // 1) Q 投影（低秩 q_down/q_up，或全秩 q_proj）
#if HELIX_Q_RANK > 0
    HX_MATVEC(helix_q_down_w[layer], x_in, attn_down,
           HELIX_Q_RANK, D, helix_q_down_scale[layer]);
    HX_MATVEC(helix_q_up_w[layer], attn_down, attn_q,
           D, HELIX_Q_RANK, helix_q_up_scale[layer]);
#else
    HX_MATVEC(helix_q_proj_w[layer], x_in, attn_q,
           D, D, helix_q_proj_scale[layer]);
#endif

    // 2) K/V 投影：kv_proj -> [2*KH*hd]，前半 K、后半 V（与 PyTorch unbind(2) 一致）
    HX_MATVEC(helix_kv_proj_w[layer], x_in, attn_kv,
           2 * KH * hd, D, helix_kv_proj_scale[layer]);

    // 2.5) RoPE：q/k 按当前绝对位置 seq_len 旋转（与 PyTorch _window_attn_step 一致）。
    //        k 旋转后写入 cache，故 q_pos · k_slot 只依赖相对位置。
#if HELIX_USE_ROPE
    {
      const uint32_t half = hd >> 1;
      uint32_t p = (seq_len < HELIX_ROPE_MAX) ? seq_len : (HELIX_ROPE_MAX - 1);
      for (uint32_t hh = 0; hh < H; hh++) {
        float *qh = &attn_q[hh * hd];
        for (uint32_t i = 0; i < half; i++) {
          float c = helix_rope_cos[p][i];
          float s = helix_rope_sin[p][i];
          float a = qh[i];
          float b = qh[half + i];
          qh[i]        = a * c - b * s;
          qh[half + i] = a * s + b * c;
        }
      }
      for (uint32_t kh = 0; kh < KH; kh++) {
        float *kk = &attn_kv[kh * hd];
        for (uint32_t i = 0; i < half; i++) {
          float c = helix_rope_cos[p][i];
          float s = helix_rope_sin[p][i];
          float a = kk[i];
          float b = kk[half + i];
          kk[i]        = a * c - b * s;
          kk[half + i] = a * s + b * c;
        }
      }
    }
#endif

    // 3) 写入当前 token 的 K/V 到环形缓存（按 kv_heads，slot = seq_len % WINDOW）
    uint32_t slot = seq_len % W;
    for (uint32_t kh = 0; kh < KH; kh++) {
      uint32_t cache_base = (layer * KH + kh) * W * hd;
      memcpy(&k_cache[cache_base + slot * hd],
             &attn_kv[kh * hd], hd * sizeof(float));
      memcpy(&v_cache[cache_base + slot * hd],
             &attn_kv[KH * hd + kh * hd], hd * sizeof(float));
    }

    // 4) 因果 + 窗口：query 位置 seq_len 关注 s ∈ [seq_len-W+1, seq_len]
    uint32_t n_valid = (seq_len + 1 < W) ? (seq_len + 1) : W;
    float scale = 1.0f / sqrtf((float)hd);

    for (uint32_t hh = 0; hh < H; hh++) {
      const float *q = &attn_q[hh * hd];
      uint32_t kh = hh / g;                        // GQA：映射到共享的 KV head
      uint32_t cache_base = (layer * KH + kh) * W * hd;

      // 计算分数（按时间顺序，最旧 -> 最新）
      for (uint32_t i = 0; i < n_valid; i++) {
        uint32_t p = seq_len - n_valid + 1 + i;   // 绝对位置
        uint32_t s = p % W;                        // 环形 slot
        const float *kt = &k_cache[cache_base + s * hd];
        float dot = 0.0f;
        for (uint32_t dd = 0; dd < hd; dd++) dot += q[dd] * kt[dd];
        attn_scores[i] = dot * scale;
      }

      softmax(attn_scores, n_valid);

      // 加权求和 V
      for (uint32_t dd = 0; dd < hd; dd++) {
        float sum = 0.0f;
        for (uint32_t i = 0; i < n_valid; i++) {
          uint32_t p = seq_len - n_valid + 1 + i;
          uint32_t s = p % W;
          const float *vt = &v_cache[cache_base + s * hd];
          sum += attn_scores[i] * vt[dd];
        }
        y_out[hh * hd + dd] = sum;
      }
    }
  }

  // 单层 Helix 块：LN -> in_proj -> (SSM + 窗口注意力) -> 门控融合 -> out_proj -> 残差
  void helixLayer(uint32_t layer) {
    const uint32_t E = HELIX_EMBED;
    const uint32_t D = HELIX_D_INNER;

    // ---- Pre-LN ----
    layerNorm(x_buf, helix_ln_w[layer], helix_ln_b[layer], ln_out, E);

    // ---- in_proj -> [x_in | z] ----
    HX_MATVEC(helix_in_proj_w[layer], ln_out, xz_proj,
           2 * D, E, helix_in_proj_scale[layer]);
    memcpy(x_in, xz_proj, D * sizeof(float));
    memcpy(z_buf, &xz_proj[D], D * sizeof(float));

    // ---- 全局 SSM + 局部窗口注意力 ----
    ssmStep(layer, x_in, ssm_y);
    windowAttn(layer, x_in, attn_out);

    // ---- 门控融合：out = (y_global + y_local) * silu(z) ----
    for (uint32_t d = 0; d < D; d++) {
      xz_proj[d] = (ssm_y[d] + attn_out[d]) * silu(z_buf[d]);
    }

    // ---- RouteGate（MoD）：g = sigmoid(gate(ln_out))，软门控衰减低信息 token ----
#if HELIX_ROUTE_GATE
    {
      float gate_logit = 0.0f;
#if HELIX_WEIGHT_BITS == 4
      const uint8_t *gw = helix_route_gate_w[layer];
      for (uint32_t e = 0; e < E; e += 2) {
        uint8_t b = pgm_read_byte(&gw[e >> 1]);
        gate_logit += (float)((int8_t)((b & 0x0F) - 8)) * ln_out[e]
                    + (float)((int8_t)((b >> 4) - 8)) * ln_out[e + 1];
      }
      float gate = sigmoid(gate_logit * helix_route_gate_scale[layer][0]);
#else
      const int8_t *gw = helix_route_gate_w[layer];
      for (uint32_t e = 0; e < E; e++) {
        gate_logit += (float)(int8_t)pgm_read_byte(&gw[e]) * ln_out[e];
      }
      float gate = sigmoid(gate_logit * helix_route_gate_scale[layer]);
#endif
      for (uint32_t d = 0; d < D; d++) xz_proj[d] *= gate;
    }
#endif

    // ---- out_proj：D_INNER -> EMBED ----
    HX_MATVEC(helix_out_proj_w[layer], xz_proj, attn_out,
           E, D, helix_out_proj_scale[layer]);

    // ---- 残差连接 ----
    for (uint32_t e = 0; e < E; e++) x_buf[e] += attn_out[e];
  }

public:
  // 前向一步：输入一个 token，把 x_buf 更新为该 token 过完所有层的隐藏状态
  void forwardToken(uint32_t token) {
    const uint32_t E = HELIX_EMBED;
#if HELIX_WEIGHT_BITS == 4
    // Token embedding（INT4 per-channel：tok_emb 为 [V, E]，每行 token 一个 scale）
    const uint8_t *emb = &helix_tok_emb[token * (E >> 1)];
    float emb_scale = helix_tok_emb_scale[token];
    for (uint32_t i = 0; i < E; i += 2) {
      uint8_t b = pgm_read_byte(&emb[i >> 1]);
      x_buf[i]     = (float)((int8_t)((b & 0x0F) - 8)) * emb_scale;
      x_buf[i + 1] = (float)((int8_t)((b >> 4) - 8)) * emb_scale;
    }
#else
    // Token embedding（INT8 + scale）
    const int8_t *emb = &helix_tok_emb[token * E];
    for (uint32_t i = 0; i < E; i++) {
      x_buf[i] = (float)(int8_t)pgm_read_byte(&emb[i]) * helix_tok_emb_scale;
    }
#endif
    for (uint32_t l = 0; l < HELIX_LAYERS; l++) helixLayer(l);
    // Final LayerNorm（就地）
    layerNorm(x_buf, helix_ln_final_w, helix_ln_final_b, x_buf, E);
    seq_len++;   // 处理完一个 token，位置索引递增（窗口注意力用）
  }

  // 输出头：logits = out_head(x_buf)（独立输出头，非权重绑定）
  void projectToVocab() {
    const uint32_t E = HELIX_EMBED;
#if HELIX_WEIGHT_BITS == 4
    for (uint32_t i = 0; i < HELIX_VOCAB; i++) {
      const uint8_t *row = &helix_out_head[i * (E >> 1)];
      float sum = 0.0f;
      for (uint32_t j = 0; j < E; j += 2) {
        uint8_t b = pgm_read_byte(&row[j >> 1]);
        sum += (float)((int8_t)((b & 0x0F) - 8)) * x_buf[j]
             + (float)((int8_t)((b >> 4) - 8)) * x_buf[j + 1];
      }
      logits_buf[i] = sum * helix_out_head_scale[i];
    }
#else
    for (uint32_t i = 0; i < HELIX_VOCAB; i++) {
      const int8_t *row = &helix_out_head[i * E];
      float sum = 0.0f;
      for (uint32_t j = 0; j < E; j++) {
        sum += (float)(int8_t)pgm_read_byte(&row[j]) * x_buf[j];
      }
      logits_buf[i] = sum * helix_out_head_scale;
    }
#endif
  }

public:
  HelixInference() : seq_len(0), temperature(0.6f),
                     temp_start(1.0f), temp_end(0.3f), anneal_enabled(true),
                     top_k(40), max_gen_tokens(32) {}

  // 实时设置推理温度（退火关闭时生效）
  void setTemperature(float t) {
    if (t < 0.01f) t = 0.01f;
    if (t > 5.0f)  t = 5.0f;
    temperature = t;
  }
  float getTemperature() { return temperature; }

  // 设置退火参数（高温→低温）
  void setAnnealParams(float start, float end) {
    if (start < 0.01f) start = 0.01f;
    if (start > 5.0f)  start = 5.0f;
    if (end < 0.01f)   end = 0.01f;
    if (end > 5.0f)    end = 5.0f;
    temp_start = start;
    temp_end = end;
  }
  void enableAnneal(bool on) { anneal_enabled = on; }
  bool isAnnealEnabled() { return anneal_enabled; }

  // 设置 top-k 采样词数
  void setTopK(uint32_t k) {
    if (k < 1) k = 1;
    if (k > HELIX_MAX_TOP_K) k = HELIX_MAX_TOP_K;
    top_k = k;
  }
  uint32_t getTopK() { return top_k; }

  // 设置单次 infer() 最大生成 token 数
  void setMaxGenTokens(uint32_t n) {
    max_gen_tokens = (n > 0) ? n : 32;
  }
  uint32_t getMaxGenTokens() { return max_gen_tokens; }

  // 计算某一步的退火温度：线性从 temp_start 降到 temp_end
  float stepTemperature(uint16_t step) {
    if (!anneal_enabled) return temperature;
    const uint16_t ANNEAL_STEPS = 8;
    if (step >= ANNEAL_STEPS) return temp_end;
    float ratio = (float)step / (float)ANNEAL_STEPS;
    return temp_start + (temp_end - temp_start) * ratio;
  }

  bool begin() {
    mem.reset();

    ssm_state  = (float*)mem.alloc(HELIX_LAYERS * HELIX_D_INNER * HELIX_D_STATE * sizeof(float));
    k_cache    = (float*)mem.alloc(HELIX_LAYERS * HELIX_KV_HEADS * HELIX_WINDOW * HELIX_HEAD_DIM * sizeof(float));
    v_cache    = (float*)mem.alloc(HELIX_LAYERS * HELIX_KV_HEADS * HELIX_WINDOW * HELIX_HEAD_DIM * sizeof(float));
    a_decay    = (float*)mem.alloc(HELIX_LAYERS * HELIX_D_INNER * sizeof(float));

    x_buf       = (float*)mem.alloc(HELIX_EMBED * sizeof(float));
    ln_out      = (float*)mem.alloc(HELIX_EMBED * sizeof(float));
    x_in        = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    z_buf       = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    xz_proj     = (float*)mem.alloc(2 * HELIX_D_INNER * sizeof(float));
    ssm_xz      = (float*)mem.alloc((2 * HELIX_D_STATE + HELIX_D_INNER) * sizeof(float));
    dt_buf      = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    ssm_y       = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    attn_down   = (float*)mem.alloc((HELIX_Q_RANK > 0 ? HELIX_Q_RANK : 1) * sizeof(float));
    attn_q      = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    attn_kv     = (float*)mem.alloc(2 * HELIX_KV_HEADS * HELIX_HEAD_DIM * sizeof(float));
    attn_out    = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    attn_scores = (float*)mem.alloc(HELIX_WINDOW * sizeof(float));
    logits_buf  = (float*)mem.alloc(HELIX_VOCAB * sizeof(float));

    if (!ssm_state || !k_cache || !v_cache || !a_decay || !x_buf ||
        !ln_out || !x_in || !z_buf || !xz_proj || !ssm_xz || !dt_buf ||
        !ssm_y || !attn_down || !attn_q || !attn_kv || !attn_out ||
        !attn_scores || !logits_buf) {
      return false;
    }

    // 预计算每层每通道的衰减标量 a[d] = -exp(A_log[group[d]])，group[d] = d·S//D
    for (uint32_t l = 0; l < HELIX_LAYERS; l++) {
      for (uint32_t d = 0; d < HELIX_D_INNER; d++) {
        uint32_t g = (d * HELIX_N_SCALES) / HELIX_D_INNER;
        a_decay[l * HELIX_D_INNER + d] = -expf(helix_A_log[l][g]);
      }
    }

    resetState();
    return true;
  }

  void resetState() {
    memset(ssm_state, 0, HELIX_LAYERS * HELIX_D_INNER * HELIX_D_STATE * sizeof(float));
    memset(k_cache,   0, HELIX_LAYERS * HELIX_KV_HEADS * HELIX_WINDOW * HELIX_HEAD_DIM * sizeof(float));
    memset(v_cache,   0, HELIX_LAYERS * HELIX_KV_HEADS * HELIX_WINDOW * HELIX_HEAD_DIM * sizeof(float));
    seq_len = 0;
  }

  uint32_t memoryUsed() const { return mem.used(); }

  // 编码输入序列（逐 token 前向，累计状态；seq_len 由 forwardToken 内部递增）
  void encode(const uint32_t *tokens, uint32_t len) {
    for (uint32_t i = 0; i < len; i++) {
      forwardToken(tokens[i]);
    }
  }

  // 对当前状态计算 logits（golden 验证直接读取）
  const float* logits() {
    projectToVocab();
    return logits_buf;
  }

  // 采样下一个 token（top-k 概率采样，温度在此处生效）
  uint32_t sampleToken(float temperature) {
    projectToVocab();
    float temp = temperature > 0.01f ? temperature : 0.01f;

    // 1. 温度缩放 + 屏蔽特殊 token（PAD/UNK/SOS/EOS）
    float max_logit = -1e30f;
    for (uint32_t i = 0; i < HELIX_VOCAB; i++) {
      if (i < 4) {
        logits_buf[i] = -1e30f;
      } else {
        logits_buf[i] /= temp;
      }
      if (logits_buf[i] > max_logit) max_logit = logits_buf[i];
    }

    // 2. Stable softmax
    for (uint32_t i = 4; i < HELIX_VOCAB; i++) {
      logits_buf[i] = expf(logits_buf[i] - max_logit);
    }

    // 3. Top-k：选出概率最高的 k 个
    uint32_t k = top_k;
    if (k > HELIX_VOCAB - 4) k = HELIX_VOCAB - 4;
    if (k < 1) k = 1;

    float    topk_probs[HELIX_MAX_TOP_K];
    uint32_t topk_idx[HELIX_MAX_TOP_K];
    uint32_t heap_size = 0;
    for (uint32_t i = 4; i < HELIX_VOCAB; i++) {
      float v = logits_buf[i];
      if (heap_size < k) {
        // 插入并上浮（小顶堆）
        uint32_t p = heap_size++;
        topk_probs[p] = v;
        topk_idx[p] = i;
        while (p > 0) {
          uint32_t parent = (p - 1) >> 1;
          if (topk_probs[parent] <= topk_probs[p]) break;
          float tv = topk_probs[parent]; topk_probs[parent] = topk_probs[p]; topk_probs[p] = tv;
          uint32_t ti = topk_idx[parent]; topk_idx[parent] = topk_idx[p]; topk_idx[p] = ti;
          p = parent;
        }
      } else if (v > topk_probs[0]) {
        // 替换堆顶并下沉
        uint32_t p = 0;
        topk_probs[0] = v;
        topk_idx[0] = i;
        while (true) {
          uint32_t l = (p << 1) + 1, r = l + 1, m = p;
          if (l < heap_size && topk_probs[l] < topk_probs[m]) m = l;
          if (r < heap_size && topk_probs[r] < topk_probs[m]) m = r;
          if (m == p) break;
          float tv = topk_probs[p]; topk_probs[p] = topk_probs[m]; topk_probs[m] = tv;
          uint32_t ti = topk_idx[p]; topk_idx[p] = topk_idx[m]; topk_idx[m] = ti;
          p = m;
        }
      }
    }

    float ksum = 0.0f;
    for (uint32_t n = 0; n < heap_size; n++) ksum += topk_probs[n];

    if (ksum <= 0.0f) return topk_idx[0];

    // 4. 按概率采样
    float r = (float)esp_random() / 4294967295.0f;
    float cum = 0.0f;
    uint32_t chosen = topk_idx[0];
    for (uint32_t n = 0; n < k; n++) {
      cum += topk_probs[n] / ksum;
      if (r <= cum) { chosen = topk_idx[n]; break; }
    }
    return chosen;
  }

  // 主推理接口：输入 UTF-8 文本，自回归生成，输出 UTF-8 文本
  uint16_t infer(const char *input, char *output, uint16_t maxOutputLen) {
    resetState();
#ifndef HELIX_HOST_TEST
    Serial.println("[dbg] reset");
#endif

    uint32_t seq[HELIX_MAX_SEQ];
    uint16_t seqLen = helix_tokenize_utf8(input, seq, HELIX_MAX_SEQ);
    if (seqLen == 0) return 0;
#ifndef HELIX_HOST_TEST
    Serial.printf("[dbg] tokenize=%u\n", (unsigned)seqLen);
#endif

    // 喂 SOS 起始 token（对齐训练端 [SOS] + input tokens）
    forwardToken(HELIX_SOS_TOKEN);
    encode(seq, seqLen);
#ifndef HELIX_HOST_TEST
    Serial.println("[dbg] encode done");
#endif

    uint16_t outIdx = 0;
    uint16_t genCount = 0;

    while (genCount < max_gen_tokens && outIdx < maxOutputLen - 4) {
      uint32_t tok = sampleToken(stepTemperature(genCount));
#ifndef HELIX_HOST_TEST
      Serial.printf("[dbg] gen%u tok=%u\n", (unsigned)genCount, (unsigned)tok);
#endif

      if (tok == HELIX_EOS_TOKEN || tok == HELIX_PAD_TOKEN) break;
      if (tok < 4) continue;   // 防御：跳过特殊 token（sampleToken 已屏蔽）

      char charBuf[4];
      uint8_t charLen;
      helix_token_to_utf8(tok, charBuf, charLen);
      for (uint8_t j = 0; j < charLen && outIdx < maxOutputLen - 1; j++) {
        output[outIdx++] = charBuf[j];
      }

      forwardToken(tok);   // 把生成的 token 喂回，更新状态
      genCount++;
    }
#ifndef HELIX_HOST_TEST
    Serial.printf("[dbg] done outIdx=%u gen=%u\n", (unsigned)outIdx, (unsigned)genCount);
#endif

    output[outIdx] = '\0';
    return outIdx;
  }
};

#endif // HELIX_INFERENCE_H
