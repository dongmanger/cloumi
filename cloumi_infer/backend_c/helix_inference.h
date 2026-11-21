#ifndef HELIX_INFERENCE_H
#define HELIX_INFERENCE_H

// ============================================================
// CloumiInfer 内核副本（cloumi_infer/backend_c）
//
// 来源：g:\Cloumi\Cloumi-Text-Helix\helix_inference.h（部署副本，非 Nucleus 旧版）
// 上游 sha256：e8a3eb51408979d02cd41d6c0b21244b83e12c2cc1d557910a55fa77b7c352fd
// 本副本仅新增本注释段与 HELIX_KERNEL_VERSION 宏，其余与上游保持一致。
// 修改内核后必须同步更新 backend_c/MANIFEST.json，否则 deploy 会拒绝部署。
// ============================================================
#define HELIX_KERNEL_VERSION "1.3.0"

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

// 串口调试输出开关（1=开；0=关，避免 [dbg] 噪音污染协议串口流）
#ifndef HELIX_DEBUG
#define HELIX_DEBUG 0
#endif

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
  #include <esp_heap_caps.h>
  #include "esp_random.h"
#endif

#include "helix_model_data.h"

// ============================================================
// 内存池（堆分配，避免栈溢出）
//   大模型（teacher 等）激活缓冲 ~552KB > 内部 SRAM 320KB，
//   需优先放 PSRAM。HX_MEM_POOL_PSRAM=1 时用 heap_caps_malloc 走 PSRAM，
//   失败则降级内部 SRAM。PC 宿主测试（HELIX_HOST_TEST）退化为 malloc。
// ============================================================
#define HX_MEM_POOL_SIZE (1024 * 1024)

#ifndef HX_MEM_POOL_PSRAM
#define HX_MEM_POOL_PSRAM 1
#endif

class HxMemoryPool {
private:
  uint8_t *pool;
  uint32_t capacity;
  uint32_t ptr;
public:
  HxMemoryPool() : pool(nullptr), capacity(0), ptr(0) {}

  bool init() {
#ifdef HELIX_HOST_TEST
    pool = (uint8_t*)malloc(HX_MEM_POOL_SIZE);
#else
#if HX_MEM_POOL_PSRAM
    pool = (uint8_t*)heap_caps_malloc(HX_MEM_POOL_SIZE, MALLOC_CAP_SPIRAM);
    if (!pool) {
      pool = (uint8_t*)heap_caps_malloc(HX_MEM_POOL_SIZE, MALLOC_CAP_8BIT);
    }
#else
    pool = (uint8_t*)heap_caps_malloc(HX_MEM_POOL_SIZE, MALLOC_CAP_8BIT);
#endif
#endif
    capacity = pool ? HX_MEM_POOL_SIZE : 0;
    return pool != nullptr;
  }

  void* alloc(uint32_t size) {
    if (!pool || ptr + size > capacity) return nullptr;
    void* p = &pool[ptr];
    ptr += (size + 3) & ~3u;  // 4-byte align
    return p;
  }
  void reset() { ptr = 0; }
  uint32_t used() const { return ptr; }
};

// ============================================================
// FP16（半精度）→ float 位级转换（HELIX_FP16_HEAD=1 时 tok_emb/out_head 用 FP16）
// ============================================================
static inline float helix_half2float(uint16_t h) {
  union { uint32_t u; float f; } o;
  uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
  uint32_t exp  = (h >> 10) & 0x1Fu;
  uint32_t frac = h & 0x03FFu;
  if (exp == 0) {
    if (frac == 0) {
      o.u = sign;                          // +/-0
    } else {
      int e = -14;                         // subnormal -> normalized
      uint32_t m = frac;
      while ((m & 0x0400u) == 0) { m <<= 1; e--; }
      o.u = sign | ((uint32_t)(127 + e) << 23) | ((m & 0x03FFu) << 13);
    }
  } else if (exp == 0x1Fu) {
    o.u = sign | 0x7F800000u | (frac << 13);  // inf/nan
  } else {
    o.u = sign | ((exp - 15 + 127) << 23) | (frac << 13);
  }
  return o.f;
}

// ============================================================
// 特殊 token 约定（与 chinese_vocab.h 一致）
// ============================================================
#define HELIX_PAD_TOKEN 0
#define HELIX_UNK_TOKEN 1
#define HELIX_SOS_TOKEN 2
#define HELIX_EOS_TOKEN 3

// ---- 附属结构开关默认值（导出的 helix_model_data.h 会显式定义；这里兜底旧 header）----
#ifndef HELIX_KV_MODE
#define HELIX_KV_MODE 0        // 0=kv_proj 联合投影，1=MLA 潜向量
#endif
#ifndef HELIX_KV_RANK
#define HELIX_KV_RANK 0
#endif
#ifndef HELIX_USE_HADAMARD
#define HELIX_USE_HADAMARD 0
#endif
#ifndef HELIX_USE_MOE
#define HELIX_USE_MOE 0
#endif
#ifndef HELIX_MOE_EXPERTS
#define HELIX_MOE_EXPERTS 1
#endif
#ifndef HELIX_MOE_TOP_K
#define HELIX_MOE_TOP_K 1
#endif
#ifndef HELIX_MOE_HIDDEN
#define HELIX_MOE_HIDDEN 1
#endif
#ifndef HELIX_USE_PFC
#define HELIX_USE_PFC 0
#endif
#ifndef HELIX_USE_RWKV_CM
#define HELIX_USE_RWKV_CM 0
#endif
#ifndef HELIX_USE_ENGRAM
#define HELIX_USE_ENGRAM 0
#endif
#ifndef HELIX_ENGRAM_SLOTS
#define HELIX_ENGRAM_SLOTS 1
#endif
#ifndef HELIX_ENGRAM_NGRAM
#define HELIX_ENGRAM_NGRAM 2
#endif
#ifndef HELIX_EARLY_EXITS
#define HELIX_EARLY_EXITS 0
#endif
#ifndef HELIX_USE_MEMORY
#define HELIX_USE_MEMORY 0
#endif
#ifndef HELIX_MEM_STATIC
#define HELIX_MEM_STATIC 0
#endif
#ifndef HELIX_MEM_DYN
#define HELIX_MEM_DYN 0
#endif
#ifndef HELIX_MEM_HEADS
#define HELIX_MEM_HEADS 1
#endif
#ifndef HELIX_MEM_STRIDE
#define HELIX_MEM_STRIDE 1
#endif
#ifndef HELIX_USE_NEUROMOD
#define HELIX_USE_NEUROMOD 0
#endif
#ifndef HELIX_N_MOD
#define HELIX_N_MOD 4
#endif
// memory 注意力分数缓冲长度 = max(静态槽, 动态槽)
#if HELIX_MEM_STATIC > HELIX_MEM_DYN
#define HELIX_MEM_SCORES HELIX_MEM_STATIC
#else
#define HELIX_MEM_SCORES HELIX_MEM_DYN
#endif

// top-k 采样上限（与 transformer_inference.h 的 MAX_TOP_K 对齐）
#define HELIX_MAX_TOP_K 64

// 单次 infer() 最大生成 token 数上限（重复惩罚历史缓冲区大小）
#define HELIX_MAX_GEN_TOKENS 64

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

#if HELIX_KV_MODE
  float *kv_lat;       // [KV_RANK]   MLA 的 K/V 共享潜向量
#endif
#if HELIX_USE_MOE
  float *moe_router;   // [EXPERTS]   router logits（含 PFC 偏置）
  float *moe_h;        // [MOE_HIDDEN] 专家隐层
  float *moe_acc;      // [D_INNER]   专家输出累加
  float *moe_pick;     // [TOP_K]     top-k 权重
  uint16_t *moe_idx;   // [TOP_K]     top-k 专家下标
#if HELIX_USE_PFC
  float *pfc_sum;      // [D_INNER]   慢门控累积和（与 PyTorch step 同口径：全层共享）
  float *pfc_mean;     // [D_INNER]   累积均值
  float *pfc_logits;   // [EXPERTS]   专家偏置
  uint32_t pfc_n;      // 累积步数
#endif
#endif
#if HELIX_USE_RWKV_CM
  float *cm_rb;        // [D_INNER]
  float *cm_kb;        // [D_INNER]
  float *cm_vb;        // [D_INNER]
#endif
#if HELIX_USE_ENGRAM
  uint16_t *engram_hist;   // [NGRAM] 最近 token（hist[0]=上一步）
  uint32_t engram_len;     // 有效历史长度
#endif
#if HELIX_EARLY_EXITS > 0
  float *exit_logits;      // [VOCAB] 早退层 logits
  bool   exit_ready;       // 本步是否命中早退层
  float  early_threshold;  // <=0 关闭早退判定
  uint16_t exit_layer;     // 命中的层索引（0-based）
#endif
#if HELIX_USE_MEMORY
  float *mem_q;            // [EMBED]      查询向量
  float *mem_scores;       // [max(STATIC,DYN)] 注意力分数
  float *mem_acc;          // [EMBED]      记忆输出累加
  float *mem_y;            // [EMBED]      记忆通路输出（并入门控融合）
  float *mem_k;            // [DYN*EMBED]  动态槽 key（环形）
  float *mem_v;            // [DYN*EMBED]  动态槽 value（环形）
  uint32_t mem_w;          // 环形写指针
  uint32_t mem_n;          // 已填充槽数（<= DYN）
#endif
#if HELIX_USE_NEUROMOD
  float nd_mod[HELIX_N_MOD];   // 当前调质向量（host 设置；未设置则恒等）
  bool  nd_set;
  float *nd_prev;          // [EMBED] 上一步 LN 输出（ACh 新奇度用）
  bool  nd_has_prev;
#endif

  uint32_t seq_len;    // 当前已处理 token 数（窗口注意力用）

  // ---- 采样配置 ----
  float    temperature;
  float    temp_start;
  float    temp_end;
  bool     anneal_enabled;
  uint32_t top_k;
  uint32_t max_gen_tokens;   // infer() 单次最大生成 token 数
  float    rep_penalty;      // 重复惩罚系数（>1 抑制已生成 token，1.0=关闭）
  float    min_p;            // min-p 采样阈值系数（0=关闭；阈值=p_max*min_p）
  bool     ban_leading_punct; // 第一个生成 token 禁止标点（消除"！你好"开头污染）
  uint32_t gen_hist[HELIX_MAX_GEN_TOKENS];  // 已生成 token 历史（重复惩罚用）
  uint16_t gen_hist_len;     // gen_hist 有效长度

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

  // ---- 附属权重固定 INT8 per-tensor 的矩阵乘（与主干 bits 无关）----
#if HELIX_WEIGHT_BITS == 4
  void matVecI8(const int8_t *W, const float *x, float *y,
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
#else
  void matVecI8(const int8_t *W, const float *x, float *y,
                uint32_t rows, uint32_t cols, float scale) {
    matVec(W, x, y, rows, cols, scale);
  }
#endif
  #define HX_MATVEC_I8(W, X, Y, R, C, SCALE) matVecI8(W, X, Y, R, C, SCALE)

  // Walsh-Hadamard 变换（Sylvester，n 必须是 2 的幂；归一化 1/sqrt(n)）
  void wht(float *x, uint32_t n) {
    for (uint32_t k = 1; k < n; k <<= 1) {
      for (uint32_t i = 0; i < n; i += (k << 1)) {
        for (uint32_t j = 0; j < k; j++) {
          float a = x[i + j], b = x[i + j + k];
          x[i + j] = a + b;
          x[i + j + k] = a - b;
        }
      }
    }
    float inv = 1.0f / sqrtf((float)n);
    for (uint32_t i = 0; i < n; i++) x[i] *= inv;
  }

  // Hadamard 通道混合：y = H @ (d ⊙ (H @ x))，与 HadamardMix.forward 一致
  void hadamardMix(const float *x, const float *d, float *y, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) y[i] = x[i];
    wht(y, n);
    for (uint32_t i = 0; i < n; i++) y[i] *= d[i];
    wht(y, n);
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
#if HELIX_KV_MODE
    // MLA：k/v 共享潜向量 lat = kv_down(x)，再分别 k_up / v_up 展开
    HX_MATVEC(helix_kv_down_w[layer], x_in, kv_lat,
              HELIX_KV_RANK, D, helix_kv_down_scale[layer]);
    HX_MATVEC(helix_k_up_w[layer], kv_lat, attn_kv,
              KH * hd, HELIX_KV_RANK, helix_k_up_scale[layer]);
    HX_MATVEC(helix_v_up_w[layer], kv_lat, &attn_kv[KH * hd],
              KH * hd, HELIX_KV_RANK, helix_v_up_scale[layer]);
#else
    HX_MATVEC(helix_kv_proj_w[layer], x_in, attn_kv,
           2 * KH * hd, D, helix_kv_proj_scale[layer]);
#endif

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

  // GELU（erf 精确版，与 PyTorch F.gelu 默认一致）
  float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678f)); }

#if HELIX_USE_MOE
  // MoE 稀疏专家通道混合（+ PFC 前额叶慢门控偏置），与 MoEFFN.step 路径一致：
  //   logits = router(x) [+ W_pfc·mean(out)]
  //   top-k -> softmax 权重 -> 逐专家 h = gelu(x@w1[e])，y += (h@w2[e])*gate
  // 专家权重固定 INT8 per-tensor（w1/w2 导出时已转成 [out][in]）。
  void moeFFN(uint32_t layer, const float *x, float *y) {
    const uint32_t D = HELIX_D_INNER;
    const uint32_t EX = HELIX_MOE_EXPERTS;
    uint32_t K = HELIX_MOE_TOP_K;
    if (K > EX) K = EX;

    HX_MATVEC_I8(helix_moe_router_w[layer], x, moe_router,
                 EX, D, helix_moe_router_scale[layer]);

#if HELIX_USE_PFC
    // 慢状态 = out 的因果累积均值；pfc_sum/pfc_n 全层共享（与 PyTorch cache 同键一致）
    pfc_n += 1;
    for (uint32_t d = 0; d < D; d++) pfc_sum[d] += x[d];
    {
      float inv = 1.0f / (float)pfc_n;
      for (uint32_t d = 0; d < D; d++) pfc_mean[d] = pfc_sum[d] * inv;
    }
    HX_MATVEC_I8(helix_pfc_w[layer], pfc_mean, pfc_logits,
                 EX, D, helix_pfc_scale[layer]);
    for (uint32_t e = 0; e < EX; e++) moe_router[e] += pfc_logits[e];
#endif

    // top-k 选择（EX 很小，朴素选择；顺序不影响结果）
    for (uint32_t k = 0; k < K; k++) {
      uint32_t best = 0;
      float best_v = -1e30f;
      for (uint32_t e = 0; e < EX; e++) {
        bool used = false;
        for (uint32_t j = 0; j < k; j++) {
          if (moe_idx[j] == e) { used = true; break; }
        }
        if (used) continue;
        if (moe_router[e] > best_v) { best_v = moe_router[e]; best = e; }
      }
      moe_idx[k] = (uint16_t)best;
      moe_pick[k] = best_v;
    }
    softmax(moe_pick, K);

    for (uint32_t d = 0; d < D; d++) moe_acc[d] = 0.0f;
    for (uint32_t k = 0; k < K; k++) {
      uint32_t e = moe_idx[k];
      HX_MATVEC_I8(helix_moe_w1_w[layer][e], x, moe_h,
                   HELIX_MOE_HIDDEN, D, helix_moe_w1_scale[layer][e]);
      for (uint32_t h = 0; h < HELIX_MOE_HIDDEN; h++) moe_h[h] = gelu(moe_h[h]);
      HX_MATVEC_I8(helix_moe_w2_w[layer][e], moe_h, y,
                   D, HELIX_MOE_HIDDEN, helix_moe_w2_scale[layer][e]);
      for (uint32_t d = 0; d < D; d++) moe_acc[d] += y[d] * moe_pick[k];
    }
    for (uint32_t d = 0; d < D; d++) y[d] = moe_acc[d];
  }
#endif

#if HELIX_USE_RWKV_CM
  // RWKV-CM 通道混合：out = sigmoid(r) ⊙ (v ⊙ relu(k)²)
  void cmMix(uint32_t layer, const float *x, float *y) {
    const uint32_t D = HELIX_D_INNER;
    HX_MATVEC_I8(helix_cm_r_w[layer], x, cm_rb, D, D, helix_cm_r_scale[layer]);
    HX_MATVEC_I8(helix_cm_k_w[layer], x, cm_kb, D, D, helix_cm_k_scale[layer]);
    HX_MATVEC_I8(helix_cm_v_w[layer], x, cm_vb, D, D, helix_cm_v_scale[layer]);
    for (uint32_t d = 0; d < D; d++) {
      float kk = cm_kb[d] > 0.0f ? cm_kb[d] : 0.0f;
      y[d] = sigmoid(cm_rb[d]) * (cm_vb[d] * kk * kk);
    }
  }
#endif

#if HELIX_USE_ENGRAM
  // Engram 哈希 n-gram 查表：x += table[hash(tok, 前 NGRAM-1 个 token)]
  // 哈希与 helix.py _ngram_slots 一致：slot = tok % S；slot = (slot*131+prev) % S
  void engramAdd(uint32_t token) {
    const uint32_t S = HELIX_ENGRAM_SLOTS;
    const uint32_t E = HELIX_EMBED;
    uint32_t slot = token % S;
    for (uint32_t k = 1; k < HELIX_ENGRAM_NGRAM; k++) {
      uint32_t prev = (k <= engram_len) ? (uint32_t)engram_hist[k - 1] : 0u;
      slot = (slot * 131u + prev) % S;
    }
    const int8_t *row = &helix_engram_table[slot * E];
    float sc = helix_engram_scale[slot];
    for (uint32_t i = 0; i < E; i++) {
      x_buf[i] += (float)(int8_t)pgm_read_byte(&row[i]) * sc;
    }
    // 更新历史：hist[k-1] = 距当前 k 步前的 token
    for (uint32_t k = HELIX_ENGRAM_NGRAM - 1; k > 0; k--) {
      engram_hist[k] = engram_hist[k - 1];
    }
    engram_hist[0] = (uint16_t)token;
    if (engram_len < HELIX_ENGRAM_NGRAM - 1) engram_len++;
  }
#endif

#if HELIX_EARLY_EXITS > 0
  // EarlyRise 早退头：层后算轻量出词 logits，置信度达标则 latch 为出词来源。
  // 与 PyTorch step_with_exits 一致：仍跑满全部层，只改变采样所用 logits；
  // 多个早退层按层序取「第一个达标者」。阈值<=0 关闭（默认）。
  void earlyMaybe(uint32_t layer) {
    if (early_threshold <= 0.0f || exit_ready) return;
    for (uint32_t i = 0; i < HELIX_EARLY_EXITS; i++) {
      if (helix_early_layer[i] != layer) continue;
      // 早退头输入 = ln_final(h)（h 为该层残差后的隐藏状态）
      layerNorm(x_buf, helix_ln_final_w, helix_ln_final_b, ln_out, HELIX_EMBED);
      for (uint32_t v = 0; v < HELIX_VOCAB; v++) {
        const int8_t *row = &helix_early_head_w[i][v * HELIX_EMBED];
        float sum = 0.0f;
        for (uint32_t j = 0; j < HELIX_EMBED; j++) {
          sum += (float)(int8_t)pgm_read_byte(&row[j]) * ln_out[j];
        }
        exit_logits[v] = sum * helix_early_head_scale[i];
      }
      // 置信度：mask PAD/UNK/SOS 后 softmax 的最大概率（不除温度，与训练一致）
      float max_v = -1e30f;
      for (uint32_t v = 3; v < HELIX_VOCAB; v++) {
        if (exit_logits[v] > max_v) max_v = exit_logits[v];
      }
      float sum = 0.0f;
      for (uint32_t v = 3; v < HELIX_VOCAB; v++) sum += expf(exit_logits[v] - max_v);
      float conf = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
      if (conf >= early_threshold) {
        exit_ready = true;
        exit_layer = (uint16_t)layer;
      }
      return;
    }
  }
#endif

#if HELIX_USE_MEMORY
  // 显式记忆槽召回（与 MemorySlots.step 一致，第三条通路）
  //   B1 静态槽：softmax(q·static_k * hd^-0.5)·static_v，全层常驻、无因果掩码
  //   B2 动态槽：每 STRIDE 步把 dyn_k/dyn_v 写入环形槽，再对已填槽做 softmax 召回
  // 注意 static_k 在 PyTorch 里按 view(H, S, hd) 重解释连续内存，故下标为
  // (h*S + s)*hd + j；动态槽是 [M, D] 行主序，下标为 m*D + h*hd + j。
  void memoryRecall(uint32_t layer, const float *x, float *y) {
    const uint32_t D = HELIX_D_INNER;
    const uint32_t H = HELIX_MEM_HEADS;
    const uint32_t hd = D / H;
    const float inv = 1.0f / sqrtf((float)hd);

    HX_MATVEC_I8(helix_mem_q_w[layer], x, mem_q, D, D, helix_mem_q_scale[layer]);
    for (uint32_t i = 0; i < D; i++) mem_acc[i] = 0.0f;

#if HELIX_MEM_STATIC > 0
    {
      const uint32_t S = HELIX_MEM_STATIC;
      const float sks = helix_mem_sk_scale[layer];
      const float svs = helix_mem_sv_scale[layer];
      for (uint32_t h = 0; h < H; h++) {
        const float *qh = &mem_q[h * hd];
        for (uint32_t s = 0; s < S; s++) {
          const int8_t *row = &helix_mem_sk_w[layer][(h * S + s) * hd];
          float sum = 0.0f;
          for (uint32_t j = 0; j < hd; j++) {
            sum += (float)(int8_t)pgm_read_byte(&row[j]) * qh[j];
          }
          mem_scores[s] = sum * sks * inv;
        }
        softmax(mem_scores, S);
        for (uint32_t s = 0; s < S; s++) {
          const int8_t *row = &helix_mem_sv_w[layer][(h * S + s) * hd];
          float p = mem_scores[s];
          for (uint32_t j = 0; j < hd; j++) {
            mem_acc[h * hd + j] += p * (float)(int8_t)pgm_read_byte(&row[j]) * svs;
          }
        }
      }
    }
#endif

#if HELIX_MEM_DYN > 0
    {
      const uint32_t M = HELIX_MEM_DYN;
      if (seq_len % HELIX_MEM_STRIDE == 0) {
        HX_MATVEC_I8(helix_mem_dk_w[layer], x, &mem_k[mem_w * D],
                     D, D, helix_mem_dk_scale[layer]);
        HX_MATVEC_I8(helix_mem_dv_w[layer], x, &mem_v[mem_w * D],
                     D, D, helix_mem_dv_scale[layer]);
        mem_w = (mem_w + 1) % M;
        if (mem_n < M) mem_n++;
      }
      if (mem_n > 0) {
        for (uint32_t h = 0; h < H; h++) {
          const float *qh = &mem_q[h * hd];
          for (uint32_t m = 0; m < M; m++) {
            if (m >= mem_n) { mem_scores[m] = -1e30f; continue; }
            const float *row = &mem_k[m * D + h * hd];
            float sum = 0.0f;
            for (uint32_t j = 0; j < hd; j++) sum += row[j] * qh[j];
            mem_scores[m] = sum * inv;
          }
          softmax(mem_scores, M);
          for (uint32_t m = 0; m < mem_n; m++) {
            float p = mem_scores[m];
            if (p == 0.0f) continue;
            const float *row = &mem_v[m * D + h * hd];
            for (uint32_t j = 0; j < hd; j++) mem_acc[h * hd + j] += p * row[j];
          }
        }
      }
    }
#endif
    memcpy(y, mem_acc, D * sizeof(float));
  }
#endif

#if HELIX_USE_NEUROMOD
  // 逐层调质增益（与 NeuromodScale.step 一致）：
  //   out = out*(1 + Σ m_k·gain_k) + Σ m_k·bias_k
  // m 的第 2 维（ACh）用逐 token 余弦新奇度替换；首步/无历史取中性 0.5。
  // host 未调用 setNeuromod() 时恒等（等价 PyTorch 的 m=None）。
  // 注意 prev_ln 与 PyTorch cache["prev_x"] 同口径：每层都会覆盖。
  void neuromodApply(uint32_t layer, float *out) {
    if (!nd_set) return;
    const uint32_t E = HELIX_EMBED;
    const uint32_t N = HELIX_N_MOD;
    float m[HELIX_N_MOD];
    for (uint32_t k = 0; k < N; k++) m[k] = nd_mod[k];
    if (N > 2) {
      float nov = 0.5f;
      if (nd_has_prev) {
        float dot = 0.0f, na = 0.0f, nb = 0.0f;
        for (uint32_t i = 0; i < E; i++) {
          dot += ln_out[i] * nd_prev[i];
          na += ln_out[i] * ln_out[i];
          nb += nd_prev[i] * nd_prev[i];
        }
        if (na > 0.0f && nb > 0.0f) {
          float cs = dot / (sqrtf(na) * sqrtf(nb));
          if (cs > 1.0f) cs = 1.0f;
          if (cs < -1.0f) cs = -1.0f;
          nov = 0.5f * (1.0f - cs);
          if (nov < 0.0f) nov = 0.0f;
          if (nov > 1.0f) nov = 1.0f;
        }
      }
      m[2] = nov;
    }
    for (uint32_t i = 0; i < E; i++) {
      float g = 0.0f, b = 0.0f;
      for (uint32_t k = 0; k < N; k++) {
        g += m[k] * helix_nd_gain[layer][k * E + i];
        b += m[k] * helix_nd_bias[layer][k * E + i];
      }
      out[i] = out[i] * (1.0f + g) + b;
    }
    memcpy(nd_prev, ln_out, E * sizeof(float));
    nd_has_prev = true;
  }
#endif

  // 单层 Helix 块：LN -> in_proj -> (SSM + 窗口注意力) -> 门控融合 -> out_proj -> 残差
  void helixLayer(uint32_t layer) {
    const uint32_t E = HELIX_EMBED;
    const uint32_t D = HELIX_D_INNER;

    // ---- Pre-LN ----
    layerNorm(x_buf, helix_ln_w[layer], helix_ln_b[layer], ln_out, E);

    // ---- in_proj -> [x_in | z]（Hadamard 时改为两次 WHT 通道混合）----
#if HELIX_USE_HADAMARD
    hadamardMix(ln_out, helix_mix_x_d[layer], x_in, E);
    hadamardMix(ln_out, helix_mix_z_d[layer], z_buf, E);
#else
    HX_MATVEC(helix_in_proj_w[layer], ln_out, xz_proj,
           2 * D, E, helix_in_proj_scale[layer]);
    memcpy(x_in, xz_proj, D * sizeof(float));
    memcpy(z_buf, &xz_proj[D], D * sizeof(float));
#endif

    // ---- 全局 SSM + 局部窗口注意力 + 显式记忆召回 ----
    ssmStep(layer, x_in, ssm_y);
    windowAttn(layer, x_in, attn_out);
#if HELIX_USE_MEMORY
    memoryRecall(layer, x_in, mem_y);
#endif

    // ---- 门控融合：out = (y_global + y_local + y_mem) * silu(z) ----
    for (uint32_t d = 0; d < D; d++) {
#if HELIX_USE_MEMORY
      xz_proj[d] = (ssm_y[d] + attn_out[d] + mem_y[d]) * silu(z_buf[d]);
#else
      xz_proj[d] = (ssm_y[d] + attn_out[d]) * silu(z_buf[d]);
#endif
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

    // ---- 通道混合：Hadamard 替代 out_proj；MoE / RWKV-CM 之后仍过 out_proj ----
#if HELIX_USE_HADAMARD
    hadamardMix(xz_proj, helix_out_mix_d[layer], attn_out, E);
#else
#if HELIX_USE_MOE
    moeFFN(layer, xz_proj, attn_out);
#elif HELIX_USE_RWKV_CM
    cmMix(layer, xz_proj, attn_out);
#else
    memcpy(attn_out, xz_proj, D * sizeof(float));
#endif
    HX_MATVEC(helix_out_proj_w[layer], attn_out, z_buf,
           E, D, helix_out_proj_scale[layer]);
    memcpy(attn_out, z_buf, E * sizeof(float));
#endif

#if HELIX_USE_NEUROMOD
    neuromodApply(layer, attn_out);   // 逐层调质（未 setNeuromod 时恒等）
#endif

    // ---- 残差连接 ----
    for (uint32_t e = 0; e < E; e++) x_buf[e] += attn_out[e];
  }

public:
  // 前向一步：输入一个 token，把 x_buf 更新为该 token 过完所有层的隐藏状态
  void forwardToken(uint32_t token) {
    const uint32_t E = HELIX_EMBED;
#if HELIX_FP16_HEAD
    // Token embedding（FP16：tok_emb 为 [V, E]，无 scale）
    const uint16_t *emb = &helix_tok_emb[token * E];
    for (uint32_t i = 0; i < E; i++) {
      x_buf[i] = helix_half2float(pgm_read_word(&emb[i]));
    }
#elif HELIX_WEIGHT_BITS == 4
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
#if HELIX_EARLY_EXITS > 0
    exit_ready = false;   // 每个新 token 重新判定（早退状态只属于"上一个 token"）
#endif
#if HELIX_USE_ENGRAM
    engramAdd(token);     // Engram 记忆加在层循环前的残差流上（与 PyTorch 一致）
#endif
    for (uint32_t l = 0; l < HELIX_LAYERS; l++) {
      helixLayer(l);
#if HELIX_EARLY_EXITS > 0
      earlyMaybe(l);      // 早退只记录出词 logits，不省层计算
#endif
    }
    // Final LayerNorm（就地）
    layerNorm(x_buf, helix_ln_final_w, helix_ln_final_b, x_buf, E);
    seq_len++;   // 处理完一个 token，位置索引递增（窗口注意力用）
  }

  // 输出头：logits = out_head(x_buf)（独立输出头，非权重绑定）
  void projectToVocab() {
    const uint32_t E = HELIX_EMBED;
#if HELIX_FP16_HEAD
    for (uint32_t i = 0; i < HELIX_VOCAB; i++) {
      const uint16_t *row = &helix_out_head[i * E];
      float sum = 0.0f;
      for (uint32_t j = 0; j < E; j++) {
        sum += helix_half2float(pgm_read_word(&row[j])) * x_buf[j];
      }
      logits_buf[i] = sum;
    }
#elif HELIX_WEIGHT_BITS == 4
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
                     temp_start(1.0f), temp_end(0.3f), anneal_enabled(false),
                     top_k(40), max_gen_tokens(16),
                     rep_penalty(1.5f), min_p(0.05f), ban_leading_punct(true),
                     gen_hist_len(0) {
#if HELIX_EARLY_EXITS > 0
    early_threshold = -1.0f;   // 默认关闭早退；宿主可 setEarlyThreshold() 开启
    exit_ready = false;
    exit_layer = 0;
#endif
#if HELIX_USE_NEUROMOD
    nd_set = false;            // 未设置调质向量时恒等（等价 PyTorch m=None）
    nd_has_prev = false;
    for (uint32_t k = 0; k < HELIX_N_MOD; k++) nd_mod[k] = 0.0f;
#endif
  }

  // 实时设置推理温度（退火关闭时生效）；设 0 进入贪心解码（argmax）
  void setTemperature(float t) {
    if (t < 0.0f) t = 0.0f;
    if (t > 5.0f) t = 5.0f;
    temperature = t;
  }
  float getTemperature() { return temperature; }

  // 设置重复惩罚系数（对齐电脑端 generate_incremental 的 rep_penalty）
  // 1.0=关闭；>1 抑制已生成 token 的重复（正 logits 除、负 logits 乘）
  void setRepPenalty(float r) {
    if (r < 1.0f) r = 1.0f;
    if (r > 5.0f) r = 5.0f;
    rep_penalty = r;
  }
  float getRepPenalty() { return rep_penalty; }

  // 设置 min-p 采样阈值系数（对齐电脑端 _sample_min_p 的 min_p）
  // 阈值 = p_max * min_p，低于阈值的 token 概率置 0；0=关闭
  void setMinP(float p) {
    if (p < 0.0f) p = 0.0f;
    if (p > 1.0f) p = 1.0f;
    min_p = p;
  }
  float getMinP() { return min_p; }

  // 第一个生成 token 禁止是标点（消除 "！你好"、"，首都" 开头污染）
  void setBanLeadingPunct(bool b) { ban_leading_punct = b; }
  bool getBanLeadingPunct() { return ban_leading_punct; }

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
    if (n == 0) n = 32;
    if (n > HELIX_MAX_GEN_TOKENS) n = HELIX_MAX_GEN_TOKENS;
    max_gen_tokens = n;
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
    if (!mem.init()) return false;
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

#if HELIX_KV_MODE
    kv_lat      = (float*)mem.alloc(HELIX_KV_RANK * sizeof(float));
#endif
#if HELIX_USE_MOE
    moe_router  = (float*)mem.alloc(HELIX_MOE_EXPERTS * sizeof(float));
    moe_h       = (float*)mem.alloc(HELIX_MOE_HIDDEN * sizeof(float));
    moe_acc     = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    moe_pick    = (float*)mem.alloc(HELIX_MOE_TOP_K * sizeof(float));
    moe_idx     = (uint16_t*)mem.alloc(HELIX_MOE_TOP_K * sizeof(uint16_t));
#if HELIX_USE_PFC
    pfc_sum     = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    pfc_mean    = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    pfc_logits  = (float*)mem.alloc(HELIX_MOE_EXPERTS * sizeof(float));
#endif
#endif
#if HELIX_USE_RWKV_CM
    cm_rb       = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    cm_kb       = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    cm_vb       = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
#endif
#if HELIX_USE_ENGRAM
    engram_hist = (uint16_t*)mem.alloc(HELIX_ENGRAM_NGRAM * sizeof(uint16_t));
#endif
#if HELIX_EARLY_EXITS > 0
    exit_logits = (float*)mem.alloc(HELIX_VOCAB * sizeof(float));
#endif
#if HELIX_USE_MEMORY
    mem_q       = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    mem_y       = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    mem_acc     = (float*)mem.alloc(HELIX_D_INNER * sizeof(float));
    mem_scores  = (float*)mem.alloc(
        (HELIX_MEM_SCORES > 0 ? HELIX_MEM_SCORES : 1) * sizeof(float));
    mem_k       = (float*)mem.alloc((HELIX_MEM_DYN > 0 ? HELIX_MEM_DYN : 1) * HELIX_D_INNER * sizeof(float));
    mem_v       = (float*)mem.alloc((HELIX_MEM_DYN > 0 ? HELIX_MEM_DYN : 1) * HELIX_D_INNER * sizeof(float));
#endif
#if HELIX_USE_NEUROMOD
    nd_prev     = (float*)mem.alloc(HELIX_EMBED * sizeof(float));
#endif

    if (!ssm_state || !k_cache || !v_cache || !a_decay || !x_buf ||
        !ln_out || !x_in || !z_buf || !xz_proj || !ssm_xz || !dt_buf ||
        !ssm_y || !attn_down || !attn_q || !attn_kv || !attn_out ||
        !attn_scores || !logits_buf) {
      return false;
    }
    // 附属结构缓冲的空指针检查（结构开启时才分配，OOM 必须显式失败）
#if HELIX_KV_MODE
    if (!kv_lat) return false;
#endif
#if HELIX_USE_MOE
    if (!moe_router || !moe_h || !moe_acc || !moe_pick || !moe_idx) return false;
#if HELIX_USE_PFC
    if (!pfc_sum || !pfc_mean || !pfc_logits) return false;
#endif
#endif
#if HELIX_USE_RWKV_CM
    if (!cm_rb || !cm_kb || !cm_vb) return false;
#endif
#if HELIX_USE_ENGRAM
    if (!engram_hist) return false;
#endif
#if HELIX_EARLY_EXITS > 0
    if (!exit_logits) return false;
#endif
#if HELIX_USE_MEMORY
    if (!mem_q || !mem_y || !mem_acc || !mem_scores || !mem_k || !mem_v) return false;
#endif
#if HELIX_USE_NEUROMOD
    if (!nd_prev) return false;
#endif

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
    gen_hist_len = 0;
#if HELIX_USE_MOE && HELIX_USE_PFC
    memset(pfc_sum, 0, HELIX_D_INNER * sizeof(float));
    pfc_n = 0;
#endif
#if HELIX_USE_ENGRAM
    memset(engram_hist, 0, HELIX_ENGRAM_NGRAM * sizeof(uint16_t));
    engram_len = 0;
#endif
#if HELIX_EARLY_EXITS > 0
    exit_ready = false;
    exit_layer = 0;
#endif
#if HELIX_USE_MEMORY
    memset(mem_k, 0, (HELIX_MEM_DYN > 0 ? HELIX_MEM_DYN : 1) * HELIX_D_INNER * sizeof(float));
    memset(mem_v, 0, (HELIX_MEM_DYN > 0 ? HELIX_MEM_DYN : 1) * HELIX_D_INNER * sizeof(float));
    mem_w = 0;
    mem_n = 0;
#endif
#if HELIX_USE_NEUROMOD
    memset(nd_prev, 0, HELIX_EMBED * sizeof(float));
    nd_has_prev = false;
#endif
  }

  // 早退阈值（<=0 关闭）。PyTorch 的 early_rise 仍跑满全部层，只改变出词 head。
  void setEarlyThreshold(float th) {
#if HELIX_EARLY_EXITS > 0
    early_threshold = th;
#else
    (void)th;
#endif
  }

  // 设置 4 维调质向量 [DA, NE, ACh, 5-HT]。ACh 维会被逐 token 余弦新奇度覆盖，
  // 与 PyTorch NeuromodScale.step 一致；传 nullptr 关闭（恒等）。
  void setNeuromod(const float *m) {
#if HELIX_USE_NEUROMOD
    if (!m) { nd_set = false; return; }
    for (uint32_t k = 0; k < HELIX_N_MOD; k++) nd_mod[k] = m[k];
    nd_set = true;
#else
    (void)m;
#endif
  }
  void clearNeuromod() {
#if HELIX_USE_NEUROMOD
    nd_set = false;
#endif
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

  // 判断 token 是否是"禁止作为回答开头"的标点字符
  static bool isLeadingPunct(uint32_t tok) {
    if (tok < 4 || tok >= HELIX_VOCAB) return false;
    char buf[8]; uint8_t len;
    helix_token_to_utf8(tok, buf, len);
    if (len == 0) return false;
    // 半角标点（1 字节）
    if (len == 1) {
      const char c = buf[0];
      return c==',' || c=='.' || c=='!' || c=='?' || c==':' || c==';' || c=='~' || c=='-';
    }
    // 中文全角标点（UTF-8 三字节）
    if (len == 3) {
      static const char* PUNCT[] = {
        "。", "，", "！", "？", "、", "：", "；", "…", "～", "—",
        "（", "）", "【", "】", "《", "》", "「", "」", "『", "』"
      };
      for (uint32_t i = 0; i < sizeof(PUNCT)/sizeof(PUNCT[0]); i++) {
        if (buf[0]==PUNCT[i][0] && buf[1]==PUNCT[i][1] && buf[2]==PUNCT[i][2]) return true;
      }
    }
    return false;
  }

  // 采样下一个 token（禁开头标点 + 重复惩罚 + 贪心/min-p 采样，温度在此处生效）
  uint32_t sampleToken(float temperature) {
#if HELIX_EARLY_EXITS > 0
    // EarlyRise 命中：直接用早退层 logits 取置信度最高的 token（贪心，不除温度）。
    // 与 decode.early_rise_stream 一致：只 mask PAD/UNK/SOS，EOS 放行。
    if (exit_ready) {
      uint32_t best = HELIX_EOS_TOKEN;
      float best_v = -1e30f;
      for (uint32_t i = 3; i < HELIX_VOCAB; i++) {
        if (exit_logits[i] > best_v) { best_v = exit_logits[i]; best = i; }
      }
      return best;
    }
#endif
    projectToVocab();
    bool greedy = temperature <= 0.0f;   // 温度<=0 走贪心 argmax（对齐电脑端）
    float temp = greedy ? 1.0f : (temperature > 0.01f ? temperature : 0.01f);

    // 1. 屏蔽特殊 token + 禁开头标点 + 重复惩罚 + 温度缩放
    float max_logit = -1e30f;
    bool first_token = (gen_hist_len == 0);
    for (uint32_t i = 0; i < HELIX_VOCAB; i++) {
      if (i < 4) {
        logits_buf[i] = -1e30f;
      } else {
        float v = logits_buf[i];
        // 禁开头标点：第一个生成 token 禁止是标点（消除 "！你好"、"，首都" 污染）
        if (ban_leading_punct && first_token && isLeadingPunct(i)) {
          v = -1e30f;
        } else {
          // 重复惩罚：已生成 token 的 logits 降权（正除/负乘，抑制重复循环）
          if (rep_penalty != 1.0f && gen_hist_len > 0) {
            for (uint16_t h = 0; h < gen_hist_len; h++) {
              if (gen_hist[h] == i) {
                v = (v < 0.0f) ? v * rep_penalty : v / rep_penalty;
                break;
              }
            }
          }
          if (!greedy) v /= temp;
        }
        logits_buf[i] = v;
      }
      if (logits_buf[i] > max_logit) max_logit = logits_buf[i];
    }

    // 贪心：直接返回 logits 最大的 token（无需 softmax）
    if (greedy) {
      uint32_t best = 4;
      float best_v = -1e30f;
      for (uint32_t i = 4; i < HELIX_VOCAB; i++) {
        if (logits_buf[i] > best_v) { best_v = logits_buf[i]; best = i; }
      }
      return best;
    }

    // 2. Stable softmax
    for (uint32_t i = 4; i < HELIX_VOCAB; i++) {
      logits_buf[i] = expf(logits_buf[i] - max_logit);
    }

    // 3. min-p：阈值 = p_max * min_p，mask 低概率尾部（抑制低置信 token 重复）
    if (min_p > 0.0f) {
      float p_max = 0.0f;
      for (uint32_t i = 4; i < HELIX_VOCAB; i++) {
        if (logits_buf[i] > p_max) p_max = logits_buf[i];
      }
      float threshold = p_max * min_p;
      for (uint32_t i = 4; i < HELIX_VOCAB; i++) {
        if (logits_buf[i] < threshold) logits_buf[i] = 0.0f;
      }
    }

    // 4. 归一化并按概率采样
    float psum = 0.0f;
    for (uint32_t i = 4; i < HELIX_VOCAB; i++) psum += logits_buf[i];

    if (psum <= 0.0f) {
      // 全部被 mask（极端情况），回退到 argmax
      uint32_t best = 4; float best_v = -1e30f;
      for (uint32_t i = 4; i < HELIX_VOCAB; i++) {
        if (logits_buf[i] > best_v) { best_v = logits_buf[i]; best = i; }
      }
      return best;
    }

    float r = (float)esp_random() / 4294967295.0f;
    float cum = 0.0f;
    for (uint32_t i = 4; i < HELIX_VOCAB; i++) {
      cum += logits_buf[i] / psum;
      if (r <= cum) return i;
    }
    return HELIX_VOCAB - 1;
  }

  // 主推理接口：输入 UTF-8 文本，自回归生成，输出 UTF-8 文本
  uint16_t infer(const char *input, char *output, uint16_t maxOutputLen) {
    resetState();
#if HELIX_DEBUG
    Serial.println("[dbg] reset");
#endif

    uint32_t seq[HELIX_MAX_SEQ];
    uint16_t seqLen = helix_tokenize_utf8(input, seq, HELIX_MAX_SEQ);
    if (seqLen == 0) return 0;
#if HELIX_DEBUG
    Serial.printf("[dbg] tokenize=%u\n", (unsigned)seqLen);
#endif

    // 喂 SOS 起始 token（对齐训练端 [SOS] + input tokens）
    forwardToken(HELIX_SOS_TOKEN);
    encode(seq, seqLen);
#if HELIX_DEBUG
    Serial.println("[dbg] encode done");
#endif

    uint16_t outIdx = 0;
    uint16_t genCount = 0;

    while (genCount < max_gen_tokens && outIdx < maxOutputLen - 4) {
      uint32_t tok = sampleToken(stepTemperature(genCount));
#if HELIX_DEBUG
      Serial.printf("[dbg] gen%u tok=%u\n", (unsigned)genCount, (unsigned)tok);
#endif

      if (tok == HELIX_EOS_TOKEN || tok == HELIX_PAD_TOKEN) break;
      if (tok < 4) continue;   // 防御：跳过特殊 token（sampleToken 已屏蔽）

      // 记录历史，供重复惩罚使用
      if (gen_hist_len < HELIX_MAX_GEN_TOKENS) {
        gen_hist[gen_hist_len++] = tok;
      }

      char charBuf[4];
      uint8_t charLen;
      helix_token_to_utf8(tok, charBuf, charLen);
      for (uint8_t j = 0; j < charLen && outIdx < maxOutputLen - 1; j++) {
        output[outIdx++] = charBuf[j];
      }

      forwardToken(tok);   // 把生成的 token 喂回，更新状态
      genCount++;
    }
#if HELIX_DEBUG
    Serial.printf("[dbg] done outIdx=%u gen=%u\n", (unsigned)outIdx, (unsigned)genCount);
#endif

    output[outIdx] = '\0';
    return outIdx;
  }
};

#endif // HELIX_INFERENCE_H
