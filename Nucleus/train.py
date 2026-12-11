"""Nucleus 统一训练入口：支持 linear_attn / rwkv / mamba / helix 四种骨干。

Helix 是主骨干，可选省算力开关：--engram --hadamard --shared-layers --qat
--kv-heads --mla --moe --route-gate --frozen-state --early-rise --silent-dash
以及蒸馏 --teacher。详见 ARCHITECTURE.md。

运行（在项目根 g:\\Cloumi 下）：
    python Nucleus/train.py --backbone helix --data dataset/train_mixed.csv
    python Nucleus/train.py --epochs 300 --lr 3e-4
"""
import os
import sys
import json
import csv
import time
import math
import argparse
import contextlib
import hashlib
import pickle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nucleus.text import backend as B
from nucleus.text.model import LinearAttentionLM
from nucleus.text.rwkv import RWKVLM
from nucleus.text.mamba import MambaLM
from nucleus.text.helix import HelixLM, EngramDraft
from nucleus.text.decode import silent_dash, early_rise_decode

# 复用现有中文词表（Nucleus 内置，框架自研 tokenizer 后替换此处）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from nucleus.text.vocab import ChineseVocab, ByteVocab, BPEVocab, build_vocab_from_data

SOS = ChineseVocab.SOS_TOKEN
EOS = ChineseVocab.EOS_TOKEN
PAD = ChineseVocab.PAD_TOKEN


def _parse_int_list(s):
    """解析逗号分隔的整数列表（如 "1,2" -> [1, 2]），空串返回 None。"""
    if not s:
        return None
    return [int(x) for x in s.split(",") if x.strip()]


def load_vocab_file(path):
    """从 .vocab.json 加载词表（微调 --init 时复用 checkpoint 词表）。"""
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("type") == "byte":
        return ByteVocab.from_vocab_file(path)
    if meta.get("type") == "bpe":
        return BPEVocab.from_vocab_file(path)
    return ChineseVocab.from_vocab_file(path)


def load_data(path):
    data = []
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                # 纯文本预训练允许 input 为空：只要 output 非空即收
                if o.get("output"):
                    data.append({"input": o.get("input", ""), "output": o["output"]})
    elif path.endswith(".csv"):
        with open(path, encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                if inp and out:
                    data.append({"input": inp, "output": out})
    else:
        raise ValueError(f"不支持的数据格式: {path}")
    return data


def encode_samples(data, vocab, vocab_size, max_seq):
    samples = []
    for item in data:
        inp = [t for t in vocab.encode(item["input"]) if 0 < t < vocab_size]
        out = [t for t in vocab.encode(item["output"]) if 0 < t < vocab_size]
        # 纯文本预训练允许 input 为空：input_len=1，loss 覆盖整个序列（全文 next-token）
        if not out:
            continue
        full = [SOS] + inp + out + [EOS]
        input_len = 1 + len(inp)          # 回答起始位置
        # 输入本身已填满序列（output 会被完全截断）→ loss mask 为空，直接丢弃死样本
        if input_len >= max_seq:
            continue
        # 截断时保留最后一格给 EOS：否则长样本的停止信号被切掉，模型学不会"何时停"
        if len(full) > max_seq:
            full = full[:max_seq - 1] + [EOS]
        if len(full) < 4:
            continue
        samples.append((full, input_len))
    return samples


def collate(raw, max_len, pad):
    seqs, masks = [], []
    for full, input_len in raw:
        seqs.append(full + [pad] * (max_len - len(full)))
        m = [0] * max_len
        # 只在回答部分（out[0] .. EOS）计算 loss：
        # logits[i] 预测 full[i+1]，loss 在 m[i+1]=1 处计算，故 mask 应覆盖
        # i ∈ [input_len, len(full)-1]（即 out 第一个字符到 EOS）
        for i in range(input_len, len(full)):
            if i < max_len:
                m[i] = 1
        masks.append(m)
    return (B.torch.tensor(seqs, dtype=B.torch.long),
            B.torch.tensor(masks, dtype=B.torch.bool))


def collate_dynamic(raw):
    """按 batch 内最大长度动态 padding（而非全局 max_seq），大幅省内存。

    与 collate 语义一致（loss 只算回答段 out[0..EOS]），但每个 batch 单独按
    自身最长样本 padding，短样本不再浪费到全局 max_seq 的长度。
    """
    max_len = max(len(full) for full, _ in raw)
    seqs, masks = [], []
    for full, input_len in raw:
        L = len(full)
        seqs.append(full + [PAD] * (max_len - L))
        m = [0] * max_len
        for i in range(input_len, L):
            m[i] = 1
        masks.append(m)
    return (B.torch.tensor(seqs, dtype=B.torch.long),
            B.torch.tensor(masks, dtype=B.torch.bool))


def encode_samples_cached(args, data, vocab, vocab_size, max_seq):
    """encode_samples 的磁盘缓存版：跳过重复运行时的 O(N) 字符级编码。"""
    if not args.encoded_cache:
        return encode_samples(data, vocab, vocab_size, max_seq)
    os.makedirs(args.encoded_cache, exist_ok=True)
    # 词表指纹：不同词表（字符集/顺序/merges）编码结果不同，必须纳入 cache key
    if hasattr(vocab, "fingerprint"):
        vocab_fp = vocab.fingerprint()
    elif hasattr(vocab, "char2idx"):
        vocab_fp = repr(sorted(vocab.char2idx.items()))
    else:
        vocab_fp = f"byte{getattr(vocab, 'vocab_size', '?')}"
    key = hashlib.md5(
        f"{args.data}|{vocab_fp}|{max_seq}|{args.limit}".encode("utf-8")
    ).hexdigest()[:16]
    cache_path = os.path.join(args.encoded_cache, f"encoded_{key}.pkl")
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            samples = pickle.load(f)
        print(f"[编码] 命中缓存 {os.path.basename(cache_path)}（{len(samples)} 条）")
        return samples
    samples = encode_samples(data, vocab, vocab_size, max_seq)
    with open(cache_path, "wb") as f:
        pickle.dump(samples, f)
    print(f"[编码] 已写缓存 {os.path.basename(cache_path)}")
    return samples


# 禁止作为回答开头的标点字符（避免 "！你好"、"，首都" 这类开头污染）
_PUNCT_CHARS = "。，！？、：；…～—（）【】《》「」『』…——\u201c\u201d\u2018\u2019"


def _punct_ids(vocab):
    """返回词表中标点字符的 token id 集合，用于禁止开头标点。"""
    ids = set()
    for c in _PUNCT_CHARS:
        i = vocab.char2idx.get(c)
        if i is not None:
            ids.add(i)
    return ids


def _sample_min_p(l, temperature, min_p):
    """min-p 采样：阈值随模型置信度缩放，抑制低概率尾部 token 导致的重复/乱码。"""
    probs = B.F.softmax(l / temperature, dim=-1)
    if min_p and min_p > 0:
        threshold = probs.max() * min_p
        probs = probs.masked_fill(probs < threshold, 0.0)
        probs = probs / probs.sum()
    return int(B.torch.multinomial(probs, 1).item())


@B.torch.no_grad()
def generate(model, vocab, vocab_size, text, device, max_gen=24, temperature=0.6,
             rep_penalty=1.5, min_p=0.05, ban_leading_punct=True):
    model.eval()
    toks = [t for t in vocab.encode(text) if 0 < t < vocab_size]
    x = B.torch.tensor([[SOS] + toks], dtype=B.torch.long, device=device)
    punct_ids = _punct_ids(vocab) if ban_leading_punct else set()
    gen = []
    for _ in range(max_gen):
        if x.size(1) > model.max_seq - 1:
            x = x[:, -(model.max_seq - 1):]
        logits = model(x)[0, -1]
        logits[PAD] = -float("inf")
        # 第一个生成 token 禁止是标点（消除 "！你好"、"，首都" 这类开头污染）
        if len(gen) == 0 and punct_ids:
            for t in punct_ids:
                logits[t] = -float("inf")
        # 重复惩罚：已生成 token 的 logits 降权，抑制贪心解码的重复循环
        if rep_penalty and rep_penalty != 1.0:
            for t in set(gen):
                if logits[t] < 0:
                    logits[t] *= rep_penalty
                else:
                    logits[t] /= rep_penalty
        if temperature <= 0:
            tok = int(logits.argmax().item())
        else:
            tok = _sample_min_p(logits, temperature, min_p)
        if tok == EOS:
            break
        if tok < 4:
            continue
        gen.append(tok)
        x = B.torch.cat([x, B.torch.tensor([[tok]], device=device)], dim=1)
    return vocab.decode(gen)


@B.torch.no_grad()
def generate_incremental(model, vocab, vocab_size, text, device, max_gen=24, temperature=0.6,
                         rep_penalty=1.5, min_p=0.05, ban_leading_punct=True, return_debug=False):
    """增量解码：复用 SSM 状态与窗口 KV，把生成从 O(N²) 降到 O(N)。

    采样逻辑与 generate 完全一致，输出应当一致（数值上逐 token 对齐）。
    相比 generate 不再每步重跑整段序列，长输出（代码生成）显著更快。
    """
    model.eval()
    toks = [t for t in vocab.encode(text) if 0 < t < vocab_size]
    caches = model.create_cache(batch=1, device=device)
    punct_ids = _punct_ids(vocab) if ban_leading_punct else set()
    # 预填充：逐 token 喂入 [SOS] + input，建立增量状态，最后一步的 logits 预测首个生成 token
    logits = None
    for t in [SOS] + toks:
        logits = model.step(B.torch.tensor([t], dtype=B.torch.long, device=device), caches)

    gen = []
    steps = []
    for _ in range(max_gen):
        l = logits[0].clone()
        l[PAD] = -float("inf")
        # 第一个生成 token 禁止是标点（消除 "！你好"、"，首都" 这类开头污染）
        if len(gen) == 0 and punct_ids:
            for t in punct_ids:
                l[t] = -float("inf")
        # 重复惩罚：已生成 token 的 logits 降权，抑制贪心解码的重复循环
        if rep_penalty and rep_penalty != 1.0:
            for t in set(gen):
                if l[t] < 0:
                    l[t] *= rep_penalty
                else:
                    l[t] /= rep_penalty
        if temperature <= 0:
            tok = int(l.argmax().item())
            mode = "greedy"
            probs = B.F.softmax(l, dim=-1)
            threshold = None
        else:
            probs = B.F.softmax(l / temperature, dim=-1)
            threshold = float(probs.max()) * min_p if min_p else None
            tok = _sample_min_p(l, temperature, min_p)
            mode = "min_p"
        if return_debug:
            topk = B.torch.topk(probs, min(5, probs.size(0)))
            steps.append({
                "pos": len(gen),
                "tok": int(tok),
                "char": vocab.decode([int(tok)]),
                "mode": mode,
                "prob": round(float(probs[int(tok)]), 4),
                "threshold": round(threshold, 4) if threshold is not None else None,
                "top5": [(vocab.decode([int(i)]), round(float(p), 4))
                         for i, p in zip(topk.indices.tolist(), topk.values.tolist())],
            })
        if tok == EOS:
            break
        if tok < 4:
            continue
        gen.append(tok)
        logits = model.step(B.torch.tensor([tok], dtype=B.torch.long, device=device), caches)
    if return_debug:
        return vocab.decode(gen), steps
    return vocab.decode(gen)


def save_checkpoint(args, vocab, vocab_size, state_dict):
    """保存 checkpoint 到 --save 路径（完整超参 + 词表）。"""
    if not args.save:
        return
    save_dir = os.path.dirname(args.save) or "."
    os.makedirs(save_dir, exist_ok=True)
    ckpt = {
        "backbone": args.backbone,
        "embed": args.embed,
        "layers": args.layers,
        "max_seq": args.max_seq,
        "vocab_size": vocab_size,
        "state_dict": state_dict,
    }
    if args.backbone == "helix":
        ckpt.update({
            "d_state": args.d_state,
            "n_scales": args.n_scales,
            "window": args.window,
            "n_heads": args.n_heads,
            "expand": args.expand,
            "qkv_rank": args.qkv_rank or max(int(args.expand * args.embed) // 2, 1),
            "use_engram": args.engram,
            "use_hadamard": args.hadamard,
            "shared_layers": args.shared_layers,
            "kv_heads": args.kv_heads or None,
            "use_mla": args.mla,
            "kv_rank": args.kv_rank,
            "use_moe": args.moe,
            "n_experts": args.n_experts,
            "moe_top_k": args.moe_top_k,
            "moe_ffn_mult": args.moe_ffn_mult,
            "use_route_gate": args.route_gate,
            "frozen_state": args.frozen_state,
            "state_bits": args.state_bits,
            "early_exit_layers": args.early_exit_layers,
            "use_rope": not args.no_rope,
            "rope_theta": args.rope_theta,
            "fuse_window": args.fuse_window,
            "use_rwkv_cm": args.rwkv_cm,
            "use_memory": args.mem_slots,
            "n_mem_static": args.mem_static,
            "n_mem_dyn": args.mem_dyn,
            "mem_stride": args.mem_stride,
            "n_mem_heads": args.mem_heads,
        })
    B.torch.save(ckpt, args.save)
    vocab.save_vocab(args.save + ".vocab.json")


def main():
    # 行缓冲：后台重定向日志时也能实时看到进度（否则块缓冲会延迟数分钟）
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    default_data = os.path.join(PROJECT_ROOT, "dataset", "conversations_zh.jsonl")

    p = argparse.ArgumentParser(description="Nucleus 统一训练入口（linear_attn/rwkv/mamba/helix）")
    p.add_argument("--data", default=default_data)
    p.add_argument("--init", default="", help="从已有 checkpoint 初始化权重（微调），并复用其词表与超参")
    p.add_argument("--vocab-file", default="", help="词表 JSON 路径（默认取 --init 的 .vocab.json）")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--max-seq", type=int, default=0, help="序列长度（0=微调时取 checkpoint 值，否则 32）")
    p.add_argument("--embed", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ffn", type=int, default=256)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--vocab", type=int, default=1024)
    p.add_argument("--byte-vocab", action="store_true",
                   help="使用字节级词表 ByteVocab（260 token，代码模型推荐，ASCII 覆盖完整）")
    p.add_argument("--backbone", default="linear_attn",
                   choices=["linear_attn", "rwkv", "mamba", "helix"])
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="仅用前 N 条样本（0=全部，用于诊断）")
    p.add_argument("--encoded-cache", default="", help="编码结果磁盘缓存目录（空=不缓存，跳过重复编码）")
    p.add_argument("--save", default="", help="保存最佳模型的路径（.pt）")
    p.add_argument("--val-split", type=float, default=0.1, help="验证集比例（0=不划分）")
    p.add_argument("--patience", type=int, default=20, help="早停：val loss 连续 N 轮不降则停（0=不早停）")
    p.add_argument("--engram", action="store_true", help="启用 Engram 哈希 n-gram 查表记忆")
    p.add_argument("--engram-slots", type=int, default=1024, help="Engram 哈希表 slot 数")
    p.add_argument("--hadamard", action="store_true", help="用 Hadamard 通道混合替代 in_proj/out_proj（仅 embed 为 2 的幂时生效）")
    p.add_argument("--qat", action="store_true", help="训练即量化（QAT），对权重做低比特伪量化")
    p.add_argument("--qat-bits", type=int, default=8, help="QAT 量化比特数")
    p.add_argument("--shared-layers", action="store_true", help="跨层权重共享（ALBERT 式，参数降为 1/layers）")
    p.add_argument("--d-state", type=int, default=16, help="Helix SSM 状态维度 d_state")
    p.add_argument("--n-scales", type=int, default=2, help="Helix SSM 时间尺度数 n_scales")
    p.add_argument("--window", type=int, default=16, help="Helix 窗口注意力窗口大小")
    p.add_argument("--n-heads", type=int, default=4, help="Helix 窗口注意力头数")
    p.add_argument("--expand", type=int, default=1, help="Helix 内部维度放大倍数（d_inner=expand*embed）")
    p.add_argument("--qkv-rank", type=int, default=0, help="Helix 低秩 Q 投影 rank（0=自动 d_inner//2）")
    p.add_argument("--fused", action="store_true", help="Helix SSM 使用融合算子（串行递归，省内存但训练慢）")
    p.add_argument("--kv-heads", type=int, default=0, help="Helix GQA：KV head 数（0=等于 n-heads，即 MHA）")
    p.add_argument("--mla", action="store_true", help="Helix MLA：K/V 走低秩 latent 压缩（多头潜在注意力）")
    p.add_argument("--kv-rank", type=int, default=0, help="Helix MLA 低秩 latent 维度（0=自动 kv_heads*head_dim//2）")
    p.add_argument("--moe", action="store_true", help="Helix MoE：通道混合用稀疏专家（混合专家）")
    p.add_argument("--n-experts", type=int, default=8, help="Helix MoE 专家数")
    p.add_argument("--moe-top-k", type=int, default=2, help="Helix MoE 每 token 激活专家数")
    p.add_argument("--moe-ffn-mult", type=int, default=4, help="Helix MoE 专家 FFN 隐层倍数")
    p.add_argument("--route-gate", action="store_true", help="Helix RouteGate（MoD）：token 级门控，低信息 token 衰减全局通路")
    p.add_argument("--rwkv-cm", action="store_true", help="Helix 借鉴 RWKV 的 squared-ReLU 门控 channel-mixing（补足通道混合非线性）")
    p.add_argument("--mem-slots", action="store_true", help="Helix 显式记忆槽（B 方案）：静态可学习槽 + 动态写入槽召回")
    p.add_argument("--mem-static", type=int, default=64, help="静态可学习记忆槽数（B1）")
    p.add_argument("--mem-dyn", type=int, default=64, help="动态写入记忆槽数（B2）")
    p.add_argument("--mem-stride", type=int, default=8, help="动态记忆槽采样步长（每 stride 个 token 写入一次）")
    p.add_argument("--mem-heads", type=int, default=4, help="记忆槽注意力头数（需整除 d_inner）")
    p.add_argument("--frozen-state", action="store_true", help="Helix FrozenState：SSM 递推状态低比特量化（省 MCU 状态访存）")
    p.add_argument("--state-bits", type=int, default=8, help="FrozenState 状态量化比特数")
    p.add_argument("--early-rise", action="store_true", help="Helix EarlyRise：自适应层深（中间层早退头）")
    p.add_argument("--early-exit-layers", default="", help="EarlyRise 早退层（逗号分隔，如 1,2；空=自动取中间层）")
    p.add_argument("--early-exit-threshold", type=float, default=0.9, help="EarlyRise 早退置信度阈值（softmax max）")
    p.add_argument("--silent-dash", action="store_true", help="SilentDash：投机采样解码（EngramDraft 草稿 + 主模型验证）")
    p.add_argument("--silent-dash-gamma", type=int, default=4, help="SilentDash 每轮草稿 propose 的 token 数")
    p.add_argument("--engram-draft-slots", type=int, default=2048, help="SilentDash 草稿 EngramDraft 的 slot 数")
    p.add_argument("--teacher", default="", help="蒸馏：Teacher 模型 checkpoint 路径（.pt）")
    p.add_argument("--kd-alpha", type=float, default=0.5, help="蒸馏损失权重：loss = alpha*CE + (1-alpha)*KD")
    p.add_argument("--kd-temp", type=float, default=4.0, help="蒸馏温度 T")
    p.add_argument("--grad-accum", type=int, default=1, help="梯度累积步数（>1 增大有效 batch 而不增显存）")
    p.add_argument("--amp", action="store_true", help="bf16 混合精度训练（ROCm RDNA3 原生支持；SSM 在 bf16 下走分块 scan）")
    p.add_argument("--grad-checkpoint", action="store_true", help="activation checkpointing：训练时重算每块前向省显存")
    p.add_argument("--ssm-ckpt", action="store_true", help="SSM 层 recomputation：训练时不存 [B,T,D,N] 中间态、backward 重算（省显存大头，Mamba 式）")
    p.add_argument("--no-rope", action="store_true", help="禁用窗口注意力 RoPE 旋转位置编码（默认启用）")
    p.add_argument("--rope-theta", type=float, default=10000.0, help="RoPE 旋转频率基数 theta")
    p.add_argument("--fuse-window", action="store_true", help="窗口注意力走 HIP 融合算子（不物化 band，需 ROCm 编译）")
    args = p.parse_args()

    # EarlyRise：解析早退层；开启但未显式指定时取中间层
    args.early_exit_layers = _parse_int_list(args.early_exit_layers) or (
        [max(1, args.layers // 2)] if args.early_rise else []
    )

    # 微调：从已有 checkpoint 初始化，复用其词表与超参（覆盖命令行缺省值）
    init_ckpt = None
    if args.init:
        init_ckpt = B.torch.load(args.init, map_location="cpu")
        args.backbone = init_ckpt.get("backbone", args.backbone)
        args.embed = init_ckpt.get("embed", args.embed)
        args.layers = init_ckpt.get("layers", args.layers)
        args.max_seq = init_ckpt.get("max_seq", args.max_seq) if args.max_seq <= 0 else args.max_seq
        for key, attr in [
            ("d_state", "d_state"), ("n_scales", "n_scales"), ("window", "window"),
            ("n_heads", "n_heads"), ("expand", "expand"), ("qkv_rank", "qkv_rank"),
            ("use_engram", "engram"), ("use_hadamard", "hadamard"),
            ("shared_layers", "shared_layers"), ("kv_heads", "kv_heads"),
            ("use_mla", "mla"), ("kv_rank", "kv_rank"),
            ("use_moe", "moe"), ("n_experts", "n_experts"),
            ("moe_top_k", "moe_top_k"), ("moe_ffn_mult", "moe_ffn_mult"),
            ("use_route_gate", "route_gate"),
            ("frozen_state", "frozen_state"), ("state_bits", "state_bits"),
            ("use_rwkv_cm", "rwkv_cm"),
            ("use_memory", "mem_slots"), ("n_mem_static", "mem_static"),
            ("n_mem_dyn", "mem_dyn"), ("mem_stride", "mem_stride"),
            ("n_mem_heads", "mem_heads"),
        ]:
            if key in init_ckpt:
                setattr(args, attr, init_ckpt[key])
        if init_ckpt.get("early_exit_layers"):
            args.early_exit_layers = init_ckpt["early_exit_layers"]
        print(f"[微调] 初始化自 {args.init}（backbone={args.backbone} "
              f"embed={args.embed} layers={args.layers} max_seq={args.max_seq}）")

    if args.max_seq <= 0:
        args.max_seq = 32

    device = B.select_device(prefer_gpu=not args.cpu)
    print("=" * 60)
    print("Nucleus 训练（骨干=" + args.backbone + "）")
    print(f"设备={device}  后端={B.backend_name}")
    print("=" * 60)

    data = load_data(args.data)
    if args.limit > 0:
        data = data[:args.limit]
    print(f"[数据] {len(data)} 条")

    if init_ckpt is not None:
        vocab_path = args.vocab_file or (args.init + ".vocab.json")
        vocab = load_vocab_file(vocab_path)
        vocab_size = vocab.vocab_size
        print(f"[词表] 复用 checkpoint 词表 {vocab_size}（{vocab_path}）")
    elif args.vocab_file:
        vocab = load_vocab_file(args.vocab_file)
        vocab_size = vocab.vocab_size
        print(f"[词表] 从 --vocab-file 加载 {vocab_size}（{args.vocab_file}）")
    else:
        vocab = ByteVocab() if args.byte_vocab else build_vocab_from_data(args.data, max_vocab=args.vocab)
        vocab_size = vocab.vocab_size
        print(f"[词表] vocab_size={vocab_size}" + ("  (byte)" if args.byte_vocab else ""))

    samples = encode_samples_cached(args, data, vocab, vocab_size, args.max_seq)
    print(f"[编码] 有效样本 {len(samples)}")
    n = len(samples)

    # train/val 划分：在样本列表上划分，避免一次性物化全量 padded 张量
    n_val = int(n * args.val_split) if 0 < args.val_split < 1 else 0
    if n_val > 0:
        split_perm = B.torch.randperm(n).tolist()
        train_samples = [samples[i] for i in split_perm[n_val:]]
        val_samples = [samples[i] for i in split_perm[:n_val]]
    else:
        train_samples = samples
        val_samples = []
    n_train = len(train_samples)
    print(f"[划分] train={n_train} 条  val={n_val} 条")

    # DataLoader + 动态 padding：batch 内按最长样本 pad，省内存；num_workers=0 免 pickle
    loader_kwargs = dict(batch_size=args.batch, collate_fn=collate_dynamic, num_workers=0)
    train_loader = B.torch.utils.data.DataLoader(train_samples, shuffle=True, **loader_kwargs)
    val_loader = (B.torch.utils.data.DataLoader(val_samples, shuffle=False, **loader_kwargs)
                  if val_samples else None)

    if args.backbone == "rwkv":
        model = RWKVLM(vocab_size, args.embed, args.layers,
                       args.max_seq, args.dropout).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[模型] RWKV 参数量 {n_params:,}  embed={args.embed} layers={args.layers}")
    elif args.backbone == "mamba":
        model = MambaLM(vocab_size, args.embed, args.layers,
                        args.max_seq, args.dropout).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[模型] Mamba 参数量 {n_params:,}  embed={args.embed} layers={args.layers}")
    elif args.backbone == "helix":
        model = HelixLM(vocab_size, args.embed, args.layers,
                        args.max_seq, args.dropout,
                        d_state=args.d_state, n_scales=args.n_scales,
                        window=args.window, n_heads=args.n_heads, expand=args.expand,
                        qkv_rank=(args.qkv_rank or None),
                        use_engram=args.engram, engram_slots=args.engram_slots,
                        use_hadamard=args.hadamard,
                        use_fused=args.fused,
                        shared_layers=args.shared_layers,
                        kv_heads=(args.kv_heads or None),
                        use_mla=args.mla, kv_rank=args.kv_rank,
                        use_moe=args.moe, n_experts=args.n_experts,
                        moe_top_k=args.moe_top_k, moe_ffn_mult=args.moe_ffn_mult,
                        use_route_gate=args.route_gate,
                        frozen_state=args.frozen_state, state_bits=args.state_bits,
                        early_exit_layers=args.early_exit_layers,
                        grad_checkpoint=args.grad_checkpoint,
                        use_ckpt=args.ssm_ckpt,
                        use_rope=(not args.no_rope),
                        rope_theta=args.rope_theta,
                        fuse_window=args.fuse_window,
                        use_rwkv_cm=args.rwkv_cm,
                        use_memory=args.mem_slots,
                        n_mem_static=args.mem_static, n_mem_dyn=args.mem_dyn,
                        mem_stride=args.mem_stride, n_mem_heads=args.mem_heads).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        flags = []
        if args.engram:
            flags.append(f"engram({args.engram_slots})")
        if args.hadamard:
            flags.append("hadamard")
        if args.shared_layers:
            flags.append("shared")
        if args.fused:
            flags.append("fused")
        if args.ssm_ckpt:
            flags.append("ssm_ckpt")
        if args.no_rope:
            flags.append("no_rope")
        if args.fuse_window:
            flags.append("fuse_window")
        if args.kv_heads:
            flags.append(f"gqa(kv{args.kv_heads})")
        if args.mla:
            flags.append(f"mla(r{args.kv_rank or 'auto'})")
        if args.moe:
            flags.append(f"moe(e{args.n_experts},k{args.moe_top_k})")
        if args.route_gate:
            flags.append("route_gate")
        if args.frozen_state:
            flags.append(f"frozen_state({args.state_bits}b)")
        if args.early_rise:
            flags.append(f"early_rise({','.join(map(str, args.early_exit_layers))})")
        if args.mem_slots:
            flags.append(f"mem(s{args.mem_static},d{args.mem_dyn},str{args.mem_stride})")
        if args.qat:
            flags.append(f"qat{args.qat_bits}")
        tag = (" " + " ".join(flags)) if flags else ""
        print(f"[模型] Helix 参数量 {n_params:,}  embed={args.embed} layers={args.layers}{tag}")
    else:
        model = LinearAttentionLM(
            vocab_size, args.embed, args.heads, args.ffn,
            args.layers, args.max_seq, args.dropout,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[模型] LinearAttn 参数量 {n_params:,}  embed={args.embed} "
              f"heads={args.heads} ffn={args.ffn} layers={args.layers}")

    if init_ckpt is not None:
        missing, unexpected = model.load_state_dict(init_ckpt["state_dict"], strict=False)
        print(f"[微调] 已加载初始化权重（missing={len(missing)} unexpected={len(unexpected)}）")

    if args.qat:
        model = B.enable_qat(model, nbits=args.qat_bits)
        print(f"[QAT] 训练即量化已启用：对 Linear/Embedding 权重做 {args.qat_bits}bit 伪量化（STE）")

    # 多卡 DataParallel：训练前向/评估自动数据并行；推理采样用 model.module（见下方 infer_model）
    use_dp = (device.type == "cuda" and B.torch.cuda.device_count() > 1
              and not args.cpu and not args.qat)
    if use_dp:
        model = B.nn.DataParallel(model)
        print(f"[多卡] DataParallel：{B.torch.cuda.device_count()} 卡并行")

    # SilentDash：投机采样草稿（EngramDraft 纯查表，零 matmul）
    draft = None
    if args.silent_dash and args.backbone == "helix":
        draft = EngramDraft(vocab_size, n_slots=args.engram_draft_slots).to(device)
        draft.eval()
        print(f"[SilentDash] 草稿 EngramDraft 已构建（slots={args.engram_draft_slots}，gamma={args.silent_dash_gamma}）")

    # 蒸馏：加载 Teacher（eval + 冻结），Student 用 soft KD + hard CE 联合训练
    teacher = None
    if args.teacher:
        tckpt = B.torch.load(args.teacher, map_location=device)
        t_backbone = tckpt.get("backbone", args.backbone)
        t_vocab = tckpt.get("vocab_size", vocab_size)
        t_embed = tckpt.get("embed", args.embed)
        t_layers = tckpt.get("layers", args.layers)
        t_max_seq = tckpt.get("max_seq", args.max_seq)
        if t_backbone == "helix":
            teacher = HelixLM(t_vocab, t_embed, t_layers, t_max_seq, 0.0,
                              d_state=tckpt.get("d_state", 16),
                              n_scales=tckpt.get("n_scales", 2),
                              window=tckpt.get("window", 16),
                              n_heads=tckpt.get("n_heads", 4),
                              expand=tckpt.get("expand", 1),
                              qkv_rank=(tckpt.get("qkv_rank") or None),
                              use_engram=tckpt.get("use_engram", False),
                              use_hadamard=tckpt.get("use_hadamard", False),
                              shared_layers=tckpt.get("shared_layers", False),
                              kv_heads=tckpt.get("kv_heads"),
                              use_mla=tckpt.get("use_mla", False),
                              kv_rank=tckpt.get("kv_rank", 0),
                              use_moe=tckpt.get("use_moe", False),
                              n_experts=tckpt.get("n_experts", 8),
                              moe_top_k=tckpt.get("moe_top_k", 2),
                              moe_ffn_mult=tckpt.get("moe_ffn_mult", 4),
                              use_route_gate=tckpt.get("use_route_gate", False),
                              frozen_state=tckpt.get("frozen_state", False),
                              state_bits=tckpt.get("state_bits", 8),
                              early_exit_layers=tckpt.get("early_exit_layers", []),
                              use_rope=tckpt.get("use_rope", False),
                              rope_theta=tckpt.get("rope_theta", 10000.0),
                              use_rwkv_cm=tckpt.get("use_rwkv_cm", False),
                              use_memory=tckpt.get("use_memory", False),
                              n_mem_static=tckpt.get("n_mem_static", 64),
                              n_mem_dyn=tckpt.get("n_mem_dyn", 64),
                              mem_stride=tckpt.get("mem_stride", 8),
                              n_mem_heads=tckpt.get("n_mem_heads", 4)).to(device)
        elif t_backbone == "rwkv":
            teacher = RWKVLM(t_vocab, t_embed, t_layers, t_max_seq, 0.0).to(device)
        elif t_backbone == "mamba":
            teacher = MambaLM(t_vocab, t_embed, t_layers, t_max_seq, 0.0).to(device)
        else:
            teacher = LinearAttentionLM(t_vocab, t_embed, args.heads, args.ffn,
                                        t_layers, t_max_seq, 0.0).to(device)
        teacher.load_state_dict(tckpt["state_dict"], strict=False)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        t_params = sum(p.numel() for p in teacher.parameters())
        print(f"[蒸馏] Teacher 已加载：{args.teacher}（backbone={t_backbone}，{t_params:,} 参数）")
        print(f"[蒸馏] KD 权重 alpha={args.kd_alpha} 温度 T={args.kd_temp}")

    opt = B.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3, betas=(0.9, 0.98))
    loss_fn = B.nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.05)

    # 学习率调度：5% warmup + cosine 衰减，帮助稳定收敛
    steps_per_epoch = (n_train + args.batch - 1) // args.batch
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = total_steps // 20

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = B.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    t0 = time.time()
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0

    @B.torch.no_grad()
    def evaluate():
        model.eval()
        total, cnt = 0.0, 0
        for xb, mb in val_loader:
            xb, mb = xb.to(device), mb.to(device)
            bx, by, bm = xb[:, :-1], xb[:, 1:], mb[:, 1:]
            logits = model(bx)
            flat_logits = logits.reshape(-1, vocab_size)
            flat_targets = by.reshape(-1)
            flat_mask = bm.reshape(-1)
            if flat_mask.sum() == 0:
                continue
            loss = loss_fn(flat_logits[flat_mask], flat_targets[flat_mask])
            total += loss.item() * flat_mask.sum().item()
            cnt += flat_mask.sum().item()
        model.train()
        return total / max(cnt, 1)

    # AMP：bf16 混合精度（ROCm RDNA3 原生支持；不用 fp16 是因为 SSM 里 exp 会溢出）
    amp_ctx = (B.torch.autocast(device_type=device.type, dtype=B.torch.bfloat16)
               if args.amp else contextlib.nullcontext())

    for epoch in range(args.epochs):
        model.train()
        total, cnt = 0.0, 0
        opt.zero_grad(set_to_none=True)
        accum = 0
        for bi, (xb, mb) in enumerate(train_loader):
            xb, mb = xb.to(device), mb.to(device)
            bx, by, bm = xb[:, :-1], xb[:, 1:], mb[:, 1:]
            with amp_ctx:
                if args.early_rise:
                    logits, exits = model.forward_with_exits(bx)
                else:
                    logits = model(bx)
                    exits = []
                flat_logits = logits.reshape(-1, vocab_size)
                flat_targets = by.reshape(-1)
                flat_mask = bm.reshape(-1)
                if flat_mask.sum() == 0:
                    continue
                loss = loss_fn(flat_logits[flat_mask], flat_targets[flat_mask])
                # EarlyRise：早退头用同一 ground-truth 训练（branchyNet 式多出口）
                if exits:
                    aux = sum(loss_fn(e.reshape(-1, vocab_size)[flat_mask], flat_targets[flat_mask])
                              for e in exits)
                    loss = loss + (0.5 / len(exits)) * aux
            # 蒸馏：teacher 走 fp32（软标签稳定），student 用 soft KD + hard CE
            if teacher is not None:
                with B.torch.no_grad():
                    t_flat = teacher(bx).reshape(-1, vocab_size)[flat_mask]
                T = args.kd_temp
                s_log = B.F.log_softmax(flat_logits[flat_mask] / T, dim=-1)
                t_soft = B.F.softmax(t_flat / T, dim=-1)
                kd = B.F.kl_div(s_log, t_soft, reduction="batchmean") * (T * T)
                loss = args.kd_alpha * loss + (1.0 - args.kd_alpha) * kd
            report = loss.item() * flat_mask.sum().item()
            (loss / args.grad_accum).backward()
            accum += 1
            # 梯度累积：每 grad_accum 个 micro-batch（或最后一个 batch）才 step
            if accum % args.grad_accum == 0 or bi == steps_per_epoch - 1:
                B.torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
            total += report
            cnt += flat_mask.sum().item()

        avg_train = total / max(cnt, 1)
        # best 按 val loss 选（无验证集时退化为 train loss）
        val_loss = evaluate() if n_val > 0 else avg_train
        score = val_loss
        if score < best_val - 1e-3:
            best_val = score
            src = model.module.state_dict() if isinstance(model, B.nn.DataParallel) else model.state_dict()
            best_state = {k: v.detach().cpu().clone() for k, v in src.items()}
            best_epoch = epoch + 1
            bad_epochs = 0
            # 立即落盘最佳权重，避免早停/中断时丢失
            save_checkpoint(args, vocab, vocab_size, best_state)
            if args.save:
                print(f"  [保存] best 已落盘：val={best_val:.4f} @ epoch {best_epoch}")
        else:
            bad_epochs += 1
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"  epoch {epoch+1:4d}/{args.epochs}  train={avg_train:.4f}  "
                  f"val={val_loss:.4f}  best_val={best_val:.4f}  {time.time()-t0:.1f}s")
        if args.patience > 0 and bad_epochs >= args.patience:
            print(f"  早停：val loss 连续 {args.patience} 轮未下降，best epoch={best_epoch}")
            break

    if best_state is not None:
        if isinstance(model, B.nn.DataParallel):
            model.module.load_state_dict(best_state)
        else:
            model.load_state_dict(best_state)
        print(f"\n已加载最佳模型（val={best_val:.4f}，epoch={best_epoch}）")

    # 采样 + 重复惩罚（对齐旧脚本 train_v8.py 的 temperature=0.5/rep_penalty=1.5）
    infer_model = model.module if isinstance(model, B.nn.DataParallel) else model
    print("\n推理测试（采样 + 重复惩罚）:")
    for q in ["你好", "早上好", "你是谁", "再见"]:
        toks_in = [t for t in vocab.encode(q) if 0 < t < vocab_size]
        px = B.torch.tensor([[SOS] + toks_in], dtype=B.torch.long, device=device)
        if args.silent_dash and draft is not None:
            out_toks, stats = silent_dash(
                infer_model, draft, px, vocab_size, max_new=24, gamma=args.silent_dash_gamma,
                temperature=0.6, eos_id=EOS, pad_id=PAD)
            out = vocab.decode(out_toks)
            print(f"  '{q}' -> '{out}'  (draft={stats['draft_steps']} "
                  f"target={stats['target_steps']} accepted={stats['accepted']})")
        elif args.early_rise:
            out_toks, taken = early_rise_decode(
                infer_model, px, vocab_size, max_new=24, temperature=0.6, rep_penalty=1.5,
                eos_id=EOS, pad_id=PAD, threshold=args.early_exit_threshold)
            early_n = sum(1 for t in taken if t == "early")
            out = vocab.decode(out_toks)
            print(f"  '{q}' -> '{out}'  (early={early_n}/{len(taken)})")
        else:
            out = generate_incremental(infer_model, vocab, vocab_size, q, device, temperature=0.6, rep_penalty=1.5)
            print(f"  '{q}' -> '{out}'")

    print(f"\n完成。best val loss={best_val:.4f} @ epoch {best_epoch}")


if __name__ == "__main__":
    main()
