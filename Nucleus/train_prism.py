"""NucleusPrism（棱镜）多模态训练入口：NucleusLens → Projector → HelixLM。

两阶段训练（LLaVA / Xmodel-VLM 式）：
    阶段 1 对齐：冻结 NucleusLens + HelixLM，只训 Projector（image-caption 数据）；
    阶段 2 微调：解冻 HelixLM（+Projector），做多模态指令 SFT（VQA / 图文对话）。

数据格式（jsonl，每行，与 dataset/download_vlm_data.py 输出一致）：
    {"image": "path/to.jpg", "prompt": "<image>\\n描述这张图片", "response": "caption"}

推荐流程：
    python Nucleus/train_prism.py --data dataset/vlm_pairs.jsonl --stage 1 --save ckpt/prism_stage1.pt
    python Nucleus/train_prism.py --data dataset/vlm_pairs.jsonl --stage 2 --init ckpt/prism_stage1.pt --save ckpt/prism_stage2.pt
"""
import os
import sys
import json
import time
import math
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nucleus.text import backend as B
from nucleus.text.helix import HelixLM
from nucleus.text.vocab import ByteVocab, ChineseVocab
from nucleus.multimodal import NucleusLens, NucleusPrism

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image

SOS = 2
EOS = 3
PAD = 0


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------

def load_pairs(path):
    """读 jsonl 图文对，返回 [(img_path, prompt, response), ...]。"""
    pairs = []
    base = os.path.dirname(os.path.abspath(path))
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            img = (o.get("image") or "").strip()
            prompt = (o.get("prompt") or "").replace("<image>", "").strip()
            response = (o.get("response") or "").strip()
            if not img or not response:
                continue
            if not os.path.isabs(img):
                img = os.path.join(base, img)
            pairs.append((img, prompt, response))
    return pairs


def image_transform(img_size):
    """等价于 torchvision 的 Resize -> ToTensor -> Normalize(0.5, 0.5)。

    手动实现以避免远程 CUDA 环境对 torchvision 的版本匹配依赖：PIL 双线性
    缩放 + /255 归一 + (x-0.5)/0.5，输出 [-1, 1] 的 [C, H, W] tensor。
    """

    def _t(img):
        img = img.resize((img_size, img_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1)
        return t * 2.0 - 1.0

    return _t


def encode_sample(pair, vocab, max_seq):
    """把图文对的文本部分编码成 (ids, mask)，超长导致 response 被截断光则返回 None。"""
    _, prompt, response = pair
    prompt_ids = [t for t in vocab.encode(prompt) if 0 < t < vocab.vocab_size]
    resp_ids = [t for t in vocab.encode(response) if 0 < t < vocab.vocab_size]
    full = [SOS] + prompt_ids + resp_ids + [EOS]
    if len(full) < 4:
        return None
    input_len = 1 + len(prompt_ids)          # response 第一个 token 的索引
    if input_len >= max_seq:
        return None
    if len(full) > max_seq:
        full = full[:max_seq - 1] + [EOS]    # 保底一格给 EOS，保留停止信号
    ids = full + [PAD] * (max_seq - len(full))
    mask = [0] * max_seq
    for j in range(input_len, min(len(full), max_seq)):
        mask[j] = 1
    return ids, mask


class VLMDataset(Dataset):
    """图片 + 已编码文本，collate 用 default_collate 直接 stack。"""

    def __init__(self, samples, transform):
        self.samples = samples               # [(img_path, ids, mask), ...]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        img_path, ids, mask = self.samples[i]
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)            # [3, H, W]
        return img, torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)


def load_vocab_file(path):
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("type") == "byte":
        return ByteVocab.from_vocab_file(path)
    return ChineseVocab.from_vocab_file(path)


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------

def build_prism(args, vocab_size):
    """构建 NucleusLens + HelixLM + NucleusPrism，返回 (prism, vis_len)。"""
    lens = NucleusLens(
        img_size=args.img_size, patch_size=args.patch_size,
        embed=args.lens_embed, depth=args.lens_depth, d_state=args.d_state,
    )
    llm = HelixLM(vocab_size, args.embed, args.layers, args.max_seq, args.dropout,
                  d_state=args.d_state, n_scales=args.n_scales,
                  window=args.window, n_heads=args.n_heads, expand=args.expand,
                  grad_checkpoint=args.grad_checkpoint)
    prism = NucleusPrism(lens, llm, pool_grid=args.pool_grid)
    return prism, prism.vis_len


def set_requires_grad(module, flag):
    for p in module.parameters():
        p.requires_grad_(flag)


def configure_stage(prism, stage, unfreeze_lens):
    """按训练阶段冻结/解冻各组件，返回可训练参数列表。"""
    if stage == 1:
        # NucleusLens 是随机初始化的，阶段1 必须能解冻它，否则是在「用随机视觉特征」对齐
        set_requires_grad(prism.lens, unfreeze_lens)
        set_requires_grad(prism.llm, False)
        set_requires_grad(prism.projector, True)
        # 词表扩展后（2200 -> 4623）新增的 embedding 行是随机初始化的。LLM 主干虽冻结，
        # 但这两个权重必须放行，否则那 23% 的字符对模型就是噪声，loss 根本降不下去。
        prism.llm.tok_emb.weight.requires_grad_(True)
        prism.llm.out_head.weight.requires_grad_(True)
    else:  # stage 2
        set_requires_grad(prism.lens, unfreeze_lens)
        set_requires_grad(prism.llm, True)
        set_requires_grad(prism.projector, True)
    return [p for p in prism.parameters() if p.requires_grad]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="NucleusPrism 多模态训练（两阶段）")
    p.add_argument("--data", required=True, help="图文对 jsonl（image/prompt/response）")
    p.add_argument("--stage", type=int, default=1, choices=[1, 2],
                   help="1=对齐（只训 Projector） 2=微调（解冻 HelixLM）")
    p.add_argument("--init", default="", help="从已有 Prism checkpoint 初始化（续训）")
    p.add_argument("--vocab-file", default="", help="词表 JSON（默认 ByteVocab）")
    p.add_argument("--save", default="prism.pt", help="保存 checkpoint 路径")
    # 视觉
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--lens-embed", type=int, default=96, help="NucleusLens 视觉维度")
    p.add_argument("--lens-depth", type=int, default=6, help="NucleusLens 层数")
    p.add_argument("--pool-grid", type=int, default=0,
                   help="把视觉 patch 池化成 g×g（0=不池化，保留全部 1+N 个 token）")
    p.add_argument("--d-state", type=int, default=16, help="SSM 状态维度")
    # 语言主干（HelixLM）
    p.add_argument("--embed", type=int, default=64, help="HelixLM embed 维度")
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--max-seq", type=int, default=48, help="文本序列长度")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--n-scales", type=int, default=2)
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--expand", type=int, default=1)
    # 训练
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="仅用前 N 条（诊断）")
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--unfreeze-lens", action="store_true", help="阶段2 同时解冻 NucleusLens")
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="块级梯度检查点：重算激活换显存（慢但省显存，不损失质量）")
    p.add_argument("--grad-accum", type=int, default=1,
                   help="梯度累积步数（等效 batch = batch*grad_accum，不增显存）")
    args = p.parse_args()

    # 从文本基座 checkpoint 继承 LLM 超参，保证 Prism 的 HelixLM 与文本基座结构一致
    if args.init and os.path.exists(args.init):
        _meta = B.torch.load(args.init, map_location="cpu")
        for _k in ["embed", "layers", "d_state", "n_scales",
                   "n_heads", "expand"]:
            if _k in _meta:
                setattr(args, _k, _meta[_k])
        print(f"[继承] 文本基座超参 embed={args.embed} layers={args.layers} "
              f"max_seq={args.max_seq} d_state={args.d_state} "
              f"window={args.window} pool_grid={args.pool_grid}")

    device = B.select_device(prefer_gpu=not args.cpu)
    print("=" * 60)
    print(f"NucleusPrism 多模态训练（阶段 {args.stage}）")
    print(f"设备={device}  后端={B.backend_name}")
    print("=" * 60)

    pairs = load_pairs(args.data)
    if args.limit > 0:
        pairs = pairs[:args.limit]
    print(f"[数据] {len(pairs)} 条图文对")

    # 词表：优先复用 --vocab-file / --init 的词表，否则 ByteVocab（零构建，覆盖中文）
    if args.vocab_file:
        vocab = load_vocab_file(args.vocab_file)
    elif args.init and os.path.exists(args.init + ".vocab.json"):
        vocab = load_vocab_file(args.init + ".vocab.json")
    else:
        vocab = ByteVocab()
    vocab_size = vocab.vocab_size
    print(f"[词表] vocab_size={vocab_size}")

    # 编码 + 过滤无效样本
    samples = []
    for pair in pairs:
        enc = encode_sample(pair, vocab, args.max_seq)
        if enc is not None:
            ids, mask = enc
            samples.append((pair[0], ids, mask))
    print(f"[编码] 有效样本 {len(samples)}（丢弃 {len(pairs) - len(samples)}）")

    n = len(samples)
    n_val = int(n * args.val_split) if 0 < args.val_split < 1 else 0
    perm = torch.randperm(n).tolist()
    val_samples = [samples[i] for i in perm[:n_val]]
    train_samples = [samples[i] for i in perm[n_val:]]
    print(f"[划分] train={len(train_samples)}  val={len(val_samples)}")

    transform = image_transform(args.img_size)
    train_loader = DataLoader(VLMDataset(train_samples, transform),
                              batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = (DataLoader(VLMDataset(val_samples, transform),
                             batch_size=args.batch, shuffle=False, num_workers=0)
                  if val_samples else None)

    prism, vis_len = build_prism(args, vocab_size)
    prism = prism.to(device)

    if args.init:
        ckpt = B.torch.load(args.init, map_location="cpu")
        sd = ckpt["state_dict"]
        if any(k.startswith("llm.") for k in sd):
            missing, unexpected = prism.load_state_dict(sd, strict=False)
            print(f"[续训] 已加载 Prism checkpoint {args.init}（missing={len(missing)} unexpected={len(unexpected)}）")
        else:
            # 文本基座（HelixLM checkpoint，键无 llm. 前缀）：直接装入 prism.llm
            missing, unexpected = prism.llm.load_state_dict(sd, strict=False)
            print(f"[续训] 已加载文本基座 {args.init} -> prism.llm（missing={len(missing)} unexpected={len(unexpected)}）")

    trainable = configure_stage(prism, args.stage, args.unfreeze_lens)
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in prism.parameters())
    print(f"[模型] Prism 总参数 {n_total:,}，阶段{args.stage} 可训练 {n_trainable:,} "
          f"（lens_embed={args.lens_embed} embed={args.embed} layers={args.layers}）")

    if args.stage == 1:
        # tok_emb / out_head 用更小的 lr：新增行需要学习，但已训练好的 2200 行不该被冲掉
        embed = [prism.llm.tok_emb.weight, prism.llm.out_head.weight]
        eids = {id(x) for x in embed}
        opt = B.optim.AdamW([
            {"params": [x for x in trainable if id(x) not in eids], "lr": args.lr},
            {"params": embed, "lr": args.lr * 0.3},
        ], lr=args.lr, weight_decay=1e-3, betas=(0.9, 0.98))
    else:
        opt = B.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-3, betas=(0.9, 0.98))
    loss_fn = B.nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.05)

    steps_per_epoch = max(1, len(train_samples) // args.batch)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = total_steps // 20

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = B.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    @B.torch.no_grad()
    def evaluate():
        prism.eval()
        total, cnt = 0.0, 0
        for img, ids, mask in val_loader:
            img, ids, mask = img.to(device), ids.to(device), mask.to(device)
            logits = prism(img, ids)                       # [B, vis_len + T, vocab]
            text_logits = logits[:, vis_len:, :]           # [B, T, vocab]
            flat_logits = text_logits[:, :-1, :].reshape(-1, vocab_size)
            flat_targets = ids[:, 1:].reshape(-1)
            flat_mask = mask[:, 1:].reshape(-1).bool()
            if flat_mask.sum() == 0:
                continue
            loss = loss_fn(flat_logits[flat_mask], flat_targets[flat_mask])
            total += loss.item() * flat_mask.sum().item()
            cnt += flat_mask.sum().item()
        prism.train()
        return total / max(cnt, 1)

    best_val = float("inf")
    best_state = None
    t0 = time.time()

    for epoch in range(args.epochs):
        prism.train()
        total, cnt = 0.0, 0
        opt.zero_grad(set_to_none=True)
        accum = 0
        for img, ids, mask in train_loader:
            img, ids, mask = img.to(device), ids.to(device), mask.to(device)
            logits = prism(img, ids)                       # [B, vis_len + T, vocab]
            text_logits = logits[:, vis_len:, :]           # [B, T, vocab]
            flat_logits = text_logits[:, :-1, :].reshape(-1, vocab_size)
            flat_targets = ids[:, 1:].reshape(-1)
            flat_mask = mask[:, 1:].reshape(-1).bool()
            if flat_mask.sum() == 0:
                continue
            loss = loss_fn(flat_logits[flat_mask], flat_targets[flat_mask])
            loss = loss / args.grad_accum                  # 梯度累积：等效 batch 下的平均
            loss.backward()
            accum += 1
            total += loss.item() * args.grad_accum * flat_mask.sum().item()
            cnt += flat_mask.sum().item()
            if accum >= args.grad_accum:
                B.torch.nn.utils.clip_grad_norm_(trainable, 0.5)
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
        if accum > 0:                                      # 收尾不足一个 accum 的余量
            B.torch.nn.utils.clip_grad_norm_(trainable, 0.5)
            opt.step()
            scheduler.step()
            opt.zero_grad(set_to_none=True)

        avg_train = total / max(cnt, 1)
        val_loss = evaluate() if val_loader is not None else avg_train
        score = val_loss
        if score < best_val - 1e-3:
            best_val = score
            best_state = {k: v.detach().cpu().clone() for k, v in prism.state_dict().items()}
        dt = time.time() - t0
        print(f"epoch {epoch + 1}/{args.epochs}  train={avg_train:.4f}  "
              f"val={val_loss:.4f}  best={best_val:.4f}  lr={scheduler.get_last_lr()[0]:.2e}  "
              f"{dt:.1f}s", flush=True)

    if best_state is not None:
        prism.load_state_dict(best_state)
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        ckpt = {
            "backbone": "prism",
            "stage": args.stage,
            "embed": args.embed, "layers": args.layers, "max_seq": args.max_seq,
            "dropout": args.dropout, "d_state": args.d_state,
            "n_scales": args.n_scales, "window": args.window,
            "n_heads": args.n_heads, "expand": args.expand,
            "img_size": args.img_size, "patch_size": args.patch_size,
            "lens_embed": args.lens_embed, "lens_depth": args.lens_depth,
            "pool_grid": args.pool_grid,
            "vocab_size": vocab_size,
            "state_dict": best_state,
        }
        B.torch.save(ckpt, args.save)
        vocab.save_vocab(args.save + ".vocab.json")
        print(f"[保存] 最佳模型 -> {args.save}（val={best_val:.4f}）")
    else:
        print("[保存] 无有效样本，未保存 checkpoint")


if __name__ == "__main__":
    main()
