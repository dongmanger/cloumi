"""Helix 解码附属物：SilentDash 投机采样 + EarlyRise 自适应层深。

两个策略都是推理端省算力手段，与标准解码共用 sampling.Sampler 的分布计算
（PAD/UNK/SOS 屏蔽、EOS 放行、重复惩罚、top-k/min-p），因此不会出现
「换了解码策略，输出规则就漂移」的问题。

- silent_dash：EngramDraft 草稿连续 propose γ 个 token，主模型一次前向验证整段，
  按 p/q 接受或拒绝。无论草稿多差，输出分布都与主模型一致。
- early_rise：Helix 的早退头在中间层即可高置信度出 token，简单 token 跳过深层。
"""

from __future__ import annotations

from typing import Iterator, Optional, Sequence

import torch

from .sampling import EOS, PAD, SOS, UNK, Sampler

DECODE_MODES = ("standard", "silent-dash", "early-rise")


def _new_stats() -> dict:
    return {"draft_steps": 0, "target_steps": 0, "accepted": 0}


@torch.no_grad()
def silent_dash_stream(model, draft, prompt_ids: Sequence[int],
                       init_gen: Sequence[int], sampler: Sampler,
                       max_new: int, gamma: int = 4, eos_id: int = EOS,
                       stats: Optional[dict] = None) -> Iterator[int]:
    """SilentDash 投机采样生成器，逐个 yield 新 token（不含 EOS）。

    参数：
      prompt_ids: 已编码的提示词（含 SOS，以及 force_prefix）
      init_gen:   已生成的前缀（force_prefix），仅用于重复惩罚上下文
      stats:      传入 dict 时原地累计 draft_steps/target_steps/accepted
    """
    if stats is None:
        stats = _new_stats()
    else:
        for k, v in _new_stats().items():
            stats.setdefault(k, v)

    device = next(model.parameters()).device
    greedy = sampler.cfg.temperature <= 0
    gamma = max(1, int(gamma))
    max_seq = getattr(model, "max_seq", None)

    gen = list(init_gen)
    prompt = list(prompt_ids)

    while len(gen) - len(init_gen) < max_new:
        ctx = prompt + gen
        if max_seq is not None and len(ctx) > max_seq - gamma - 1:
            ctx = ctx[-(max_seq - gamma - 1):]
        x = torch.tensor([ctx], dtype=torch.long, device=device)

        # 1) 草稿连续 propose γ 个 token（纯查表，几乎零成本）
        draft_toks, draft_probs = [], []
        cur = x
        for _ in range(gamma):
            dlog = draft(cur)[0, -1]
            dp = sampler.distribution(dlog, gen + draft_toks)
            tok = (int(dp.argmax().item()) if greedy
                   else int(torch.multinomial(dp, 1).item()))
            draft_probs.append(dp)
            draft_toks.append(tok)
            cur = torch.cat(
                [cur, torch.tensor([[tok]], dtype=torch.long, device=device)], dim=1)
        stats["draft_steps"] += gamma

        # 2) 主模型一次前向验证整段（[prompt+gen+draft]）
        cand = torch.cat(
            [x, torch.tensor([draft_toks], dtype=torch.long, device=device)], dim=1)
        tlog = model(cand)[0]
        stats["target_steps"] += 1

        # 3) 逐个接受 / 拒绝（位置 T-1+i 的 logits 预测第 T+i 个 token）
        base = x.size(1) - 1
        accepted, new_tok = [], None
        for i, tok in enumerate(draft_toks):
            p = sampler.distribution(tlog[base + i], gen + accepted)
            q = draft_probs[i]
            if greedy:
                ok = tok == int(p.argmax().item())
            else:
                pt = float(p[tok].item())
                qt = float(q[tok].item())
                r = float(torch.rand(1, device=device).item())
                ok = r < min(1.0, pt / (qt + 1e-12))
            if ok:
                accepted.append(tok)
                continue
            if greedy:
                new_tok = int(p.argmax().item())
            else:
                corrected = (p - q).clamp(min=0.0)
                total = corrected.sum()
                corrected = corrected / total if float(total) > 1e-12 else p
                new_tok = int(torch.multinomial(corrected, 1).item())
            break

        stats["accepted"] += len(accepted)
        for t in accepted:
            if t == eos_id:
                return
            gen.append(t)
            yield t
            if len(gen) - len(init_gen) >= max_new:
                return

        if new_tok is not None:
            if new_tok == eos_id:
                return
            gen.append(new_tok)
            yield new_tok
            if len(gen) - len(init_gen) >= max_new:
                return
        elif len(gen) - len(init_gen) < max_new:
            # γ 个全部接受：从 p_{γ+1} 再补一个
            extra = sampler.logits_to_token(tlog[-1], gen)
            if extra == eos_id:
                return
            gen.append(extra)
            yield extra


@torch.no_grad()
def early_rise_stream(model, prompt_ids: Sequence[int],
                      init_gen: Sequence[int], sampler: Sampler,
                      max_new: int, threshold: float = 0.9,
                      eos_id: int = EOS, taken: Optional[list] = None) -> Iterator[int]:
    """EarlyRise 自适应层深生成器，逐个 yield 新 token（不含 EOS）。

    每个位置先看早退层：某层置信度 >= threshold 就直接取该 token（记录 "early"），
    否则用最深层 logits 走标准采样（记录 "final"）。
    """
    if not getattr(model, "early_exit_set", None):
        raise ValueError("该 checkpoint 不含 EarlyRise 早退头（early_exit_layers 为空）")
    if taken is None:
        taken = []

    device = next(model.parameters()).device
    caches = model.create_cache(batch=1, device=device)
    gen = list(init_gen)

    final_logits, exits = None, []
    for t in list(prompt_ids):
        final_logits, exits = model.step_with_exits(
            torch.tensor([t], dtype=torch.long, device=device), caches)

    while len(gen) - len(init_gen) < max_new:
        tok = None
        # 早退层：用原始 logits 的 softmax 置信度判定（不除温度，与训练一致）
        for e_logits in exits:
            l = e_logits[0].detach().float().clone()
            l[PAD] = -float("inf")
            l[UNK] = -float("inf")
            l[SOS] = -float("inf")
            probs = torch.softmax(l, dim=-1)
            conf, cand = probs.max(dim=-1)
            if float(conf.item()) >= threshold:
                tok = int(cand.item())
                taken.append("early")
                break
        if tok is None:
            tok = sampler.logits_to_token(final_logits[0], gen)
            taken.append("final")

        # 特殊 token 防御：就地屏蔽后重采样，EOS 直接放行
        retry = 0
        while tok != eos_id and (tok < 4 or tok >= sampler.vocab_size):
            if 0 <= tok < final_logits.shape[-1]:
                final_logits[0, tok] = -float("inf")
            tok = sampler.logits_to_token(final_logits[0], gen)
            retry += 1
            if retry >= 8:
                tok = eos_id
                break
        if tok == eos_id:
            return

        gen.append(tok)
        yield tok
        final_logits, exits = model.step_with_exits(
            torch.tensor([tok], dtype=torch.long, device=device), caches)
