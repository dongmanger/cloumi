"""Nucleus 推理加速：SilentDash（投机采样）与 EarlyRise（自适应层深）解码。

这两个模块都是「省算力」的推理端策略，独立于训练循环：
- silent_dash：EngramDraft 草稿连续 propose，主模型一次前向验证整段，按 p/q
  接受/拒绝，保证输出分布与主模型一致，但主模型前向次数显著减少。
- early_rise_decode：HelixLM 的早退头（EarlyRise）在中间层即可高置信度出 token，
  简单 token 跳过深层计算。
"""
from . import backend as B


def _select_token(logits, temperature, gen, rep_penalty):
    """从 logits 选下一个 token（含重复惩罚），与 train.generate 保持一致。"""
    logits = logits.clone()
    if rep_penalty and rep_penalty != 1.0:
        for t in set(gen):
            if logits[t] < 0:
                logits[t] *= rep_penalty
            else:
                logits[t] /= rep_penalty
    if temperature <= 0:
        return int(logits.argmax().item())
    probs = B.F.softmax(logits / temperature, dim=-1)
    return int(B.torch.multinomial(probs, 1).item())


@B.torch.no_grad()
def silent_dash(target, draft, x, vocab_size, max_new=24, gamma=4,
                temperature=0.6, eos_id=None, pad_id=None):
    """SilentDash 投机采样：草稿连续 propose γ 个 token，主模型一次并行验证。

    标准投机采样（Leviathan et al. 2023）：主模型对整段 [x, 草稿] 做一次前向，
    逐个按 p/q 接受或拒绝。草稿越准（接受率越高）每轮省的主模型前向越多；
    无论草稿多差，输出分布都与主模型一致（采样）或完全相同（贪心）。

    参数：
      target: 主模型，forward(x) -> logits [B,T,V]
      draft:  草稿模型，forward(x) -> logits [B,T,V]（如 EngramDraft，纯查表）
      x: 提示词 token [1,T]（long，已含 SOS 等前缀）
    返回：(token_ids, stats)，stats 含 draft_steps / target_steps / accepted。
    """
    gen = []
    stats = {"draft_steps": 0, "target_steps": 0, "accepted": 0}
    dev = x.device
    greedy = temperature <= 0

    def dist(logits):
        logits = logits.clone()
        # 屏蔽特殊 token：PAD(0)/UNK(1)/SOS(2) 不出现在分布里，与
        # generate_incremental 的 `tok < 4` 跳过行为对齐；EOS 保留供模型正常停。
        for t in range(4):
            if t != eos_id:
                logits[t] = -float("inf")
        if pad_id is not None:
            logits[pad_id] = -float("inf")
        if greedy:
            return B.F.softmax(logits, dim=-1)
        return B.F.softmax(logits / temperature, dim=-1)

    def sample(probs):
        if greedy:
            return int(probs.argmax().item())
        return int(B.torch.multinomial(probs, 1).item())

    while len(gen) < max_new:
        max_seq = getattr(target, "max_seq", None)
        if max_seq is not None and x.size(1) > max_seq - gamma - 1:
            x = x[:, -(max_seq - gamma - 1):]

        # 1) 草稿连续 propose γ 个 token
        draft_toks, draft_probs = [], []
        cur = x
        for _ in range(gamma):
            dlog = draft(cur)[0, -1]
            dp = dist(dlog)
            draft_probs.append(dp)
            tok = sample(dp)
            draft_toks.append(tok)
            cur = B.torch.cat([cur, B.torch.tensor([[tok]], device=dev)], dim=1)
        stats["draft_steps"] += gamma

        # 2) 主模型一次前向验证整段
        cand = B.torch.cat([x, B.torch.tensor([draft_toks], device=dev)], dim=1)
        tlog = target(cand)[0]
        stats["target_steps"] += 1

        # 3) 逐个接受 / 拒绝
        accepted, new_tok = [], None
        for i, tok in enumerate(draft_toks):
            # 第 i 个草稿 token 位于位置 T+i，由 logits[T-1+i] 预测
            p = dist(tlog[x.size(1) - 1 + i])
            q = draft_probs[i]
            if greedy:
                ok = tok == int(p.argmax().item())
            else:
                r = float(B.torch.rand(1, device=dev).item())
                ok = r < min(1.0, float(p[tok]) / (float(q[tok]) + 1e-12))
            if ok:
                accepted.append(tok)
            else:
                if greedy:
                    new_tok = int(p.argmax().item())
                else:
                    corrected = (p - q).clamp(min=0.0)
                    s = corrected.sum()
                    corrected = corrected / s if s > 1e-12 else p
                    new_tok = int(B.torch.multinomial(corrected, 1).item())
                break

        stats["accepted"] += len(accepted)
        for t in accepted:
            gen.append(t)
            if t == eos_id:
                break
        if len(gen) >= max_new or (gen and gen[-1] == eos_id):
            break

        if new_tok is not None:
            gen.append(new_tok)
            x = B.torch.cat([x, B.torch.tensor([accepted + [new_tok]], device=dev)], dim=1)
            if new_tok == eos_id:
                break
        else:
            # γ 个全部接受：从 p_{γ+1} 再采一个
            x = cand
            if len(gen) < max_new:
                extra = sample(dist(tlog[-1]))
                gen.append(extra)
                x = B.torch.cat([x, B.torch.tensor([[extra]], device=dev)], dim=1)
                if extra == eos_id:
                    break

    return gen, stats


@B.torch.no_grad()
def early_rise_decode(model, x, vocab_size, max_new=24, temperature=0.6,
                      rep_penalty=1.5, eos_id=None, pad_id=None, threshold=0.9):
    """EarlyRise 自适应层深解码（增量版）：中间层早退头置信度达阈值即出 token。

    复用 SSM 状态 + 窗口 KV（step_with_exits），把每步从 O(N²) 降到 O(N)。
    从浅到深检查每个早退头，若 max(softmax) ≥ threshold 则直接出 token（跳过
    更深层）；否则走到最终层。返回 (token_ids, taken)，taken 记录每步 "early"/"final"。
    """
    gen = []
    taken = []
    dev = x.device
    caches = model.create_cache(batch=x.size(0), device=dev)
    # 预填充：逐 token 喂入提示词（含 SOS），建立增量状态；末步 logits 预测首个生成 token
    final_logits, exits = None, []
    for t in x[0].tolist():
        final_logits, exits = model.step_with_exits(B.torch.tensor([t], device=dev), caches)

    while len(gen) < max_new:
        tok = None
        for e_logits in exits:
            l = e_logits[0]
            if pad_id is not None:
                l = l.clone()
                l[pad_id] = -float("inf")
            probs = B.F.softmax(l, dim=-1)
            conf, cand = probs.max(dim=-1)
            if float(conf.item()) >= threshold:
                tok = int(cand.item())
                taken.append("early")
                break
        if tok is None:
            l = final_logits[0]
            if pad_id is not None:
                l = l.clone()
                l[pad_id] = -float("inf")
            tok = _select_token(l, temperature, gen, rep_penalty)
            taken.append("final")

        if tok == eos_id:
            break
        if tok < 4:
            continue
        gen.append(tok)
        final_logits, exits = model.step_with_exits(B.torch.tensor([tok], device=dev), caches)

    return gen, taken
