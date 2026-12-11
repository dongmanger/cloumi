"""τScope（韬镜）：统一 τ 度量 —— 端到端时延 × 数据搬运 × 瓶颈定位。

把韬定律（τ = RC）落到 Nucleus 评测：
  - R（阻力）：数据离计算多远 —— 访存延迟/带宽，对应「内存墙」；
  - C（量）  ：每一步要搬多少字节 —— 权重、激活、KV/状态、专家。
评测从「质量分数」升级为「质量 + τ 双目标」：不再问谁的参数更多，而问谁的端到端 τ 更小。

用法：
    from nucleus.text.tau import enable_layer_timing, measure_tau_token, report
    enable_layer_timing(model)                      # 开启逐层计时（关键路径定位）
    tau, times = measure_tau_token(model, prompt_tokens)
    print(report(model, tau))
"""
import time

from . import backend as B


def model_bytes(model):
    """各组件权重总字节（fp32 存储口径）。

    注意：存储口径下 tok_emb 是整张表，但串行解码每 token 只读一行，
    每 token 的真实搬运见 per_token_c()。
    """
    parts = {"tok_emb": 0, "out_head": 0, "layers": 0, "other": 0}
    for name, p in model.named_parameters():
        nb = p.numel() * p.element_size()
        if name.startswith("tok_emb"):
            parts["tok_emb"] += nb
        elif name.startswith("out_head"):
            parts["out_head"] += nb
        elif name.startswith("layers."):
            parts["layers"] += nb
        else:
            parts["other"] += nb
    return parts


def tok_emb_row_bytes(model):
    """tok_emb 每 token 实际搬运：仅一行（embed × element_size）。"""
    for name, p in model.named_parameters():
        if name == "tok_emb.weight":
            return int(p.shape[1]) * p.element_size()
    return 0


def step_state_bytes(model):
    """增量解码每步触碰的常驻状态字节：SSM 状态 + 窗口 KV（固定大小，不随序列增长）。"""
    blk0 = model.layers[0]
    D = blk0.d_inner
    N = blk0.ssm.d_state
    H = blk0.n_heads
    hd = blk0.head_dim
    W = blk0.window
    per_layer = D * N * 4 + H * W * hd * 4 * 2   # SSM [D,N] + 窗口 K/V [H,W,hd]×2
    return per_layer * model.num_layers


def per_token_c(model):
    """每 token 搬运的 C（字节）分解。

    B=1 串行解码：out_head 与每层权重全量参与 matmul（全量读），
    tok_emb 只读一行，SSM 状态 + 窗口 KV 每步读写（固定大小）。
    """
    parts = model_bytes(model)
    return {
        "out_head": parts["out_head"],
        "layers": parts["layers"],
        "tok_emb_row": tok_emb_row_bytes(model),
        "state": step_state_bytes(model),
        "other": parts["other"],
        "tok_emb_storage": parts["tok_emb"],
    }


def bottleneck(model):
    """静态瓶颈判断：out_head 与层堆栈谁占每 token 权重搬运的大头。"""
    parts = model_bytes(model)
    oh, ly = parts["out_head"], parts["layers"]
    if oh > ly:
        return ("out_head", f"输出头权重 {oh / 1024:.0f} KiB > 层堆栈 {ly / 1024:.0f} KiB"
                            f"（vocab 越大 C 越大，vocab 越小 τ 越小）")
    return ("layers", f"层堆栈 {ly / 1024:.0f} KiB ≥ 输出头 {oh / 1024:.0f} KiB")


def enable_layer_timing(model):
    """开启逐层计时：HelixLM.step 会把每层/输出头耗时累加到 model.tau_timers（dict）。"""
    model.tau_timers = {}


def clear_layer_timing(model):
    model.tau_timers = {}


@B.torch.no_grad()
def measure_tau_token(model, prompt_tokens, warmup=3, samples=20, eos_id=3):
    """增量解码测每 token 的 τ_token（中位数，秒）。

    prompt_tokens: 已含 SOS 的提示词 token 列表（long）。
    GPU 用 CUDA events 计时，CPU 用 perf_counter；若已 enable_layer_timing，
    warmup 结束后自动清零计时器，逐层耗时只统计采样区间。
    返回 (tau_median, times)。
    """
    dev = next(model.parameters()).device
    caches = model.create_cache(batch=1, device=dev)
    logits = None
    for t in prompt_tokens:
        logits = model.step(B.torch.tensor([t], dtype=B.torch.long, device=dev), caches)
    is_cuda = dev.type == "cuda"
    times = []
    n = 0
    while n < warmup + samples:
        tok = int(logits[0].argmax())
        if is_cuda:
            s = B.torch.cuda.Event(enable_timing=True)
            e = B.torch.cuda.Event(enable_timing=True)
            s.record()
        else:
            t0 = time.perf_counter()
        logits = model.step(B.torch.tensor([tok], dtype=B.torch.long, device=dev), caches)
        if is_cuda:
            e.record()
            B.torch.cuda.synchronize()
            dt = s.elapsed_time(e) / 1000.0
        else:
            dt = time.perf_counter() - t0
        n += 1
        if n == warmup and getattr(model, "tau_timers", None) is not None:
            model.tau_timers.clear()
        if n > warmup:
            times.append(dt)
        if tok == eos_id:
            break
    if not times:
        return 0.0, []
    times.sort()
    return times[len(times) // 2], times


def report(model, tau_token, samples=20, tier_store=None):
    """打印 τScope 报告：τ_token + C 分解 + 有效带宽 + 静态瓶颈 + 关键路径。"""
    c = per_token_c(model)
    total_c = c["out_head"] + c["layers"] + c["tok_emb_row"] + c["state"] + c["other"]
    lines = []
    lines.append("=" * 62)
    lines.append("τScope（韬镜）报告 —— τ = R × C")
    lines.append("=" * 62)
    lines.append(f"τ_token（中位数）    : {tau_token * 1000:8.3f} ms/token")
    lines.append("C 每 token 搬运（B=1 串行解码）：")
    lines.append(f"  out_head 权重 : {c['out_head'] / 1024:10.1f} KiB（全量 matmul）")
    lines.append(f"  layers   权重 : {c['layers'] / 1024:10.1f} KiB（全量 matmul）")
    lines.append(f"  tok_emb  单行 : {c['tok_emb_row'] / 1024:10.1f} KiB")
    lines.append(f"  其他     权重 : {c['other'] / 1024:10.1f} KiB")
    lines.append(f"  常驻状态（SSM+窗口KV）: {c['state'] / 1024:10.1f} KiB/步")
    lines.append(f"  合计（每 token 活跃）: {total_c / 1024:10.1f} KiB")
    lines.append(f"  tok_emb 存储（参考）: {c['tok_emb_storage'] / 1024:10.1f} KiB")
    if tier_store is not None:
        lines.append(f"  Disk 专家（磁盘）: {tier_store.disk_bytes() / 1024:10.1f} KiB")
    if tau_token > 0:
        lines.append(f"R 有效带宽（C/τ）  : {total_c / tau_token / 1e9:8.2f} GB/s")
    label, desc = bottleneck(model)
    lines.append(f"静态瓶颈        : [{label}] {desc}")
    timers = getattr(model, "tau_timers", None)
    if timers:
        lines.append(f"逐层耗时（采样区间 /{samples} 步）：")
        items = sorted(timers.items(), key=lambda kv: -kv[1])
        for k, v in items:
            lines.append(f"  {k:>10} : {v / samples * 1000:8.3f} ms/步")
        lines.append(f"  关键路径     : {items[0][0]}（{items[0][1] / samples * 1000:.3f} ms/步）")
    lines.append("=" * 62)
    return "\n".join(lines)
