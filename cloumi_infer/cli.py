"""命令行入口：chat / generate / bench / serve / convert / export-c。

用法：
    cloumi-infer chat --ckpt run/model.pt
    cloumi-infer generate --ckpt run/model.pt --prompt "你好" --stream
    cloumi-infer generate --ckpt run/model.pt --input prompts.jsonl --output out.jsonl
    cloumi-infer bench  --ckpt run/model.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Optional

from . import __version__
from .engine import InferenceEngine
from .registry import LoadedModel, load_model
from .sampling import SamplingConfig


# ---------------------------------------------------------------- 公共参数

def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ckpt", required=True,
                   help="模型路径：.pt / 自描述目录 / HF 目录 / .gguf / .onnx")
    p.add_argument("--vocab", default=None,
                   help="词表 .vocab.json（默认在 ckpt 旁同目录查找）")
    p.add_argument("--device", default="cpu",
                   help="cpu / cuda / auto（默认 cpu）")
    p.add_argument("--arch", default="auto",
                   choices=("auto", "helix", "llama", "gguf", "onnx"),
                   help="强制权重格式（auto 按扩展名/config.json 探测）")
    p.add_argument("--backend", default="torch",
                   choices=("torch", "aether", "auto"),
                   help="执行后端：torch eager / AetherFlow 图 / auto（有 aetherflow 则用图）")
    p.add_argument("--quant", default="none",
                   choices=("none", "int8", "int4", "fp16"),
                   help="权重量化：int8/int4 为逐通道对称 weight-only（省权重内存，"
                        "不省算力）；fp16 仅 LlamaLM + CUDA")


def _add_sampling_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.6,
                   help="<=0 表示贪心解码")
    p.add_argument("--top-k", type=int, default=0, help="0 = 关闭")
    p.add_argument("--min-p", type=float, default=0.05, help="0 = 关闭")
    p.add_argument("--rep-penalty", type=float, default=1.5, help="1.0 = 关闭")
    p.add_argument("--min-gen", type=int, default=0,
                   help="前 N 个 token 禁止 EOS")
    p.add_argument("--force-prefix", default="",
                   help="强制前缀（RAG 等分布外输入兜底）")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-ban-punct", action="store_true",
                   help="允许回答以标点开头")
    p.add_argument("--regex", default=None,
                   help="结构化输出：输出必须匹配该正则（支持 [0-9]{3} 等子集）")
    p.add_argument("--json-schema", default=None,
                   help="结构化输出：JSON Schema 文件路径或内联 JSON")
    p.add_argument("--json-object", action="store_true",
                   help="结构化输出：只要求是合法 JSON 对象")
    p.add_argument("--grammar", default=None,
                   help="结构化输出：EBNF 文法文件路径或内联文本")
    p.add_argument("--seq-seed", type=int, default=None,
                   help="每序列确定性采样种子（结果与批组成无关）")
    p.add_argument("--deterministic", action="store_true",
                   help="按 (seq_seed, 步数) 派生随机源，保证 batch-invariant")
    _add_decode_args(p)


def _add_decode_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--decode-mode", default="standard",
                   choices=("standard", "silent-dash", "early-rise"),
                   help="解码策略：标准 / SilentDash 投机采样 / EarlyRise 早退")
    p.add_argument("--gamma", type=int, default=4,
                   help="SilentDash 每轮草稿 token 数")
    p.add_argument("--early-threshold", type=float, default=0.9,
                   help="EarlyRise 早退层置信度阈值")
    p.add_argument("--draft", default=None,
                   help="SilentDash 草稿权重（EngramDraft 的 .pt）")
    p.add_argument("--draft-slots", type=int, default=None,
                   help="不提供 --draft 时，用该 slot 数构建随机草稿（仅验证通路）")
    p.add_argument("--prefix-cache", dest="prefix_cache", type=int, default=0,
                   help="SSM 状态快照前缀缓存条目数（0=关闭，Helix 生效）")


def _structured_spec(args):
    """把 CLI 的 --regex/--json-schema/--json-object/--grammar 归一成规格。"""
    regex = getattr(args, "regex", None)
    schema = getattr(args, "json_schema", None)
    grammar = getattr(args, "grammar", None)
    is_obj = bool(getattr(args, "json_object", False))
    if sum(bool(x) for x in (regex, schema, grammar, is_obj)) > 1:
        raise ValueError("--regex / --json-schema / --json-object / --grammar 只能选一个")
    if regex:
        return {"type": "regex", "pattern": regex}
    if schema:
        if os.path.isfile(schema):
            with open(schema, "r", encoding="utf-8") as f:
                schema = json.load(f)
        else:
            schema = json.loads(schema)
        return {"type": "json_schema", "schema": schema}
    if is_obj:
        return {"type": "json_object"}
    if grammar:
        if os.path.isfile(grammar):
            with open(grammar, "r", encoding="utf-8") as f:
                grammar = f.read()
        return {"type": "grammar", "grammar": grammar}
    return None


def _sampling_cfg(args) -> SamplingConfig:
    return SamplingConfig(
        temperature=args.temperature,
        top_k=args.top_k,
        min_p=args.min_p,
        rep_penalty=args.rep_penalty,
        ban_leading_punct=not args.no_ban_punct,
        min_gen=args.min_gen,
        force_prefix=args.force_prefix,
        max_tokens=args.max_tokens,
        seed=args.seed,
        decode_mode=args.decode_mode,
        gamma=args.gamma,
        early_threshold=args.early_threshold,
        structured=_structured_spec(args),
        seq_seed=args.seq_seed,
        deterministic=args.deterministic,
    )


def _resolve_device(name: str) -> str:
    if name != "auto":
        return name
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _build_draft(args, vocab_size: int, device: str):
    """SilentDash 草稿：优先加载独立权重，否则按 --draft-slots 构建随机表。

    注意：Nucleus 训练时 EngramDraft 是临时构建的，不写入 checkpoint，
    因此普通 ckpt 里没有草稿权重；这里只能加载单独导出的草稿文件。
    """
    path = getattr(args, "draft", None)
    slots = getattr(args, "draft_slots", None)
    if not path and not slots:
        return None

    import torch

    from .helix import EngramDraft

    state = None
    n_slots = int(slots or 2048)
    if path:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        table = state.get("table") if isinstance(state, dict) else None
        if table is None:
            raise ValueError(f"草稿权重缺少 table 字段: {path}")
        n_slots, vs = int(table.shape[0]), int(table.shape[1])
        if vs != vocab_size:
            raise ValueError(f"草稿词表 {vs} 与模型 {vocab_size} 不一致: {path}")

    draft = EngramDraft(vocab_size, n_slots=n_slots)
    if state is not None:
        draft.load_state_dict(state)
        print(f"[silent-dash] 草稿已加载 {path}（slots={n_slots}）",
              file=sys.stderr, flush=True)
    else:
        print(f"[silent-dash] 草稿随机初始化（slots={n_slots}，"
              "仅供通路验证，接受率会很低）", file=sys.stderr, flush=True)
    return draft.to(device)


def _maybe_aether(model, backend: str):
    """按 ``--backend`` 把模型包成 AetherFlow 图执行器（torch 路径原样返回）。

    显式 ``aether`` 时找不到 aetherflow / 结构不支持都直接报错，不静默退回
    torch——"以为在用图、其实在跑 eager"比失败更难排查。
    """
    if backend == "torch":
        return model
    from .aether import available

    if not available():
        if backend == "auto":
            print("[cloumi-infer] 未找到 aetherflow，--backend auto 回退 torch",
                  file=sys.stderr, flush=True)
            return model
        raise RuntimeError(
            "未找到 aetherflow：请把仓库放到 CloumiInfer 同级目录，"
            "或设置 CLOUMI_AETHERFLOW_PATH"
        )
    from .aether.model import AetherCausalLM

    wrapped = AetherCausalLM(model)
    print(f"[cloumi-infer] 执行后端 aether（{wrapped.kind} 图）",
          file=sys.stderr, flush=True)
    return wrapped


def _apply_quant(model, quant: str):
    """按 ``--quant`` 就地量化，返回 (model, stats)；none 时 stats 为 None。"""
    if quant in (None, "", "none"):
        return model, None
    if quant == "fp16":
        if not hasattr(model, "to_half"):
            raise ValueError("%s 不支持 fp16（仅 LlamaLM 提供 to_half）"
                             % type(model).__name__)
        model.to_half()
        print("[quant] fp16：全部参数转 half（需 CUDA）",
              file=sys.stderr, flush=True)
        return model, {"quant": "fp16", "replaced": 0}

    from .lowbit import quantize_model
    bits = 8 if quant == "int8" else 4
    stats = quantize_model(model, bits=bits)
    if not stats["replaced"]:
        raise ValueError("没有可量化的 nn.Linear：模型结构不支持 --quant %s"
                         % quant)
    stats["quant"] = quant
    print("[quant] %s：替换 %d 个线性层，权重 %.1f MiB -> %.1f MiB"
          % (quant, stats["replaced"], stats["float_bytes"] / 2 ** 20,
             stats["weight_bytes"] / 2 ** 20),
          file=sys.stderr, flush=True)
    return model, stats


def _load(args) -> tuple[LoadedModel, InferenceEngine]:
    device = _resolve_device(args.device)
    arch = getattr(args, "arch", "auto")
    if arch in ("llama", "gguf", "onnx"):
        if arch == "llama":
            from .hf_loader import load_hf_model
            loaded = load_hf_model(args.ckpt, device=device)
        elif arch == "gguf":
            from .gguf import load_gguf_model
            loaded = load_gguf_model(args.ckpt, device=device)
        else:
            from .onnx_weights import load_onnx_model
            loaded = load_onnx_model(args.ckpt, device=device)
    else:
        loaded = load_model(args.ckpt, vocab_path=args.vocab, device=device)
    vocab = loaded.vocab
    vocab_size = loaded.vocab_size
    if getattr(args, "kernifer", False):
        from .reasoning import ensure_kernifer_vocab
        extra = tuple((loaded.meta or {}).get("extra_chars") or ())
        vocab = ensure_kernifer_vocab(loaded, extra_chars=extra)
        vocab_size = vocab.size()
    loaded.model, _ = _apply_quant(loaded.model,
                                   getattr(args, "quant", "none"))
    n_params = sum(p.numel() for p in loaded.model.parameters())
    print(f"[cloumi-infer] {os.path.basename(str(loaded.path))} "
          f"params={n_params:,} vocab={vocab_size} device={device}",
          file=sys.stderr, flush=True)
    model = _maybe_aether(loaded.model, getattr(args, "backend", "torch"))
    draft = _build_draft(args, vocab_size, device)
    eng = InferenceEngine(model, vocab, device=device,
                          vocab_size=vocab_size, draft=draft,
                          prefix_cache_size=getattr(args, "prefix_cache", 0))
    return loaded, eng


def _kernifer_summary(eng, text: str) -> dict:
    """回放一次协议轨迹，返回可序列化摘要（不做模型调用）。"""
    from .reasoning import KerniferRunner
    rr = KerniferRunner(eng, vocab=eng.vocab).run(text)
    ans = rr.answer
    return {"nodes": len(rr.kernifer.nodes), "errors": len(rr.errors),
            "answer": ans.value if ans else "",
            "answer_version": ans.version if ans else 0}


# ---------------------------------------------------------------- chat

def _cmd_chat(args) -> int:
    _, eng = _load(args)
    cfg = _sampling_cfg(args)
    print("进入对话（/exit 退出，/clear 清屏，/params 查看参数）", flush=True)
    while True:
        try:
            line = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in ("/exit", "/quit", "/q"):
            return 0
        if line == "/clear":
            os.system("cls" if os.name == "nt" else "clear")
            continue
        if line == "/params":
            print(json.dumps(cfg.__dict__, ensure_ascii=False, indent=2))
            continue
        print("模型: ", end="", flush=True)
        result = None
        for piece in eng.generate(line, cfg, stream=True):
            if isinstance(piece, dict):
                result = piece["__result__"]
            else:
                print(piece, end="", flush=True)
        print()
        if result is not None:
            print(f"[{result.completion_tokens} tok, {result.tokens_per_s} tok/s, "
                  f"TTFT {result.ttft_ms} ms]", flush=True)
            if getattr(args, "kernifer", False):
                print("[kernifer] " + json.dumps(_kernifer_summary(eng, line + result.text),
                                                 ensure_ascii=False), flush=True)


# ---------------------------------------------------------------- generate

def _read_prompts(path: str) -> list[dict]:
    """支持 .jsonl（每行 {"prompt": ...}）与纯文本（每行一个 prompt）。"""
    items = []
    with open(path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("{"):
                obj = json.loads(line)
                prompt = obj.get("prompt") or obj.get("question") or ""
                if prompt:
                    items.append({"prompt": prompt, "meta": obj})
            else:
                items.append({"prompt": line, "meta": {"line": lineno}})
    return items


def _cmd_generate(args) -> int:
    _, eng = _load(args)
    cfg = _sampling_cfg(args)

    if args.input and not args.prompt:
        prompts = _read_prompts(args.input)
        if not prompts:
            print("输入文件没有有效 prompt", file=sys.stderr)
            return 2
        out = open(args.output, "w", encoding="utf-8") if args.output else None
        t0 = time.perf_counter()
        try:
            for i, item in enumerate(prompts, 1):
                r = eng.generate(item["prompt"], cfg)
                record = {
                    "prompt": item["prompt"],
                    "text": r.text,
                    "prompt_tokens": r.prompt_tokens,
                    "completion_tokens": r.completion_tokens,
                    "ttft_ms": r.ttft_ms,
                    "total_ms": r.total_ms,
                    "tokens_per_s": r.tokens_per_s,
                    "decode_mode": r.decode_mode,
                    "decode_stats": r.decode_stats,
                }
                if getattr(args, "kernifer", False):
                    # 轨迹里的 parent 可能指向 prompt 里的节点，必须整条回放
                    record["kernifer"] = _kernifer_summary(eng, item["prompt"] + r.text)
                if out:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                else:
                    print(json.dumps(record, ensure_ascii=False))
                print(f"[{i}/{len(prompts)}] {r.completion_tokens} tok "
                      f"{r.tokens_per_s} tok/s", file=sys.stderr, flush=True)
        finally:
            if out:
                out.close()
        elapsed = time.perf_counter() - t0
        print(f"[cloumi-infer] 共 {len(prompts)} 条，耗时 {elapsed:.2f}s",
              file=sys.stderr)
        return 0

    prompt = args.prompt or ""
    if not prompt:
        print("需要 --prompt 或 --input", file=sys.stderr)
        return 2

    if args.stream:
        result = None
        for piece in eng.generate(prompt, cfg, stream=True):
            if isinstance(piece, dict):
                result = piece["__result__"]
            else:
                print(piece, end="", flush=True)
        print()
        if result is not None and args.stats:
            print(f"[{result.completion_tokens} tok, {result.tokens_per_s} tok/s, "
                  f"TTFT {result.ttft_ms} ms, 总 {result.total_ms} ms]",
                  file=sys.stderr)
        if result is not None and getattr(args, "kernifer", False):
            print("[kernifer] " + json.dumps(_kernifer_summary(eng, prompt + result.text),
                                             ensure_ascii=False), file=sys.stderr)
        return 0

    r = eng.generate(prompt, cfg)
    print(r.text)
    if args.stats:
        print(f"[{r.completion_tokens} tok, {r.tokens_per_s} tok/s, "
              f"TTFT {r.ttft_ms} ms, 总 {r.total_ms} ms]", file=sys.stderr)
    if getattr(args, "kernifer", False):
        print("[kernifer] " + json.dumps(_kernifer_summary(eng, prompt + r.text),
                                         ensure_ascii=False), file=sys.stderr)
    return 0


# ---------------------------------------------------------------- bench

def _cmd_bench(args) -> int:
    _, eng = _load(args)
    info = eng.bench(prompt=args.prompt, max_tokens=args.max_tokens,
                     repeats=args.repeats, decode_mode=args.decode_mode,
                     gamma=args.gamma, early_threshold=args.early_threshold)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------- serve

def _split_spec(raw: str) -> tuple:
    """name=/path/model.pt 或直接 /path/model.pt（用文件名做模型名）。"""
    name, sep, path = raw.partition("=")
    if sep:
        return name, path
    base = os.path.basename(raw.rstrip("\\/"))
    return os.path.splitext(base)[0] or "default", raw


def _cmd_serve(args) -> int:
    try:
        import uvicorn
    except ImportError:
        print("需要安装服务依赖：pip install -e .[server]", file=sys.stderr)
        return 1

    from .server.app import Gate, create_app, load_entries
    from .server.rag_flow import RagFlow

    specs = [_split_spec(m) for m in args.model]
    draft_specs = {}
    if getattr(args, "draft_model", None):
        for raw in args.draft_model:
            name, path = _split_spec(raw)
            draft_specs[name] = path
    entries = load_entries(specs, _resolve_device(args.device),
                           draft_specs=draft_specs,
                           draft_slots=getattr(args, "draft_slots", None),
                           prefix_cache_size=args.prefix_cache,
                           replicas=args.replicas,
                           route_tokens=args.route_tokens)

    rag = None
    kb = (args.knowledge or "").strip()
    if kb and kb.lower() not in ("none", "off", "0"):
        if not os.path.isdir(kb):
            print(f"知识库目录不存在：{kb}", file=sys.stderr)
            return 2
        rag = RagFlow(kb, args.rag_threshold)
        print(f"[rag] 知识条目 {len(rag.kb)} 条，自动启用阈值 {args.rag_threshold}",
              flush=True)

    quotas = {}
    for raw in (getattr(args, "model_quota", None) or []):
        name, sep, value = str(raw).partition("=")
        if not sep:
            print(f"--model-quota 需要 NAME=N 形式，收到：{raw}", file=sys.stderr)
            return 2
        try:
            n = int(value)
        except ValueError:
            print(f"--model-quota 的 N 必须是整数，收到：{raw}", file=sys.stderr)
            return 2
        if n < 0:
            print(f"--model-quota 的 N 不能为负，收到：{raw}", file=sys.stderr)
            return 2
        quotas[name.strip()] = n
        if name.strip() not in entries:
            print(f"[serve] 警告：配额里指定的模型 {name.strip()} 未加载，"
                  "该配置不会生效", file=sys.stderr, flush=True)

    app = create_app(entries, Gate(args.max_queue), rag,
                     max_batch=args.max_batch, max_seq=args.max_seq,
                     batch_mode=args.batch_mode, quotas=quotas)
    print(f"[serve] http://{args.host}:{args.port}  模型={list(entries)}  "
          f"排队上限={args.max_queue}  batch={args.batch_mode}"
          f"(max_batch={args.max_batch})  prefix_cache={args.prefix_cache}  "
          f"replicas={args.replicas}  quotas={quotas or '不限'}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


# ---------------------------------------------------------------- convert

def _cmd_convert(args) -> int:
    from .convert import convert_to_dir, convert_to_pt

    if os.path.isdir(args.src):
        if not args.dst.endswith((".pt", ".pth")):
            print("目录输入时 --dst 必须是 .pt 文件路径", file=sys.stderr)
            return 2
        out = convert_to_pt(args.src, args.dst, vocab_path=args.vocab)
        print(f"[convert] 目录 -> {out}")
        return 0

    if not os.path.isfile(args.src):
        print(f"源不存在：{args.src}", file=sys.stderr)
        return 2
    payload = convert_to_dir(args.src, args.dst, vocab_path=args.vocab,
                             safetensors=args.safetensors)
    print(f"[convert] -> {args.dst}  weights={payload['weights']} "
          f"signature={payload['signature']}")
    return 0


# ---------------------------------------------------------------- export-c / deploy

def _cmd_export_c(args) -> int:
    from .export import export_header

    info = export_header(args.ckpt, args.out, vocab_path=args.vocab,
                         bits=args.bits, fp16_head=args.fp16_head)
    meta = info["meta"]
    print(f"[export-c] {info['path']}  {info['bytes'] / 1024:.1f} KB  "
          f"signature={meta['signature']}  kernel={meta['kernel_version']}")
    print(f"[export-c] vocab={meta['vocab']} layers={meta['layers']} "
          f"(blocks={meta['n_weight_blocks']}) d_inner={meta['d_inner']} "
          f"heads={meta['n_heads']}/{meta['kv_heads']} q_rank={meta['q_rank']} "
          f"bits={args.bits} fp16_head={args.fp16_head}")
    return 0


def _cmd_deploy(args) -> int:
    from .backend_c.deploy import DeployConflict, deploy, deployed_header_signature

    try:
        actions = deploy(args.header, args.target, force=args.force,
                         update_kernel=args.update_kernel)
    except DeployConflict as e:
        print(f"[deploy] 拒绝部署：\n{e}", file=sys.stderr)
        return 3
    except (RuntimeError, FileNotFoundError) as e:
        print(f"[deploy] 失败：{e}", file=sys.stderr)
        return 2
    for a in actions:
        print(f"[deploy] {a}")
    sig = deployed_header_signature(os.path.join(args.target, "helix_model_data.h"))
    if sig:
        print(f"[deploy] 已部署模型签名 signature={sig}")
    return 0


# ---------------------------------------------------------------- 入口

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cloumi-infer",
                                 description="Cloumi Helix 独立推理框架")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_chat = sub.add_parser("chat", help="交互式对话")
    _add_model_args(p_chat)
    _add_sampling_args(p_chat)
    p_chat.add_argument("--kernifer", action="store_true",
                        help="启用 Kernifer 协议词表并回放生成轨迹（需带标记的 ckpt）")
    p_chat.set_defaults(func=_cmd_chat)

    p_gen = sub.add_parser("generate", help="单条或批量生成")
    _add_model_args(p_gen)
    _add_sampling_args(p_gen)
    p_gen.add_argument("--kernifer", action="store_true",
                       help="启用 Kernifer 协议词表并把轨迹回放结果附在输出里")
    p_gen.add_argument("--prompt", default=None, help="单条 prompt")
    p_gen.add_argument("--input", default=None,
                       help="批量输入（.jsonl 或纯文本，每行一条）")
    p_gen.add_argument("--output", default=None,
                       help="批量输出 .jsonl（不填则打印到 stdout）")
    p_gen.add_argument("--stream", action="store_true", help="流式打印")
    p_gen.add_argument("--stats", action="store_true", help="打印统计信息")
    p_gen.set_defaults(func=_cmd_generate)

    p_bench = sub.add_parser("bench", help="性能基准")
    _add_model_args(p_bench)
    p_bench.add_argument("--prompt", default="你好")
    p_bench.add_argument("--max-tokens", type=int, default=64)
    p_bench.add_argument("--repeats", type=int, default=3)
    _add_decode_args(p_bench)
    p_bench.set_defaults(func=_cmd_bench)

    p_serve = sub.add_parser("serve", help="OpenAI 兼容服务 + Web 调试台")
    p_serve.add_argument("--model", action="append", required=True,
                         help="模型规格 name=path，可重复（服务端按 model 字段路由）")
    p_serve.add_argument("--draft", dest="draft_model", action="append",
                         default=None,
                         help="SilentDash 草稿规格 name=path，与 --model 的 name 对应")
    p_serve.add_argument("--draft-slots", type=int, default=None,
                         help="为未提供草稿的模型构建随机草稿（仅验证通路）")
    p_serve.add_argument("--device", default="cpu", help="cpu / cuda / auto")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--max-queue", type=int, default=8,
                         help="除执行中的 1 个外允许排队的请求数，超出返回 429")
    p_serve.add_argument("--batch-mode", choices=("serial", "batched"),
                         default="serial",
                         help="batched=后台线程连续批处理（非流式），"
                              "serial=逐条执行（默认，行为不变）")
    p_serve.add_argument("--max-batch", type=int, default=1,
                         help="连续批处理每步最多合并的序列数（仅 batched 生效）")
    p_serve.add_argument("--max-seq", type=int, default=2048,
                         help="单序列 KV 容量上限；超出即抢占（不上报空回答）")
    p_serve.add_argument("--prefix-cache", dest="prefix_cache", type=int,
                         default=16,
                         help="SSM 状态快照前缀缓存条目数（0=关闭，仅 Helix 生效；"
                              "命中统计见 /healthz）")
    p_serve.add_argument("--replicas", type=int, default=1,
                         help="同机 engine 副本数（共享权重，按前缀 hash 路由）")
    p_serve.add_argument("--route-tokens", dest="route_tokens", type=int,
                         default=64, help="前缀 hash 使用的 token 数")
    p_serve.add_argument("--model-quota", dest="model_quota", action="append",
                         default=[],
                         help="按模型限制并发请求数，NAME=N（0=不限，可重复；"
                              "超限返回 429，统计见 /metrics）")
    p_serve.add_argument("--knowledge", default=None,
                         help="知识库目录（启用 RAG）；不填则关闭")
    p_serve.add_argument("--rag-threshold", type=float, default=0.7)
    p_serve.add_argument("--log-level", default="info")
    p_serve.set_defaults(func=_cmd_serve)

    p_conv = sub.add_parser("convert", help=".pt ↔ 自描述目录")
    p_conv.add_argument("--src", required=True,
                        help=".pt 文件（导出目录）或目录（导出 .pt）")
    p_conv.add_argument("--dst", required=True, help="目标路径")
    p_conv.add_argument("--vocab", default=None, help="词表文件（默认自动查找）")
    p_conv.add_argument("--safetensors", action="store_true",
                        help="目录输出用 model.safetensors")
    p_conv.set_defaults(func=_cmd_convert)

    p_exp = sub.add_parser("export-c", help="导出 C 头文件（INT8 / INT4）")
    p_exp.add_argument("--ckpt", required=True, help=".pt 或自描述目录")
    p_exp.add_argument("--out", default=None, help="输出 .h（默认与输入同名）")
    p_exp.add_argument("--vocab", default=None, help="词表文件（默认自动查找）")
    p_exp.add_argument("--bits", type=int, default=8, choices=(4, 8))
    p_exp.add_argument("--fp16-head", action="store_true",
                       help="tok_emb/out_head 用 FP16（仅 bits=8）")
    p_exp.set_defaults(func=_cmd_export_c)

    p_dep = sub.add_parser("deploy", help="把 header 与内核部署到固件目录")
    p_dep.add_argument("--header", required=True, help="export-c 生成的 .h")
    p_dep.add_argument("--target", required=True, help="固件目录（如 Cloumi-Text-Helix）")
    p_dep.add_argument("--force", action="store_true",
                       help="允许覆盖已存在的不同 helix_model_data.h")
    p_dep.add_argument("--update-kernel", action="store_true",
                       help="允许覆盖目标侧不同的 helix_inference.h（先备份 .bak）")
    p_dep.set_defaults(func=_cmd_deploy)

    return ap


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        return args.func(args) or 0
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
