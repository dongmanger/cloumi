"""C 导出与部署校验：宏完整性、签名、拒绝静默覆盖。"""

import os

import pytest
import torch

from cloumi_infer.backend_c import verify_kernel
from cloumi_infer.backend_c.deploy import DeployConflict, deploy
from cloumi_infer.export import export_header
from cloumi_infer.helix import HelixLM


def _ckpt(tmp_path):
    torch.manual_seed(2)
    m = HelixLM(vocab_size=260, embed=32, num_layers=2, max_seq=16,
                dropout=0.0, d_state=8, window=8, n_heads=2)
    ckpt = {
        "state_dict": m.state_dict(),
        "vocab_size": 260, "embed": 32, "layers": 2, "max_seq": 16,
        "d_state": 8, "window": 8, "n_heads": 2,
    }
    path = tmp_path / "model.pt"
    torch.save(ckpt, path)
    return path, ckpt


def test_kernel_manifest_matches():
    info = verify_kernel()
    assert info["version"] == "1.3.0"
    assert info["local_sha256"] == info["local_sha256"].lower()


def test_export_header_macros(tmp_path):
    src, _ = _ckpt(tmp_path)
    out = tmp_path / "helix_model_data.h"
    info = export_header(str(src), str(out))

    text = out.read_text(encoding="utf-8")
    assert '#define HELIX_MODEL_SIGNATURE "' in text
    assert '#define HELIX_KERNEL_VERSION "1.3.0"' in text
    assert "#define HELIX_VOCAB 260" in text
    assert "#define HELIX_D_INNER 32" in text
    assert "helix_tok_emb[260][32]" in text or "helix_tok_emb[" in text
    assert "helix_in_proj_w[HELIX_LAYERS]" in text
    assert info["bytes"] > 0
    assert len(info["meta"]["signature"]) == 16


def test_export_int4_and_fp16_head(tmp_path):
    src, _ = _ckpt(tmp_path)
    out4 = tmp_path / "q4.h"
    export_header(str(src), str(out4), bits=4)
    t4 = out4.read_text(encoding="utf-8")
    assert "#define HELIX_WEIGHT_BITS 4" in t4
    assert "helix_tok_emb_scale" in t4

    out16 = tmp_path / "fp16.h"
    export_header(str(src), str(out16), fp16_head=True)
    t16 = out16.read_text(encoding="utf-8")
    assert "#define HELIX_FP16_HEAD 1" in t16
    assert "static const uint16_t helix_tok_emb" in t16

    with pytest.raises(ValueError):
        export_header(str(src), str(tmp_path / "bad.h"), bits=4, fp16_head=True)


def _ckpt_full(tmp_path, name, **kw):
    """构造带附属结构的 checkpoint，并把结构开关写进元数据供 export 校验。"""
    torch.manual_seed(3)
    m = HelixLM(vocab_size=260, embed=32, num_layers=2, max_seq=16,
                dropout=0.0, d_state=8, window=8, n_heads=2, **kw)
    ckpt = {
        "state_dict": m.state_dict(),
        "vocab_size": 260, "embed": 32, "layers": 2, "max_seq": 16,
        "d_state": 8, "window": 8, "n_heads": 2,
    }
    for k, v in kw.items():
        ckpt[k] = list(v) if isinstance(v, tuple) else v
    path = tmp_path / name
    torch.save(ckpt, path)
    return path


def test_export_mla_moe_pfc_engram_early(tmp_path):
    """MLA + MoE/PFC + Engram + EarlyRise 必须完整导出（不再 NotImplementedError）。"""
    src = _ckpt_full(tmp_path, "full.pt", use_mla=True, kv_rank=8, kv_heads=1,
                     use_moe=True, n_experts=2, moe_top_k=1, moe_ffn_mult=2,
                     use_pfc_gate=True, use_engram=True, engram_slots=16,
                     early_exit_layers=(1,))
    out = tmp_path / "full.h"
    info = export_header(str(src), str(out))
    text = out.read_text(encoding="utf-8")

    meta = info["meta"]
    assert meta["use_moe"] and meta["use_mla"] and meta["use_pfc"]
    assert meta["use_engram"] and meta["early_layers"] == [1]

    assert "#define HELIX_KV_MODE 1" in text
    assert "#define HELIX_USE_MOE 1" in text
    assert "#define HELIX_MOE_EXPERTS 2" in text
    assert "#define HELIX_USE_PFC 1" in text
    assert "#define HELIX_USE_ENGRAM 1" in text
    assert "#define HELIX_EARLY_EXITS 1" in text
    # MLA 的潜向量投影、MoE 专家/门控、Engram 表、早退头
    assert "helix_kv_down_l0" in text and "helix_k_up_l0" in text
    assert "helix_moe_w1_w[HELIX_LAYERS][HELIX_MOE_EXPERTS]" in text
    assert "helix_moe_w1_scale_l0_e0" in text
    assert "helix_pfc_w[HELIX_LAYERS]" in text
    assert "helix_engram_table[" in text and "helix_engram_scale[" in text
    assert "helix_early_head_w[HELIX_EARLY_EXITS]" in text
    assert "helix_early_layer[HELIX_EARLY_EXITS]" in text
    # 顶层仍应为 INT8 per-tensor 专家权重
    assert "#define HELIX_WEIGHT_BITS 8" in text


def test_export_hadamard(tmp_path):
    """Hadamard 结构：无 in_proj/out_proj，导出可学习对角 + 宏。"""
    src = _ckpt_full(tmp_path, "had.pt", use_hadamard=True)
    out = tmp_path / "had.h"
    info = export_header(str(src), str(out))
    text = out.read_text(encoding="utf-8")

    assert info["meta"]["use_hadamard"]
    assert "#define HELIX_USE_HADAMARD 1" in text
    assert "helix_mix_x_d_l0" in text and "helix_out_mix_d_l0" in text
    assert "static const float helix_mix_x_d" in text
    # Hadamard 替代 out_proj：不应再导出 dense 投影指针
    assert "helix_in_proj_w[HELIX_LAYERS]" not in text
    assert "helix_out_proj_w[HELIX_LAYERS]" not in text


def test_export_rwkv_cm(tmp_path):
    """RWKV-CM 通道混合：导出 r/k/v 三组 INT8 权重。"""
    src = _ckpt_full(tmp_path, "cm.pt", use_rwkv_cm=True)
    out = tmp_path / "cm.h"
    info = export_header(str(src), str(out))
    text = out.read_text(encoding="utf-8")

    assert info["meta"]["use_rwkv_cm"]
    assert "#define HELIX_USE_RWKV_CM 1" in text
    for m in ("r", "k", "v"):
        assert f"helix_cm_{m}_w[HELIX_LAYERS]" in text
    # CM 之后仍走 out_proj
    assert "helix_out_proj_w[HELIX_LAYERS]" in text


def test_export_memory_neuromod(tmp_path):
    """显式记忆槽 + Neuromod 必须完整导出（C 端已有对应推理分支）。"""
    src = _ckpt_full(tmp_path, "mem.pt", use_memory=True, n_mem_static=8,
                     n_mem_dyn=8, mem_stride=2, n_mem_heads=2,
                     use_neuromod=True)
    out = tmp_path / "mem.h"
    info = export_header(str(src), str(out))
    text = out.read_text(encoding="utf-8")
    meta = info["meta"]

    assert meta["use_memory"] and meta["mem_static"] == 8
    assert meta["mem_dyn"] == 8 and meta["mem_heads"] == 2
    assert meta["mem_stride"] == 2
    assert meta["use_neuromod"] and meta["n_mod"] == 4

    assert "#define HELIX_USE_MEMORY 1" in text
    assert "#define HELIX_MEM_STATIC 8" in text
    assert "#define HELIX_MEM_DYN 8" in text
    assert "#define HELIX_USE_NEUROMOD 1" in text
    # 静态槽 + 动态槽的投影权重、按层指针
    assert "helix_mem_q_l0" in text and "helix_mem_sk_l0" in text
    assert "helix_mem_dv_l0" in text
    assert "helix_mem_q_w[HELIX_LAYERS]" in text
    assert "helix_mem_sk_scale[HELIX_LAYERS]" in text
    assert "helix_nd_gain_l0" in text and "helix_nd_bias_l0" in text
    assert "helix_nd_gain[HELIX_LAYERS]" in text


def test_export_rejects_msm(tmp_path):
    """MSM 的 C 端状态为 MB 级/层，必须显式拒绝并说明内存原因。"""
    src = _ckpt_full(tmp_path, "msm.pt", use_msm=True, msm_blocks=4, msm_heads=2)
    with pytest.raises(NotImplementedError, match="MSM"):
        export_header(str(src), str(tmp_path / "msm.h"))


def test_deploy_refuses_and_force_overwrites(tmp_path):
    src, _ = _ckpt(tmp_path)
    header = tmp_path / "model.h"
    export_header(str(src), str(header))
    target = tmp_path / "firmware"
    target.mkdir()

    actions = deploy(str(header), str(target))
    assert (target / "helix_model_data.h").is_file()
    assert (target / "helix_inference.h").is_file()
    assert any("写入" in a for a in actions)

    # 重复部署：内容一致，全部跳过
    again = deploy(str(header), str(target))
    assert all("跳过" in a for a in again)

    # 内容不同且未 force -> 拒绝
    other = tmp_path / "other.h"
    export_header(str(src), str(other), bits=4)
    with pytest.raises(DeployConflict):
        deploy(str(other), str(target))

    # force -> 覆盖并留下备份
    actions = deploy(str(other), str(target), force=True)
    assert (target / "helix_model_data.h.bak").is_file()
    assert any("覆盖" in a for a in actions)

    # 目标内核被本地修改 -> 默认保留
    kernel = target / "helix_inference.h"
    kernel.write_text("// local fork\n", encoding="utf-8")
    actions = deploy(str(other), str(target), force=True)
    assert any("保留目标" in a for a in actions)
    assert kernel.read_text(encoding="utf-8") == "// local fork\n"

    # 显式 update-kernel -> 覆盖并备份
    actions = deploy(str(other), str(target), force=True, update_kernel=True)
    assert (target / "helix_inference.h.bak").is_file()
    assert any("覆盖 helix_inference.h" in a for a in actions)
    from cloumi_infer.backend_c import KERNEL_PATH, sha256_file
    assert sha256_file(str(kernel)) == sha256_file(KERNEL_PATH)
