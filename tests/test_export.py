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
    assert info["version"] == "1.1.0"
    assert info["local_sha256"] == info["local_sha256"].lower()


def test_export_header_macros(tmp_path):
    src, _ = _ckpt(tmp_path)
    out = tmp_path / "helix_model_data.h"
    info = export_header(str(src), str(out))

    text = out.read_text(encoding="utf-8")
    assert '#define HELIX_MODEL_SIGNATURE "' in text
    assert '#define HELIX_KERNEL_VERSION "1.1.0"' in text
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
