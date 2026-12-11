"""deploy_esp32.py：训练完成后的 ESP32 一键部署（导出 header + 固件内核同步 + golden 验证）。

在 WSL 中运行（项目根 g:\\Cloumi 下）：
    /opt/rocm-env/bin/python Nucleus/deploy_esp32.py --ckpt models/esp32_helix_v1.pt

步骤：
  1. export_helix.py：INT8 量化导出 helix_model_data.h 到构建目录；
  2. 固件同步：helix_model_data.h + nucleus/text/helix_inference.h -> Cloumi-Text-Helix/；
  3. golden 验证：C 宿主逐 token logits 与 PyTorch INT8 参考对齐（max_abs_diff / argmax 一致率）；
  4. 闲聊 sanity：用真实词表编码 prompt，C 端自回归生成文本。
"""
import os
import re
import sys
import shutil
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FLASH_DIR = os.path.join(ROOT, "Cloumi-Text-Helix")


def run(cmd):
    print("  $ " + " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"命令失败: {' '.join(cmd)}")


def header_define(path, name):
    with open(path, encoding="utf-8") as f:
        m = re.search(rf"#define {name} (\d+)", f.read())
    if not m:
        raise SystemExit(f"header 中未找到 {name}")
    return int(m.group(1))


def main():
    p = argparse.ArgumentParser(description="ESP32 一键部署")
    p.add_argument("--ckpt", required=True, help="训练好的 checkpoint（.pt）")
    p.add_argument("--prompt", default="你好", help="闲聊 sanity 的 prompt")
    p.add_argument("--no-flash-dir", action="store_true", help="不写 Cloumi-Text-Helix（只验证）")
    args = p.parse_args()

    ckpt = os.path.abspath(args.ckpt)
    build = "/tmp/helix_build"
    shutil.rmtree(build, ignore_errors=True)
    os.makedirs(build, exist_ok=True)

    print("[1/4] 导出 INT8 header ->", build)
    run([sys.executable, os.path.join(HERE, "export_helix.py"),
         "--ckpt", ckpt, "--out", os.path.join(build, "helix_model_data.h")])

    if not args.no_flash_dir:
        print("[2/4] 固件同步 -> Cloumi-Text-Helix/")
        shutil.copy(os.path.join(build, "helix_model_data.h"),
                    os.path.join(FLASH_DIR, "helix_model_data.h"))
        shutil.copy(os.path.join(HERE, "nucleus", "text", "helix_inference.h"),
                    os.path.join(FLASH_DIR, "helix_inference.h"))
        print("  helix_model_data.h + helix_inference.h 已更新")
    else:
        print("[2/4] 跳过固件同步（--no-flash-dir）")

    print("[3/4] golden 验证（PyTorch INT8 参考 vs C 宿主）")
    shutil.copy(os.path.join(HERE, "nucleus", "text", "helix_inference.h"), build)
    run([sys.executable, os.path.join(HERE, "gen_helix_golden.py"),
         "--ckpt", ckpt, "--out-dir", build])
    host = os.path.join(build, "test_helix_host")
    run(["g++", "-O2", "-DHELIX_HOST_TEST", f"-I{build}",
         os.path.join(HERE, "test_helix_c_host.cpp"), "-o", host])
    run([host, os.path.join(build, "tokens.txt"), os.path.join(build, "c_logits.bin")])

    import numpy as np
    golden = np.fromfile(os.path.join(build, "golden_logits.bin"), dtype=np.float32)
    c_out = np.fromfile(os.path.join(build, "c_logits.bin"), dtype=np.float32)
    assert golden.shape == c_out.shape, f"形状不一致: {golden.shape} vs {c_out.shape}"
    vocab = header_define(os.path.join(build, "helix_model_data.h"), "HELIX_VOCAB")
    g2 = golden.reshape(-1, vocab)
    c2 = c_out.reshape(-1, vocab)
    max_diff = float(np.abs(g2 - c2).max())
    argmax_match = float((g2.argmax(-1) == c2.argmax(-1)).mean())
    print(f"  max_abs_diff = {max_diff:.3e}   argmax 一致率 = {argmax_match:.2%}")
    assert argmax_match == 1.0, "golden 验证失败：argmax 不一致"

    print("[4/4] 闲聊 sanity（C 端自回归生成）")
    gen = os.path.join(build, "test_helix_gen")
    run(["g++", "-O2", "-DHELIX_HOST_TEST", f"-I{build}",
         os.path.join(HERE, "test_helix_gen.cpp"), "-o", gen])
    # 用 checkpoint 词表编码 prompt（SOS + 文本 token）
    sys.path.insert(0, HERE)
    from nucleus.text.vocab import ChineseVocab, ByteVocab
    import json as _json
    vocab_path = ckpt + ".vocab.json"
    with open(vocab_path, encoding="utf-8") as f:
        meta = _json.load(f)
    vocab_ = (ByteVocab.from_vocab_file(vocab_path) if meta.get("type") == "byte"
              else ChineseVocab.from_vocab_file(vocab_path))
    toks = [2] + [t for t in vocab_.encode(args.prompt) if 0 < t < vocab_.vocab_size]
    prompt_file = os.path.join(build, "prompt_tokens.txt")
    with open(prompt_file, "w") as f:
        f.write(" ".join(map(str, toks)) + "\n")
    run([gen, prompt_file, "40"])

    print("\n部署验证完成。用 Arduino IDE 打开 Cloumi-Text-Helix/Cloumi-Text-Helix.ino 烧录即可。")


if __name__ == "__main__":
    main()
