"""Nucleus 测试 runner：一键跑核心验证脚本（正确性回归护栏）。

用法（在 g:\\Cloumi 下）：
    /opt/rocm-env/bin/python Nucleus/run_tests.py            # 快速套件（合成数据，无 checkpoint）
    /opt/rocm-env/bin/python Nucleus/run_tests.py --all      # 全套件（含 checkpoint 加载 + 融合算子 JIT）

退出码：任一测试失败则非 0（供 CI / 脚本判断）。
"""
import os
import sys
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))

# 快速套件：合成数据、纯逻辑、不依赖 checkpoint，秒级跑完
QUICK = [
    "test_incremental.py",   # 增量 step 与全量 forward 数值一致
    "test_cluster.py",       # 模型集群路由 + 双模型解码
    "test_multitier.py",     # MoE 多级存储数值一致（纯 CPU）
    "test_gearalign.py",     # GearAlign：MoE 专家重排数值一致
    "test_coldpack.py",      # ColdPack：Disk 冷专家量化打包 round-trip
    "test_tau.py",           # τScope：字节核算 + 静态瓶颈 + 逐层计时
]

# 全套件：额外加载 checkpoint + JIT 编译融合算子（首次较慢）
FULL = QUICK + [
    "verify_ssm_bwd.py",     # SSM 融合算子 backward 数值（CPU/GPU，JIT）
    "verify_helix_fused.py", # 融合算子 vs 分块 scan 对齐
    "test_e2e.py",           # 端到端：文本模型 + 代码模型 + 路由 + 增量生成
    "test_rag.py",           # RAG 检索 + 生成闭环
    "test_text_v2.py",       # 文本模型 v2 对话能力
]


def run_one(py_file):
    path = os.path.join(HERE, py_file)
    print(f"\n{'=' * 60}\n▶ {py_file}\n{'=' * 60}", flush=True)
    # 用 Nucleus 目录作 cwd，保证 `import train` / `from nucleus.text.helix import ...` 可解析
    proc = subprocess.run(
        [sys.executable, path],
        cwd=HERE,
        env={**os.environ, "PYTHONPATH": HERE},
    )
    return proc.returncode == 0


def main():
    p = argparse.ArgumentParser(description="Nucleus 测试 runner")
    p.add_argument("--all", action="store_true", help="跑全套件（含 checkpoint + 融合算子）")
    p.add_argument("--only", default="", help="只跑指定脚本（逗号分隔，如 test_cluster.py,test_multitier.py）")
    args = p.parse_args()

    if args.only:
        suite = [s.strip() for s in args.only.split(",") if s.strip()]
    else:
        suite = FULL if args.all else QUICK

    failed = []
    for name in suite:
        if not run_one(name):
            failed.append(name)

    print(f"\n{'=' * 60}")
    print(f"完成：{len(suite) - len(failed)}/{len(suite)} 通过")
    if failed:
        print("失败：" + ", ".join(failed))
        sys.exit(1)
    print("全部通过 ✅")


if __name__ == "__main__":
    main()
