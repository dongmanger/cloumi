"""部署校验：把导出的 header 与 C 内核同步到固件目录，拒绝静默覆盖。

与 Nucleus/deploy_esp32.py 的硬编码 copy 不同，这里：
  1. 部署前校验本地内核与 MANIFEST.json 一致；
  2. 目标已有 helix_model_data.h 且内容不同时，必须显式 force；
  3. 目标 helix_inference.h 与本地不同（说明固件侧有未回流修改）时默认不覆盖，
     只在 update_kernel=True 时备份为 .bak 再覆盖。
"""

from __future__ import annotations

import os
import shutil
from typing import Optional

from . import KERNEL_PATH, sha256_file, verify_kernel

DATA_NAME = "helix_model_data.h"
KERNEL_NAME = "helix_inference.h"


class DeployConflict(RuntimeError):
    pass


def _diff_hint(a: str, b: str) -> str:
    return (f"  {a} sha256={sha256_file(a)} bytes={os.path.getsize(a)}\n"
            f"  {b} sha256={sha256_file(b)} bytes={os.path.getsize(b)}")


def deploy(header: str, target_dir: str, force: bool = False,
           update_kernel: bool = False) -> list:
    """返回本次动作列表（strings），便于 CLI 打印与测试断言。"""
    if not os.path.isfile(header):
        raise FileNotFoundError(f"header 不存在：{header}")
    if not os.path.isdir(target_dir):
        raise FileNotFoundError(f"目标目录不存在：{target_dir}")
    info = verify_kernel()
    actions = []

    dst_header = os.path.join(target_dir, DATA_NAME)
    if os.path.isfile(dst_header):
        if sha256_file(dst_header) == sha256_file(header):
            actions.append(f"跳过 {DATA_NAME}（内容一致）")
        elif not force:
            raise DeployConflict(
                f"目标已存在不同的 {DATA_NAME}，未覆盖。\n"
                f"{_diff_hint(dst_header, header)}\n"
                "确认要替换请加 --force（旧文件会备份为 .bak）。")
        else:
            shutil.copyfile(dst_header, dst_header + ".bak")
            shutil.copyfile(header, dst_header)
            actions.append(f"覆盖 {DATA_NAME}（旧文件备份为 {DATA_NAME}.bak）")
    else:
        shutil.copyfile(header, dst_header)
        actions.append(f"写入 {DATA_NAME}")

    dst_kernel = os.path.join(target_dir, KERNEL_NAME)
    if not os.path.isfile(dst_kernel):
        shutil.copyfile(KERNEL_PATH, dst_kernel)
        actions.append(f"写入 {KERNEL_NAME} {info.get('version')}")
    elif sha256_file(dst_kernel) == sha256_file(KERNEL_PATH):
        actions.append(f"跳过 {KERNEL_NAME}（与本地副本一致）")
    elif update_kernel:
        shutil.copyfile(dst_kernel, dst_kernel + ".bak")
        shutil.copyfile(KERNEL_PATH, dst_kernel)
        actions.append(f"覆盖 {KERNEL_NAME}（旧文件备份为 {KERNEL_NAME}.bak）")
    else:
        actions.append(f"保留目标 {KERNEL_NAME}（与本地不同，未加 --update-kernel）")

    return actions


def deployed_header_signature(path: str) -> Optional[str]:
    """从已部署 header 里读 HELIX_MODEL_SIGNATURE（用于核对部署的是哪份模型）。"""
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#define HELIX_MODEL_SIGNATURE "):
                return line.split('"')[1]
    return None
