"""C 后端内核（ESP32 / R329）与部署校验。

内核副本的来源、版本与 sha256 记录在 MANIFEST.json。
修改 helix_inference.h 后必须同步更新 MANIFEST.json，否则 deploy 拒绝部署。
"""

from __future__ import annotations

import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL_PATH = os.path.join(HERE, "helix_inference.h")
MANIFEST_PATH = os.path.join(HERE, "MANIFEST.json")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def kernel_info() -> dict:
    """读取 MANIFEST.json（版本 / 上游 sha256 / 本地 sha256）。"""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


def verify_kernel() -> dict:
    """校验本地内核与 MANIFEST 一致，返回 manifest。

    不一致说明内核被修改但未更新清单，此时部署会把未记录的行为带到设备上。
    """
    info = kernel_info()
    actual = sha256_file(KERNEL_PATH)
    if actual != info.get("local_sha256"):
        raise RuntimeError(
            "内核与 MANIFEST.json 不一致：\n"
            f"  文件 {KERNEL_PATH}\n"
            f"  实际 sha256 {actual}\n"
            f"  清单 sha256 {info.get('local_sha256')}\n"
            "修改内核后请更新 MANIFEST.json（local_sha256 / local_bytes / version）。"
        )
    return info
