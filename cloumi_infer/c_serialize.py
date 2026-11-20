"""C 数组序列化工具（Nucleus 内置，摆脱对 Cloumi-Manager 的外部依赖）。"""
import numpy as np


def array_to_c_string(name, data, dtype="int8_t", progmem=True):
    """把 numpy 数组写成 C 静态数组字符串。"""
    flat = np.asarray(data).flatten()
    lines = []
    qualifier = "PROGMEM " if progmem else ""
    lines.append(f"static const {dtype} {name}[{flat.size}] {qualifier}= {{")

    line = "  "
    for val in flat:
        if dtype in ("int8_t", "int16_t", "int32_t"):
            val_str = f"{int(val)},"
        elif dtype == "float":
            val_str = f"{float(val):.6f}f,"
        else:
            val_str = f"{val},"

        if len(line) + len(val_str) > 90:
            lines.append(line)
            line = "  " + val_str
        else:
            line += val_str

    if line.strip():
        lines.append(line)

    lines.append("};")
    return "\n".join(lines)
