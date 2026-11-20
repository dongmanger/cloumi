"""算术查表兜底（Engram 思路）：事实性算术不经过模型生成，规则拦截直接返回。

蒸馏得到的小模型对「1+1=2」这类事实性算术学不牢：teacher 自己不会算，
蒸馏的 KL 项（权重是 CE 的 8 倍，T=4 时）会把 teacher 的错误算术分布灌给学生。
与其在训练里硬塞，不如在推理前用规则查表兜底——命中即返回完整句，未命中交回模型。

覆盖：X加Y / X减Y / X乘Y / X除以Y（=几 / =多少），数字支持阿拉伯 0-99 与中文。
"""
import re

_CN = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
       "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}

# 运算符顺序：多字在前，避免「乘以」被「乘」、「除以」被「除」抢先匹配；
# 同时兼容符号形式（+ - * × ÷，与训练数据里的「1+1等于多少」一致）。
_PAT = re.compile(
    r"([0-9]+|[一二两三四五六七八九十]+)"
    r"\s*(乘以|除以|\+|\-|\*|×|÷|加|减|乘|除)\s*"
    r"([0-9]+|[一二两三四五六七八九十]+)"
    r"\s*(?:等于|等於|是|得)\s*(?:几|多少)"
)


def _parse_num(s):
    """解析阿拉伯或中文数字（0-99）。失败返回 None。"""
    s = s.strip()
    if s.isdigit():
        return int(s)
    if not s:
        return None
    if "十" in s:
        a, _, b = s.partition("十")
        tens = _CN.get(a, 1) if a else 1
        ones = _CN.get(b, 0) if b else 0
        if a and a not in _CN:
            return None
        if b and b not in _CN:
            return None
        return tens * 10 + ones
    return _CN.get(s)


def try_arith(query):
    """匹配算术问题并返回完整句答案；未命中返回 None。

    例：try_arith("1加1等于几") -> "1加1等于2。"
        try_arith("七除以二等于多少") -> "7除以2等于3余1。"
    """
    if not isinstance(query, str):
        return None
    m = _PAT.search(query.strip())
    if not m:
        return None
    a, op, b = _parse_num(m.group(1)), m.group(2), _parse_num(m.group(3))
    if a is None or b is None:
        return None

    if op in ("加", "+"):
        return f"{a}加{b}等于{a + b}。"
    if op in ("减", "-"):
        return f"{a}减{b}等于{a - b}。"
    if op in ("乘", "乘以", "*", "×"):
        return f"{a}乘{b}等于{a * b}。"
    # 除 / 除以
    if b == 0:
        return None
    q, r = divmod(a, b)
    if r == 0:
        return f"{a}除以{b}等于{q}。"
    return f"{a}除以{b}等于{q}余{r}。"
