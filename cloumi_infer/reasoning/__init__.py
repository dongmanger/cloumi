"""Kernifer 协议层：控制标记词表、轨迹解析回放、受限解码运行器。"""
from .kernifer import ACTIVE, RETRACTED, STALE, SUPPRESSED, Kernifer
from .protocol import (SPECIALS, KerniferVocab, ReplayResult, TraceAction,
                       parse_answer, parse_trace, replay, trace_text)
from .runner import (KerniferRunner, ensure_kernifer_vocab, marker_whitelist,
                     with_whitelist)

__all__ = [
    "Kernifer", "ACTIVE", "RETRACTED", "STALE", "SUPPRESSED",
    "KerniferVocab", "SPECIALS", "TraceAction", "ReplayResult",
    "parse_trace", "parse_answer", "replay", "trace_text",
    "KerniferRunner", "ensure_kernifer_vocab", "marker_whitelist",
    "with_whitelist",
]
