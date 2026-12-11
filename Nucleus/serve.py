"""Cloumi 对话 Web 服务：加载 Helix 小模型，提供 /chat 接口与前端页面。

启动（在项目根 g:\\Cloumi 下，WSL 的 rocm-env python）：
    /opt/rocm-env/bin/python Nucleus/serve.py --port 8000

浏览器打开 http://localhost:8000/ 即可问答；勾选「调试输出」可查看
token 级解码过程（top-5 候选、概率、min-p 阈值、算术兜底标记等）。
"""
import os
import sys
import json
import time
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))   # Nucleus/
ROOT = os.path.dirname(HERE)                        # g:\\Cloumi
sys.path.insert(0, HERE)

from nucleus.text.helix import HelixLM
from nucleus.text.arith import try_arith
from train import load_vocab_file, generate_incremental

CKPT = os.path.join(ROOT, "models", "esp32_helix_v5_kd.pt")
DEVICE = "cpu"

DEFAULT_TEMP = 0.6
DEFAULT_MIN_P = 0.05
DEFAULT_REP_PENALTY = 1.5
MAX_GEN = 64

INDEX_PATH = os.path.join(HERE, "web", "index.html")

# 模块级单例，main() 里初始化
MODEL = None
VOCAB = None
VOCAB_SIZE = None


def build_model():
    model = HelixLM.from_checkpoint(CKPT, device=DEVICE)
    model.eval()
    vocab = load_vocab_file(CKPT + ".vocab.json")
    vocab_size = getattr(model, "vocab_size", 2200)
    return model, vocab, vocab_size


def chat(prompt, debug=False, temperature=DEFAULT_TEMP, min_p=DEFAULT_MIN_P,
         rep_penalty=DEFAULT_REP_PENALTY):
    t0 = time.time()
    # 1) 算术规则兜底（确定性计算，不浪费模型算力）
    arith = try_arith(prompt)
    if arith is not None:
        return {
            "answer": arith,
            "debug": {
                "source": "arith",
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
            },
        }
    # 2) 模型生成（增量解码，token 级调试信息）
    out, steps = generate_incremental(
        MODEL, VOCAB, VOCAB_SIZE, prompt, DEVICE,
        max_gen=MAX_GEN, temperature=temperature, rep_penalty=rep_penalty,
        min_p=min_p, ban_leading_punct=True, return_debug=True,
    )
    return {
        "answer": out,
        "debug": {
            "source": "model",
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "params": {
                "temperature": temperature,
                "min_p": min_p,
                "rep_penalty": rep_penalty,
                "max_gen": MAX_GEN,
                "ckpt": os.path.basename(CKPT),
            },
            "steps": steps,
        },
    }


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, path):
        try:
            with open(path, "rb") as f:
                body = f.read()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send_html(INDEX_PATH)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/chat":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8")
            data = json.loads(raw) if raw else {}
        except Exception as e:
            self._send_json({"error": f"bad request: {e}"}, 400)
            return
        prompt = (data.get("prompt") or "").strip()
        if not prompt:
            self._send_json({"error": "empty prompt"}, 400)
            return
        debug = bool(data.get("debug", False))
        temperature = float(data.get("temperature", DEFAULT_TEMP))
        min_p = float(data.get("min_p", DEFAULT_MIN_P))
        rep_penalty = float(data.get("rep_penalty", DEFAULT_REP_PENALTY))
        try:
            self._send_json(chat(prompt, debug, temperature, min_p, rep_penalty))
        except Exception as e:
            self._send_json({"error": f"inference failed: {e}"}, 500)

    def log_message(self, fmt, *args):
        # 保留默认访问日志，方便确认请求到达
        super().log_message(fmt, *args)


def main():
    global CKPT, MODEL, VOCAB, VOCAB_SIZE
    ap = argparse.ArgumentParser(description="Cloumi 对话 Web 服务")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ckpt", default=CKPT)
    args = ap.parse_args()
    CKPT = args.ckpt

    print(f"[Cloumi] 加载模型 {CKPT} ...")
    MODEL, VOCAB, VOCAB_SIZE = build_model()
    print(f"[Cloumi] 模型就绪 (vocab={VOCAB_SIZE})")
    print(f"[Cloumi] 服务地址: http://localhost:{args.port}/")

    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
