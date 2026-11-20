"""服务冒烟测试：OpenAI 兼容接口、SSE、调试字段、并发闸门。"""

import json

import torch
from fastapi.testclient import TestClient

from cloumi_infer.helix import HelixLM
from cloumi_infer.server.app import Gate, create_app, load_entries
from cloumi_infer.tokenizer import ByteVocab


def _ckpt(tmp_path):
    torch.manual_seed(0)
    m = HelixLM(vocab_size=260, embed=32, num_layers=2, max_seq=16,
                dropout=0.0, d_state=8, window=8, n_heads=2)
    ckpt = {
        "state_dict": m.state_dict(),
        "vocab_size": 260, "embed": 32, "layers": 2, "max_seq": 16,
        "d_state": 8, "window": 8, "n_heads": 2,
    }
    path = tmp_path / "model.pt"
    torch.save(ckpt, path)
    ByteVocab().save_vocab(str(path) + ".vocab.json")
    return path


def _client(tmp_path, max_queue=2):
    entries = load_entries([("tiny", str(_ckpt(tmp_path)))])
    return TestClient(create_app(entries, Gate(max_queue)))


def _body(stream=False, **kw):
    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4, "temperature": 0, "stream": stream,
    }
    body.update(kw)
    return body


def test_models_and_health(tmp_path):
    c = _client(tmp_path)
    assert c.get("/healthz").json()["status"] == "ok"
    ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
    assert ids == ["tiny"]
    assert c.get("/").status_code == 200


def test_chat_non_stream(tmp_path):
    c = _client(tmp_path)
    r = c.post("/v1/chat/completions", json=_body(debug=True))
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "chat.completion"
    assert isinstance(data["choices"][0]["message"]["content"], str)
    assert data["usage"]["total_tokens"] >= 1
    assert "steps" in data["cloumi_debug"]
    assert "tokens_per_s" in data["cloumi_debug"]
    assert data["cloumi_debug"]["decode_mode"] == "standard"


def test_decode_mode_requires_support(tmp_path):
    c = _client(tmp_path)
    r = c.post("/v1/chat/completions", json=_body(decode_mode="silent-dash"))
    assert r.status_code == 400
    assert "草稿" in r.text
    r = c.post("/v1/chat/completions", json=_body(decode_mode="early-rise"))
    assert r.status_code == 400
    assert "EarlyRise" in r.text


def test_chat_stream_matches_non_stream(tmp_path):
    c = _client(tmp_path)
    expect = c.post("/v1/chat/completions", json=_body()).json()
    expect_text = expect["choices"][0]["message"]["content"]

    text, usage, finish = "", None, None
    with c.stream("POST", "/v1/chat/completions",
                  json=_body(stream=True)) as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            delta = obj["choices"][0]["delta"].get("content")
            if delta:
                text += delta
            if obj["choices"][0]["finish_reason"]:
                finish = obj["choices"][0]["finish_reason"]
            if obj.get("usage"):
                usage = obj["usage"]
    assert text == expect_text
    assert finish in ("stop", "length")
    assert usage and usage["total_tokens"] >= 1


def test_empty_messages_rejected(tmp_path):
    c = _client(tmp_path)
    r = c.post("/v1/chat/completions", json={"messages": []})
    assert r.status_code == 400


def test_gate_rejects_when_full():
    gate = Gate(max_queue=0)
    assert gate.try_enter() is True
    assert gate.try_enter() is False
    gate.leave()
    assert gate.try_enter() is True
