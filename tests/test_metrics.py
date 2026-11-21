"""服务指标与按模型配额：/metrics 计数、429 归因、配额隔离。"""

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


def _client(tmp_path, names=("tiny",), gate=None, quotas=None):
    path = _ckpt(tmp_path)
    entries = load_entries([(n, str(path)) for n in names])
    return TestClient(create_app(entries, gate or Gate(2), quotas=quotas))


def _body(stream=False, model=None, **kw):
    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4, "temperature": 0, "stream": stream,
    }
    if model:
        body["model"] = model
    body.update(kw)
    return body


def _metrics(client):
    return client.get("/metrics").json()


def test_metrics_initial_zero(tmp_path):
    c = _client(tmp_path)
    data = _metrics(c)
    assert data["uptime_s"] >= 0
    m = data["models"]["tiny"]
    assert m["requests_total"] == 0
    assert m["generations"] == 0
    assert m["quota"] == 0
    assert m["replicas"] == 1
    assert "prefix_cache" in m and "last_batch_stats" in m
    assert data["gate"]["max_queue"] == 2
    assert data["batch"]["mode"] == "serial"
    assert data["totals"]["requests_total"] == 0


def test_metrics_counts_generation(tmp_path):
    c = _client(tmp_path)
    assert c.post("/v1/chat/completions", json=_body()).status_code == 200
    m = _metrics(c)["models"]["tiny"]
    assert m["requests_total"] == 1
    assert m["generations"] == 1
    assert m["streams"] == 0
    assert m["errors_total"] == 0
    assert m["rejected_total"] == 0
    assert m["queue_waits"] == 1
    assert m["tokens_out_total"] >= 1
    assert m["latency_ms_avg"] > 0


def test_metrics_counts_stream(tmp_path):
    c = _client(tmp_path)
    with c.stream("POST", "/v1/chat/completions",
                  json=_body(stream=True)) as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if line.startswith("data: ") and line[6:] == "[DONE]":
                break
    m = _metrics(c)["models"]["tiny"]
    assert m["generations"] == 1
    assert m["streams"] == 1
    assert m["tokens_out_total"] >= 1


def test_queue_rejection_counted(tmp_path):
    gate = Gate(max_queue=0)
    c = _client(tmp_path, gate=gate)
    assert gate.try_enter()  # 占满执行位
    try:
        r = c.post("/v1/chat/completions", json=_body())
    finally:
        gate.leave()
    assert r.status_code == 429
    assert "服务繁忙" in r.text
    m = _metrics(c)["models"]["tiny"]
    assert m["requests_total"] == 1
    assert m["rejected_queue"] == 1
    assert m["rejected_quota"] == 0
    assert m["generations"] == 0


def test_quota_isolation(tmp_path):
    c = _client(tmp_path, names=("a", "b"), quotas={"a": 1})
    quota = c.app.state.quota
    assert quota.try_enter("a")  # 占满 a 的配额
    try:
        r = c.post("/v1/chat/completions", json=_body(model="a"))
        assert r.status_code == 429
        assert "配额" in r.text
        assert c.post("/v1/chat/completions",
                      json=_body(model="b")).status_code == 200
    finally:
        quota.leave("a")
    assert c.post("/v1/chat/completions", json=_body(model="a")).status_code == 200

    models = _metrics(c)["models"]
    assert models["a"]["requests_total"] == 2
    assert models["a"]["rejected_quota"] == 1
    assert models["a"]["generations"] == 1
    assert models["b"]["rejected_total"] == 0
    assert models["b"]["generations"] == 1
    # 配额被拒后不能泄漏全局闸门位：b 的请求仍能执行
    assert models["b"]["queue_waits"] == 1


def test_metrics_totals_aggregate(tmp_path):
    c = _client(tmp_path, names=("a", "b"))
    for name in ("a", "b"):
        assert c.post("/v1/chat/completions",
                      json=_body(model=name)).status_code == 200
    data = _metrics(c)
    assert data["totals"]["requests_total"] == 2
    assert data["totals"]["generations"] == 2
    assert data["totals"]["tokens_out_total"] >= 2
