from collections import Counter
import io
import json
from types import SimpleNamespace

import pytest

import aisbench_test as bench
import config


GATEWAY = "http://gateway:8000"
PODS = ["http://prefill-a:8000", "http://prefill-b:8000"]


def metrics(queries, hits, engine=0):
    return (f'vllm:prefix_cache_queries_total{{engine="{engine}"}} {queries}\n'
            f'vllm:prefix_cache_hits_total{{engine="{engine}"}} {hits}\n')


@pytest.fixture
def pods(monkeypatch):
    monkeypatch.setattr(config, "POD_INFO", ["prefill-a:8000", "http://prefill-b:8000/"])
    monkeypatch.setattr(config, "PREFILL_WARMUP_URLS", [])
    return bench.prefix_metrics_endpoints(GATEWAY)


def test_gateway_does_not_route_to_metrics_endpoints(pods):
    args = SimpleNamespace(prefix_warmup_mode="gateway", dp=None)
    assert bench.warmup_plan(args, GATEWAY, pods, {}) == [(GATEWAY, [None])]
    args.dp = 2
    assert bench.warmup_plan(args, GATEWAY, pods, {}) == [(GATEWAY, [0, 1])]


def test_cold_prefill_discovers_ranks_before_prefix_queries(pods):
    args = SimpleNamespace(prefix_warmup_mode="direct", dp=None)
    body = ('vllm:cache_config_info{block_size="128", engine="0"} 1\n'
            'vllm:num_requests_running{engine="1"} 0\n')
    plan = bench.warmup_plan(args, GATEWAY, pods, {pods[0]: body, pods[1]: ""})
    assert plan == [(pods[0], [0, 1]), (pods[1], [0])]


@pytest.mark.parametrize("prefix_count", [1, 8])
def test_direct_warms_every_prefix_on_every_discovered_rank(monkeypatch, pods, prefix_count):
    args = SimpleNamespace(prefix_warmup_mode="direct", dp=None)
    snapshots = {pods[0]: metrics(1, 0) + metrics(1, 0, 1), pods[1]: metrics(1, 0, 3)}
    plan = bench.warmup_plan(args, GATEWAY, pods, snapshots)
    assert plan == [(PODS[0], [0, 1]), (PODS[1], [3])]
    requests = []

    def receive(request, timeout):
        data = json.loads(request.data)
        assert request.get_header("Authorization") is None
        assert data["max_tokens"] == 1 and data["stream"] is False
        requests.append((request.full_url, int(request.get_header("X-data-parallel-rank")), data["prompt"][0]))
        return io.BytesIO(b'{"usage":{"prompt_tokens":2}}')

    monkeypatch.setenv("AISBENCH_API_KEY", "gateway-only")
    monkeypatch.delenv("AISBENCH_PREFILL_API_KEY", raising=False)
    monkeypatch.setattr(bench.HTTP, "open", receive)
    bench.run_warmups(GATEWAY, "test", [[i, 0] for i in range(prefix_count)], plan)
    assert Counter(requests) == Counter(
        (url + "/v1/completions", rank, i)
        for url, ranks in plan for rank in ranks for i in range(prefix_count)
    )


def test_direct_override_and_key(monkeypatch, pods):
    args = SimpleNamespace(prefix_warmup_mode="direct", dp=2)
    monkeypatch.setattr(config, "PREFILL_WARMUP_URLS", ["prefill-a:9000/v1", "prefill-b:9000"])
    plan = bench.warmup_plan(args, GATEWAY, pods, {})
    assert plan == [("http://prefill-a:9000", [0, 1]), ("http://prefill-b:9000", [0, 1])]
    monkeypatch.setenv("AISBENCH_PREFILL_API_KEY", "prefill-only")
    monkeypatch.setenv("AISBENCH_API_KEY", "gateway-only")

    def receive(request, timeout):
        assert request.get_header("Authorization") == "Bearer prefill-only"
        return io.BytesIO(b'{"usage":{"prompt_tokens":1}}')

    monkeypatch.setattr(bench.HTTP, "open", receive)
    bench.run_warmups(GATEWAY, "test", [[1]], plan)
    monkeypatch.setattr(config, "PREFILL_WARMUP_URLS", ["prefill-a:9000"])
    with pytest.raises(ValueError, match="one-to-one"):
        bench.warmup_plan(args, GATEWAY, pods, {})


def test_direct_unavailable_does_not_fall_back(monkeypatch, pods):
    def fail(url, *args, **kwargs):
        assert url in pods
        raise OSError("connection refused")

    monkeypatch.setattr(bench, "request", fail)
    with pytest.raises(RuntimeError, match="Benchmark did not start"):
        bench.run_warmups(GATEWAY, "test", [[1]], [(url, [0]) for url in pods])


def test_weighted_metrics_and_missing_counters(tmp_path, pods):
    a, b = pods
    baseline = {a: metrics(10, 5), b: metrics(3, 1)}
    snapshot = {a: metrics(110, 85), b: metrics(303, 301)}
    bench.save_prefix_metrics(tmp_path, baseline, snapshot)
    path = tmp_path / "prefix-metrics.json"
    data = json.loads(path.read_text())
    assert data["hit_rate"] == 380 / 400
    assert data["by_endpoint"][a]["hit_rate"] == 0.8
    assert data["by_endpoint"][b]["hit_rate"] == 1.0
    for problem in ("", metrics(1, 0), metrics(3, 1, 1)):
        snapshot[b] = problem
        bench.save_prefix_metrics(tmp_path, baseline, snapshot)
        data = json.loads(path.read_text())
        assert data["hit_rate"] is None and data["queried_tokens"] is None
        assert data["by_endpoint"][a]["hit_rate"] == 0.8
        assert data["by_endpoint"][b]["error"]
    bench.save_prefix_metrics(tmp_path, baseline, baseline)
    data = json.loads(path.read_text())
    assert data["queried_tokens"] == 0 and data["hit_rate"] is None
    assert "error" not in data["by_endpoint"][b]
