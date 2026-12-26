import io
import json
import sys
from types import SimpleNamespace

import pytest

import aisbench_test as bench
import config
from tools.benchmark_runtime import concurrency_summary, monitor_output


def test_peak_below_target():
    details = {"start_time": [0] * 198, "end_time": [1] * 198, "success": [True] * 198 + [False]}
    summary = concurrency_summary(details, 296)
    assert summary["peak_concurrency"] == 198 and summary["target_reaches"] == 0
    assert summary["stable_duration_s"] is None
    assert summary["successful_requests"] == 198 and summary["total_requests"] == 199


def test_stable_interval_begins_at_second_arrival_at_target():
    details = {"start_time": [0, 1, 3, 35.22], "end_time": [2, 36, 4, 37], "success": [True] * 4}
    report = concurrency_summary(details, 2)
    assert report["peak_concurrency"] == 2
    assert report["target_reaches"] == 3
    assert report["stable_duration_s"] == pytest.approx(32.22)
    assert concurrency_summary(details, 3)["stable_duration_s"] is None


def test_single_peak_and_equal_timestamp_order():
    details = {"start_time": [0, 1, 2], "end_time": [2, 1.5, 3], "success": [True] * 3}
    assert concurrency_summary(details, 2)["target_reaches"] == 1
    assert concurrency_summary(details, 2)["stable_duration_s"] is None
    details["end_time"][2] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        concurrency_summary(details, 2)


def test_non_debug_status_file(tmp_path):
    folder = tmp_path / "timestamp" / "status_tmp"
    folder.mkdir(parents=True)
    path = folder / "tmp_test.json"
    path.write_text("[")
    assert list(monitor_output(["message"], tmp_path)) == ["message"]
    path.write_text(json.dumps([{"status": "write cache", "other_kwargs":
                                 {"POST": 4, "RECV": 4, "FAIL": 0, "FINISH": 4}}]))
    log = io.StringIO()
    bench.relay_aisbench_output(monitor_output(["done\n"], tmp_path), log)
    assert log.getvalue().count("POST=4") == 1
    assert "FINISH=4" in log.getvalue() and "done" in log.getvalue()


@pytest.mark.parametrize("name", ["__main__", "ais_bench.benchmark.tasks.openicl_api_infer"])
def test_worker_override_is_scoped_to_api_task(monkeypatch, name):
    class Model:
        pass

    registry = SimpleNamespace(register_module=lambda: lambda cls: cls)
    monkeypatch.setitem(sys.modules, "ais_bench.benchmark.registry", SimpleNamespace(MODELS=registry))
    monkeypatch.setitem(sys.modules, "ais_bench.benchmark.models",
                        SimpleNamespace(VLLMCustomAPI=Model, VLLMCustomAPIChat=Model))
    monkeypatch.delitem(sys.modules, "aisbench_math_api", raising=False)
    monkeypatch.delenv("AISBENCH_API_KEY", raising=False)
    from aisbench_math_api import MathTokenAPI

    task = type("OpenICLApiInferTask", (), {"__module__": name, "_get_workers_num": lambda self: 0})
    module = SimpleNamespace(OpenICLApiInferTask=task, WORKERS_NUM=0)
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("AISBENCH_AUTO_WORKERS", "0")
    MathTokenAPI()
    assert module.WORKERS_NUM == 0
    monkeypatch.setenv("AISBENCH_AUTO_WORKERS", "8")
    MathTokenAPI()
    assert module.WORKERS_NUM == 8
    monkeypatch.delitem(sys.modules, "aisbench_math_api")


def test_failed_stable_stage_keeps_diagnostics(monkeypatch, tmp_path):
    class Calculator:
        def _init_datas(self, perf_details, max_concurrency):
            raise ValueError("Can not find a stable stage")

    registry = SimpleNamespace(register_module=lambda: lambda cls: cls)
    monkeypatch.setitem(sys.modules, "ais_bench.benchmark.registry",
                        SimpleNamespace(PERF_METRIC_CALCULATORS=registry))
    monkeypatch.setitem(sys.modules, "ais_bench.benchmark.calculators",
                        SimpleNamespace(DefaultPerfMetricCalculator=Calculator, StablePerfMetricCalculator=Calculator))
    monkeypatch.delitem(sys.modules, "aisbench_metrics", raising=False)
    from aisbench_metrics import MathStablePerfMetricCalculator

    path = tmp_path / "concurrency.json"
    monkeypatch.setenv("AISBENCH_AUTO_SUMMARY", str(path))
    details = {"start_time": [0, 2], "end_time": [1, 3], "success": [True, True]}
    with pytest.raises(ValueError, match="stable stage"):
        MathStablePerfMetricCalculator()._init_datas(details, 2)
    assert json.loads(path.read_text())["peak_concurrency"] == 1
    monkeypatch.delitem(sys.modules, "aisbench_metrics")


@pytest.mark.parametrize("debug", [False, True])
def test_runner_and_failed_round(tmp_path, monkeypatch, debug):
    # A local CLI double writes the same task artifacts as AISBench without a GPU or inference service.
    cli = tmp_path / "cli.py"
    cli.write_text("""
import json, os, pathlib, sys
folder = pathlib.Path(sys.argv[sys.argv.index('--work-dir') + 1])
debug = '--debug' in sys.argv
assert int(os.environ['AISBENCH_AUTO_WORKERS']) == (0 if debug else 8)
if not debug:
    logs = folder / 'timestamp' / 'logs' / 'infer' / 'model'
    logs.mkdir(parents=True)
    (logs / 'dataset.out').write_text('Total concurrency: 296, per worker concurrency: ' + str([37] * 8))
data = dict(peak_concurrency=198, target_concurrency=296, target_reaches=0,
            peak_ratio=198/296, stable_duration_s=None, successful_requests=1184, total_requests=1184)
pathlib.Path(os.environ['AISBENCH_AUTO_SUMMARY']).write_text(json.dumps(data))
print('Can not find a stable stage')
sys.exit(3)
""")
    for name in list(bench.os.environ):
        if name.startswith("AISBENCH_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(bench, "aisbench_command", lambda path, env: [sys.executable, str(cli)])
    monkeypatch.setattr(bench, "get_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(config, "POD_INFO", [])
    monkeypatch.setattr(config, "LOG_DIR", "")
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "warmup.json").write_text("[[1,2]]")
    monkeypatch.setattr(bench, "run_warmups", lambda *args: None)
    monkeypatch.setattr(bench, "read_prefix_metrics", lambda url, endpoints: {url: ""})
    monkeypatch.setattr(sys, "argv", [
        "aisbench_test.py", "--input_len", "131072", "--output_len", "1024", "--data_num", "1184",
        "--concurrency", "296", "--prefix_test", "--dataset_type", "prefix_cache", "--repeat_rate", "100%",
        "--block_size", "128", "--dp", "1", "--model", "test", "--base_url", "http://localhost:8000",
        "--tokenizer_path", str(tmp_path), "--output_dir", str(tmp_path),
        *(["--debug"] if debug else ["--workers", "8"]),
    ])
    with pytest.raises(RuntimeError, match="exited with code 3"):
        bench.main()
    folder, = tmp_path.glob("*/round-1")
    summary = json.loads((folder / "concurrency.json").read_text())
    assert summary["allocated_workers"] == (1 if debug else 8)
    assert summary["per_worker_concurrency"] == ([296] if debug else [37] * 8)
    assert summary["aisbench_exit_code"] == 3
    assert "198/296" in (folder / "aisbench.log").read_text()
    assert (folder / "prefix-metrics.json").exists()
    assert "AISBENCH_AUTO_WORKERS" not in bench.os.environ
