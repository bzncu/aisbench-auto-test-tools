#!/usr/bin/env python3
"""Run AISBench with reproducible, varied math prompts of exact token lengths."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from time import monotonic
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import config
from tools.benchmark_data import get_dataset
from tools.benchmark_options import add_options, traffic_config, validate_options
from tools.benchmark_runtime import finish_round, monitor_output, save_throughput
from tools.tokenizer_utils import add_tokenizer_argument


STATUS_LOG_INTERVAL = 10
WARMUP_TIMEOUT = 600
FALLBACK_BLOCK_SIZE = 128
METRIC = re.compile(
    r'^vllm:(prefix_cache_(?:queries|hits))_total(?:\{([^}]*)\})?\s+([\d.eE+-]+)',
    re.MULTILINE,
)
ENGINE = re.compile(r'(?:^|,)\s*engine="(\d+)"')
ENGINE_METRICS = re.compile(
    r'^vllm:(?:prefix_cache_(?:queries|hits)_total|cache_config_info|num_requests_running)\{([^}]*)\}',
    re.MULTILINE,
)
BLOCK = re.compile(r'^vllm:cache_config_info\{[^}]*\bblock_size="(\d+)"', re.MULTILINE)
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
AISBENCH_PROGRESS = re.compile(r"^(?:Progress|Monitoring tasks progress):\s*\d+%\|[^|]*\|\s*\d+/\d+\s*\[[^\]]*\]")
AISBENCH_STATUS = re.compile(
    r"^POST=\d+ \([^)]*\)\s+RECV=\d+ \([^)]*\)\s+FAIL=\d+ \([^)]*\)\s+"
    r"FIN(?:ISH)?=\d+ \([^)]*\)"
)
HTTP = build_opener(ProxyHandler({}))
PERFORMANCE_CALCULATORS = {
    "stable_stage": "MathStablePerfMetricCalculator",
    "default_perf": "MathDefaultPerfMetricCalculator",
}


def service_url():
    if config.URL:
        return config.URL
    if not config.HOST_IP or not config.HOST_PORT:
        return ""
    host = config.HOST_IP.strip()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{config.HOST_PORT}"


def path_default(env_name, setting):
    if value := os.environ.get(env_name):
        return Path(value).expanduser()
    return config.project_path(setting) if setting else None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_len", type=int, help="Input tokens per generated request.")
    parser.add_argument("--output_len", type=int, help="Output tokens per request. Required for online tests.")
    parser.add_argument("--data_num", type=int, help="Requests per round (required for generated performance data).")
    parser.add_argument("--seed", type=int, default=1, help="Sampling and request seed (default: %(default)s).")
    parser.add_argument("--concurrency", type=int, help="Maximum concurrent requests. Required for online tests.")
    parser.add_argument("--workers", type=int, default=0,
                        help="API load generator processes. 0 uses AISBench's policy (default: %(default)s).")
    parser.add_argument("--debug", action="store_true",
                        help="Use AISBench single-process debug mode (default: %(default)s).")
    parser.add_argument("--request_rate", type=float, default=0,
                        help="Requests per second. 0 uses the concurrency limit (default: %(default)s).")
    parser.add_argument("--dataset_type", choices=("normal", "prefix_cache", "identical"), default="normal",
                        help="Use prefix_cache with a positive --repeat_rate to share prefixes (default: %(default)s).")
    parser.add_argument("--repeat_rate",
                        help="Target shared fraction, e.g. 0.75 or 75%%, rounded down to KV blocks (default: 0).")
    parser.add_argument("--prefix_num", type=int, default=1,
                        help="Number of shared prefix groups (default: %(default)s).")
    parser.add_argument("--prefix_test", action=argparse.BooleanOptionalAction, default=False,
                        help="Warm prefixes before round 1. Prefix modes always collect metrics. "
                             "Requires a positive --repeat_rate or --same_prompt (default: %(default)s).")
    parser.add_argument("--repeat", type=int, default=1,
                        help="Rounds reusing the dataset without clearing server caches (default: %(default)s).")
    parser.add_argument("--dp", type=int,
                        help="Warm each prefix on this many DP ranks (default: detect ranks or use gateway routing).")
    parser.add_argument("--prefix_warmup_mode", choices=("gateway", "direct"),
                        default=getattr(config, "PREFIX_WARMUP_MODE", "gateway"),
                        help="Warm via the gateway or on every Prefill endpoint (default: %(default)s).")
    parser.add_argument("--block_size", type=int,
                        help=f"KV block size in tokens (default: discover via /metrics, fallback {FALLBACK_BLOCK_SIZE}).")
    parser.add_argument("--base_url", default=os.environ.get("AISBENCH_BASE_URL") or service_url(),
                        help="Inference URL (default: AISBENCH_BASE_URL, URL or HOST_IP and HOST_PORT).")
    parser.add_argument("--model", default=os.environ.get("AISBENCH_MODEL", config.MODEL_NAME) or None,
                        help="Served model name (default: AISBENCH_MODEL, MODEL_NAME or /v1/models).")
    add_tokenizer_argument(parser)
    parser.add_argument("--performance_test", choices=PERFORMANCE_CALCULATORS,
                        default=config.DEFAULT_PERFORMANCE_TEST,
                        help="Report steady state or the full round (default: %(default)s).")
    parser.add_argument("--aisbench_path", type=Path, default=path_default("AISBENCH_PATH", config.WORK_PATH),
                        help="ais_bench executable, bin directory or source checkout (default: WORK_PATH or PATH).")
    parser.add_argument("--output_dir", type=Path, default=path_default("AISBENCH_OUTPUT_DIR", config.OUTPUT_DIR),
                        help="Root directory for run results (default: %(default)s).")
    parser.add_argument("--log_dir", type=Path, default=path_default("AISBENCH_LOG_DIR", config.LOG_DIR),
                        help="Log root (default: LOG_DIR or each round's results directory).")
    parser.add_argument("--dataset_dir", type=Path, default=path_default("AISBENCH_DATASET_DIR", config.DATASET_PATH),
                        help="Dataset cache (default: DATASET_PATH or OUTPUT_DIR/datasets).")
    parser.add_argument("--pool", type=Path, default=path_default("AISBENCH_POOL_PATH", config.POOL_PATH),
                        help="Math question pool in JSONL format (default: %(default)s).")
    parser.add_argument("--prepare_only", action="store_true",
                        help="Only generate or reuse data offline (default: %(default)s).")
    add_options(parser)
    args = parser.parse_args()
    if not args.prepare_only:
        if args.output_len is None or args.concurrency is None:
            parser.error("Online tests require --output_len and --concurrency.")
        if not args.base_url:
            parser.error("Set URL or HOST_IP and HOST_PORT in config.py, or pass --base_url.")
        try:
            parsed = urlsplit(args.base_url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.port == 0:
                parser.error("The service URL must use http:// or https:// with a valid host and port.")
        except ValueError as error:
            parser.error(f"Invalid service URL: {error}")
    if args.performance_test not in PERFORMANCE_CALCULATORS:
        parser.error('DEFAULT_PERFORMANCE_TEST in config.py must be "stable_stage" or "default_perf"')
    try:
        rate = "0" if args.repeat_rate is None else args.repeat_rate
        ratio = Fraction(rate.removesuffix("%"))
        args.ratio = ratio / 100 if rate.endswith("%") else ratio
    except (ValueError, ZeroDivisionError):
        parser.error("--repeat_rate must be a fraction in [0, 1] or a percentage in [0%, 100%]")
    if not 0 <= args.ratio <= 1:
        parser.error("--repeat_rate must be a fraction in [0, 1] or a percentage in [0%, 100%]")
    for name in ("input_len", "output_len", "data_num", "concurrency", "prefix_num", "repeat", "dp", "block_size"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name} must be positive")
    if args.request_rate < 0 or not math.isfinite(args.request_rate):
        parser.error("--request_rate must be a finite non-negative number")
    if args.workers < 0 or (args.concurrency is not None and args.workers > args.concurrency):
        parser.error("--workers must be between 0 and --concurrency")
    if args.debug and args.workers > 1:
        parser.error("--debug runs a single process and cannot be used with --workers greater than 1")
    if args.prefix_warmup_mode not in ("gateway", "direct"):
        parser.error('PREFIX_WARMUP_MODE must be "gateway" or "direct"')
    validate_options(parser, args)
    if args.output_dir is None or (args.pool is None and not args.dataset):
        parser.error("Set OUTPUT_DIR and POOL_PATH in config.py, or pass --output_dir and --pool.")
    if args.dataset_type == "normal" and (args.ratio or args.prefix_test or args.prefix_num != 1):
        parser.error("Prefix options require --dataset_type prefix_cache")
    if args.prefix_test and not args.ratio:
        parser.error("--prefix_test requires a positive --repeat_rate")
    return args


def request(base_url, path, payload=None, rank=None, timeout=15, *, use_api_key=True, prefill=False):
    headers = {"Content-Type": "application/json"}
    key = (os.environ.get("AISBENCH_PREFILL_API_KEY") if prefill
           else os.environ.get("AISBENCH_API_KEY", config.API_KEY))
    if use_api_key and key:
        headers["Authorization"] = f"Bearer {key}"
    if rank is not None:
        headers["X-data-parallel-rank"] = str(rank)
    data = None if payload is None else json.dumps(payload).encode()
    with HTTP.open(Request(base_url.rstrip("/") + path, data=data, headers=headers), timeout=timeout) as response:
        return response.read().decode()


def read_metrics(base_url, *, use_api_key=True):
    try:
        return request(base_url, "/metrics", use_api_key=use_api_key)
    except (URLError, TimeoutError, OSError) as error:
        print(f"Cannot read {base_url}/metrics: {error}", flush=True)
        return ""


def endpoint_url(entry):
    endpoint = entry.strip().rstrip("/")
    if "://" not in endpoint:
        endpoint = f"http://{endpoint}"
    url = urlsplit(endpoint)
    if (url.scheme not in ("http", "https") or not url.hostname or url.port == 0
            or url.username is not None or url.query or url.fragment):
        raise ValueError("Invalid Prefill endpoint. Use host:port or an HTTP(S) base URL.")
    return endpoint


def prefix_metrics_endpoints(base_url):
    urls = [endpoint_url(entry) for entry in config.POD_INFO if entry.strip()]
    return list(dict.fromkeys(urls)) or [base_url]


def read_prefix_metrics(base_url, endpoints):
    def read(url):
        return read_metrics(url, use_api_key=(url == base_url))

    if len(endpoints) == 1:
        return {endpoints[0]: read(endpoints[0])}
    with ThreadPoolExecutor(max_workers=min(8, len(endpoints))) as executor:
        return dict(zip(endpoints, executor.map(read, endpoints)))


def warmup_plan(args, base_url, endpoints, metrics):
    direct = args.prefix_warmup_mode == "direct"
    targets = endpoints if direct else [base_url]
    overrides = getattr(config, "PREFILL_WARMUP_URLS", [])
    if direct and overrides:
        if len(overrides) != len(endpoints) or len(config.POD_INFO) != len(endpoints):
            raise ValueError("PREFILL_WARMUP_URLS must match POD_INFO one-to-one, in the same order")
        targets = [endpoint_url(url) for url in overrides]
    targets = [url.removesuffix("/v1") for url in targets]
    if len(set(targets)) != len(targets):
        raise ValueError("Each Prefill service needs a distinct warmup URL")

    plan = []
    for target, endpoint in zip(targets, endpoints):
        if args.dp:
            ranks = list(range(args.dp))
        elif not direct and endpoints != [base_url]:
            ranks = [None]
        else:
            ranks = sorted({
                int(match.group(1))
                for labels in ENGINE_METRICS.findall(metrics.get(endpoint, ""))
                if (match := ENGINE.search(labels))
            })
            if not ranks:
                print(f"No DP ranks found at {endpoint}/metrics. Warming rank 0 only. "
                      "Set --dp for multiple ranks.", flush=True)
                ranks = [0]
        plan.append((target, ranks))
    return plan


def warm_prefixes(base_url, model, warmups, ranks, *, prefill=False, enable_think=False):
    chat = isinstance(warmups[0], str)
    path = "/v1/chat/completions" if chat else "/v1/completions"
    target = f"{base_url}{path}"
    route = "with gateway routing" if ranks == [None] else f"on DP ranks {ranks}"
    print(f"Warming {len(warmups)} prefixes at {target} {route}", flush=True)
    for rank in ranks:
        for index, tokens in enumerate(warmups, 1):
            unit = "characters" if chat else "tokens"
            label = f"Prefix warmup {index}/{len(warmups)} at {target} ({len(tokens)} input {unit})"
            if rank is not None:
                label += f", DP rank {rank}"
            body = dict(model=model, max_tokens=1, min_tokens=1, ignore_eos=True, temperature=0, stream=False)
            if chat:
                body["messages"] = [dict(role="user", content=tokens)]
                if enable_think:
                    body["chat_template_kwargs"] = dict(enable_thinking=True)
            else:
                body.update(prompt=tokens, add_special_tokens=False)
            start = monotonic()
            try:
                result = json.loads(request(base_url, path, body, rank=rank, timeout=WARMUP_TIMEOUT,
                                            prefill=prefill))
            except (OSError, ValueError) as error:
                hint = (" Check PREFILL_WARMUP_URLS or use --prefix_warmup_mode gateway "
                        "if Prefill does not support standalone completions." if prefill else "")
                raise RuntimeError(
                    f"{label} failed after {monotonic() - start:.1f}s "
                    f"(socket timeout {WARMUP_TIMEOUT}s): {error}. Benchmark did not start.{hint}"
                ) from error
            usage = result.get("usage") if isinstance(result, dict) else None
            actual = usage.get("prompt_tokens") if isinstance(usage, dict) else None
            if not isinstance(actual, int) or actual < 1 or (not chat and actual != len(tokens)):
                raise ValueError(f"{label} returned usage.prompt_tokens={actual}")
            print(f"{label} completed in {monotonic() - start:.1f}s", flush=True)


def run_warmups(base_url, model, warmups, plan, enable_think=False):
    if not warmups:
        raise ValueError("No shared prefix available for warmup")
    # Keep requests serial within each Prefill service, with parallelism only across services.
    def warm_service(item):
        target, ranks = item
        warm_prefixes(target, model, warmups, ranks, prefill=target != base_url, enable_think=enable_think)

    with ThreadPoolExecutor(max_workers=min(8, len(plan))) as executor:
        list(executor.map(warm_service, plan))


def write_config(path, dataset, base_url, model, tokenizer_dir, args):
    calculator = PERFORMANCE_CALCULATORS[args.performance_test]
    if args.stable_stage:
        calculator = "MathCombinedPerfMetricCalculator"
    api = "MathChatAPI" if args.api_type == "chat" else "MathTokenAPI"
    generation = dict(temperature=0, ignore_eos=True, min_tokens=args.output_len, seed=args.seed)
    if args.test_accuracy:
        generation = dict(temperature=0.6, top_p=0.95, seed=args.seed)
    if args.api_type == "completion":
        generation["add_special_tokens"] = False
    if args.enable_think:
        generation["chat_template_kwargs"] = dict(enable_thinking=True)
    traffic = traffic_config(args)
    traffic_line = f"    traffic_cfg={traffic!r},\n" if traffic else ""
    path.write_text(f"""\
from aisbench_math_api import {api}
from ais_bench.benchmark.datasets import CustomDataset
from ais_bench.benchmark.openicl.icl_prompt_template import PromptTemplate
from ais_bench.benchmark.openicl.icl_retriever import ZeroRetriever
from ais_bench.benchmark.openicl.icl_inferencer import GenInferencer

datasets = [dict(
    abbr='math_prompts',
    type=CustomDataset,
    path={str(dataset)!r},
    meta_path='',
    reader_cfg=dict(input_columns=['question'], output_column='answer'),
    infer_cfg=dict(
        prompt_template=dict(type=PromptTemplate, template='{{question}}'),
        retriever=dict(type=ZeroRetriever),
        inferencer=dict(type=GenInferencer),
    ),
)]
models = [dict(
    attr='service',
    type={api},
    abbr='vllm-math',
    path={str(tokenizer_dir)!r},
    url={base_url!r},
    model={model!r},
    stream={args.test_type == 'stream'!r},
    request_rate={args.request_rate!r},
{traffic_line}    batch_size={args.concurrency},
    max_out_len={args.output_len},
    generation_kwargs={generation!r},
)]
""" + report_config(args.test_accuracy, calculator), encoding="utf-8")


def report_config(accuracy, calculator):
    if accuracy:
        return """
from ais_bench.benchmark.datasets import Gsm8kEvaluator, gsm8k_postprocess
datasets[0]['eval_cfg'] = dict(evaluator=dict(type=Gsm8kEvaluator), pred_role='BOT',
                              pred_postprocessor=dict(type=gsm8k_postprocess))
"""
    return f"""
from aisbench_metrics import {calculator}
from ais_bench.benchmark.summarizers import DefaultPerfSummarizer
summarizer = dict(
    attr='performance',
    type=DefaultPerfSummarizer,
    calculator=dict(type={calculator},
                    stats_list=['Average', 'Min', 'Max', 'Median', 'P75', 'P90', 'P99']),
)
"""


def prefix_delta(before, after):
    def counters(text):
        return {(metric, labels): int(float(value)) for metric, labels, value in METRIC.findall(text)}

    previous, current = counters(before), counters(after)
    if {metric for metric, _ in previous} != {"prefix_cache_queries", "prefix_cache_hits"}:
        raise ValueError("missing prefix counters")
    if previous.keys() != current.keys():
        raise ValueError("prefix counters or labels changed")
    deltas = defaultdict(int)
    for key, value in current.items():
        delta = value - previous[key]
        if delta < 0:
            raise ValueError("prefix counters reset")
        deltas[key[0]] += delta
    return deltas["prefix_cache_queries"], deltas["prefix_cache_hits"]


def save_prefix_metrics(run, before, after, log=None):
    def report_line(line):
        print(line, flush=True)
        if log:
            print(line, file=log, flush=True)

    def stats(queries, hits):
        return {"queried_tokens": queries, "cached_tokens": hits, "hit_rate": hits / queries if queries else None}

    for phase, snapshot in (("before", before), ("after", after)):
        text = "\n".join(f"# Metrics from {url}/metrics\n{body}" for url, body in snapshot.items())
        (run / f"metrics-{phase}.prom").write_text(text, encoding="utf-8")

    details = {}
    total_queries = total_hits = 0
    complete = True
    for url, body in before.items():
        try:
            queries, hits = prefix_delta(body, after.get(url, ""))
        except (ValueError, OverflowError) as error:
            complete = False
            details[url] = dict(stats(None, None), error=str(error))
            report_line(f"Prefix cache [{url}] unavailable: {error}")
            continue
        details[url] = stats(queries, hits)
        total_queries += queries
        total_hits += hits
        rate = f"{hits / queries:.2%}" if queries else "no queries"
        report_line(f"Prefix cache [{url}]: {hits}/{queries} tokens ({rate})")
    report = stats(total_queries, total_hits) if complete else stats(None, None)
    report.update(metrics_endpoints=list(before), by_endpoint=details)
    (run / "prefix-metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not complete:
        report_line("Prefix cache total unavailable: incomplete endpoint counters")
    elif total_queries:
        report_line(f"Prefix cache: {total_hits}/{total_queries} tokens ({total_hits / total_queries:.2%})")


def relay_aisbench_output(lines, log):
    interactive = sys.stdout.isatty()
    visible_width = 0
    latest_status = logged_status = None
    next_snapshot = 0.0
    for raw in lines:
        line = ANSI_ESCAPE.sub("", raw).rstrip()
        if progress := AISBENCH_PROGRESS.match(line):
            line = line[progress.end():].lstrip()
        if status := AISBENCH_STATUS.match(line):
            snapshot = status.group()
            final = " FINISH=" in snapshot
            if interactive and (snapshot != latest_status or not (visible_width or final)):
                print(f"\r{snapshot:<{visible_width}}", end="\n" if final else "", flush=True)
                visible_width = 0 if final else max(visible_width, len(snapshot))
            latest_status = snapshot
            now = monotonic()
            if snapshot != logged_status and (final or now >= next_snapshot):
                if not interactive:
                    print(snapshot, flush=True)
                print(snapshot, file=log, flush=True)
                logged_status = snapshot
                next_snapshot = now + STATUS_LOG_INTERVAL
            line = line[status.end():].lstrip()
        if line:
            if visible_width:
                print("\r" + " " * visible_width + "\r", end="", flush=True)
                visible_width = 0
            print(line, flush=True)
            print(line, file=log, flush=True)
    if visible_width:
        print(flush=True)
    if latest_status is not None and latest_status != logged_status:
        if not interactive:
            print(latest_status, flush=True)
        print(latest_status, file=log, flush=True)


def aisbench_command(path, env):
    paths = [str(config.ROOT)]
    if path is None:
        executable = shutil.which("ais_bench")
        if not executable:
            raise ValueError("Cannot find ais_bench on PATH. Set WORK_PATH in config.py or pass --aisbench_path.")
        command = [executable]
    else:
        path = path.expanduser().resolve()
        if (path / "ais_bench/benchmark/cli/main.py").is_file():
            paths.append(str(path))
            command = [sys.executable, "-m", "ais_bench.benchmark.cli.main"]
        else:
            executable = shutil.which("ais_bench", path=str(path)) if path.is_dir() else shutil.which(str(path))
            if not executable:
                raise ValueError(f"Invalid AISBench path: {path}. Check WORK_PATH or --aisbench_path.")
            command = [executable]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if config.API_KEY:
        env.setdefault("AISBENCH_API_KEY", config.API_KEY)
    return command


def main():
    args = parse_args()
    env = os.environ.copy()
    if not args.prepare_only:
        command_prefix = aisbench_command(args.aisbench_path, env)
    base_url = args.base_url.rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]
    endpoints = prefix_metrics_endpoints(base_url)
    metrics = {}
    discover_block = args.block_size is None
    discover_ranks = (args.prefix_test and args.dp is None
                      and (args.prefix_warmup_mode == "direct" or endpoints == [base_url]))
    if not args.prepare_only and (discover_block or discover_ranks):
        metrics = read_prefix_metrics(base_url, endpoints)
    blocks = {int(block) for body in metrics.values() for block in BLOCK.findall(body)}
    if not args.block_size and len(blocks) > 1:
        raise ValueError(f"Several KV block sizes found in /metrics: {sorted(blocks)}; specify --block_size")
    block_size = args.block_size or next(iter(blocks), FALLBACK_BLOCK_SIZE)
    if args.prefix_test and not args.prepare_only:
        plan = warmup_plan(args, base_url, endpoints, metrics)
    model = args.model
    max_model_len = None
    tokenizer_path = args.tokenizer_path
    if not args.prepare_only and (not model or not tokenizer_path):
        served = json.loads(request(base_url, "/v1/models", timeout=10))["data"]
        selected = next((item for item in served if not model or item["id"] == model), None)
        if selected is None:
            raise ValueError(f"No matching model returned by {base_url}/v1/models")
        model = selected["id"]
        reported_root = Path(selected.get("root") or model)
        if not tokenizer_path and (reported_root / "tokenizer.json").is_file():
            tokenizer_path = reported_root
        max_model_len = selected.get("max_model_len")
        if (max_model_len is not None and not args.dataset and not args.test_accuracy
                and args.length_mean is None and args.length_min is None
                and args.input_len + args.output_len > max_model_len):
            raise ValueError(f"Input plus output exceeds the server's max_model_len of {max_model_len}")
    if not tokenizer_path:
        raise ValueError("Set MODEL_PATH in config.py, AISBENCH_TOKENIZER_PATH or --tokenizer_path.")
    tokenizer_file = tokenizer_path.expanduser().resolve()
    if tokenizer_file.is_dir():
        tokenizer_file /= "tokenizer.json"
    if not tokenizer_file.is_file():
        raise ValueError(f"Cannot find tokenizer.json at {tokenizer_file}. Check MODEL_PATH or --tokenizer_path.")
    output_root = args.output_dir.expanduser().resolve()
    dataset_root = (args.dataset_dir or output_root / "datasets").expanduser().resolve()
    dataset = get_dataset(dataset_root, args, block_size, tokenizer_file)
    if args.prepare_only:
        return
    if max_model_len is not None:
        manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("max_input_tokens", args.input_len) + args.output_len > max_model_len:
            raise ValueError(f"Input plus output exceeds the server's max_model_len of {max_model_len}")

    output_root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=output_root))
    log_root = args.log_dir.expanduser().resolve() / run.name if args.log_dir else run
    log_root.mkdir(parents=True, exist_ok=True)
    (run / "dataset-path.txt").write_text(str(dataset) + "\n", encoding="utf-8")
    run_config = run / "aisbench_config.py"
    write_config(run_config, dataset / "dataset.jsonl", base_url, model, tokenizer_file.parent, args)
    print(f"Results: {run}", flush=True)
    print(f"Logs: {log_root}", flush=True)
    report = "default_perf + stable_stage" if args.stable_stage else args.performance_test
    print("GSM8K accuracy" if args.test_accuracy else f"Performance report: {report}", flush=True)
    collect = args.dataset_type == "prefix_cache"
    if collect:
        print(f"Prefix metrics endpoints: {', '.join(endpoints)}", flush=True)
    if args.prefix_test:
        warmups = json.loads((dataset / "warmup.json").read_text(encoding="utf-8"))
        print(f"Warmup mode: {args.prefix_warmup_mode}, targets: {plan}", flush=True)
        run_warmups(base_url, model, warmups, plan, args.enable_think)
    for repeat in range(1, args.repeat + 1):
        result_dir = run / f"round-{repeat}"
        result_dir.mkdir()
        log_dir = log_root / result_dir.name
        log_dir.mkdir(exist_ok=True)
        before = read_prefix_metrics(base_url, endpoints) if collect else {}
        command = [*command_prefix, str(run_config), "--work-dir", str(result_dir)]
        command.extend(["--dump-eval-details"] if args.test_accuracy else ["--mode", "perf"])
        if args.skip_warmup:
            command.extend(["--num-warmups", "0"])
        if args.debug:
            command.append("--debug")
        env["AISBENCH_AUTO_WORKERS"] = str(args.workers if not args.debug else 0)
        env["AISBENCH_AUTO_SUMMARY"] = str(result_dir / "concurrency.json")
        with (log_dir / "aisbench.log").open("w", encoding="utf-8") as log:
            workers = 1 if args.debug else args.workers or "auto"
            settings = (f"Target concurrency: {args.concurrency}, workers: {workers}, debug: {args.debug}, "
                        f"request_rate: {args.request_rate}, traffic_cfg: {traffic_config(args)}")
            print(settings, flush=True)
            print(settings, file=log, flush=True)
            with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace") as child:
                lines = child.stdout if args.debug else monitor_output(child.stdout, result_dir)
                relay_aisbench_output(lines, log)
                returncode = child.wait()
            if collect:
                save_prefix_metrics(result_dir, before, read_prefix_metrics(base_url, endpoints), log)
            if not args.test_accuracy:
                finish_round(result_dir, args, log, returncode)
                save_throughput(result_dir, args.npu_num, log)
            if returncode:
                raise RuntimeError(f"AISBench exited with code {returncode}. See {log.name}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(f"Error: {error}")
