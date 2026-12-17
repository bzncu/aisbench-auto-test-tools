#!/usr/bin/env python3
"""Run AISBench with reproducible, varied math prompts of exact token lengths."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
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
from tools.benchmark_runtime import finish_round, monitor_output
from tools.tokenizer_utils import add_tokenizer_argument


DATASET_VERSION = 1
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
    parser.add_argument("--input_len", type=int, required=True, help="Input tokens per request (required).")
    parser.add_argument("--output_len", type=int, help="Output tokens per request. Required for online tests.")
    parser.add_argument("--data_num", type=int, required=True, help="Total questions per round (required).")
    parser.add_argument("--seed", type=int, default=1, help="Sampling and request seed (default: %(default)s).")
    parser.add_argument("--concurrency", type=int, help="Maximum concurrent requests. Required for online tests.")
    parser.add_argument("--workers", type=int, default=0,
                        help="API load generator processes. 0 uses AISBench's policy (default: %(default)s).")
    parser.add_argument("--debug", action="store_true",
                        help="Use AISBench single-process debug mode (default: %(default)s).")
    parser.add_argument("--request_rate", type=float, default=0,
                        help="Requests per second. 0 uses the concurrency limit (default: %(default)s).")
    parser.add_argument("--dataset_type", choices=("normal", "prefix_cache"), default="normal",
                        help="Use prefix_cache with a positive --repeat_rate to share prefixes (default: %(default)s).")
    parser.add_argument("--repeat_rate", default="0",
                        help="Target shared fraction, e.g. 0.75 or 75%%, rounded down to KV blocks (default: %(default)s).")
    parser.add_argument("--prefix_num", type=int, default=1,
                        help="Number of shared prefix groups (default: %(default)s).")
    parser.add_argument("--prefix_test", action=argparse.BooleanOptionalAction, default=False,
                        help="Warm prefixes before round 1 and measure cache hits each round. "
                             "Requires a positive --repeat_rate (default: %(default)s).")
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
    if args.output_dir is None or args.pool is None:
        parser.error("Set OUTPUT_DIR and POOL_PATH in config.py, or pass --output_dir and --pool.")
    if args.performance_test not in PERFORMANCE_CALCULATORS:
        parser.error('DEFAULT_PERFORMANCE_TEST in config.py must be "stable_stage" or "default_perf"')
    try:
        ratio = Fraction(args.repeat_rate.removesuffix("%"))
        args.ratio = ratio / 100 if args.repeat_rate.endswith("%") else ratio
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
    if args.prefix_num > args.data_num:
        parser.error("--prefix_num must not exceed --data_num")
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


def warm_prefixes(base_url, model, warmups, ranks, *, prefill=False):
    path = "/v1/completions"
    target = f"{base_url}{path}"
    route = "with gateway routing" if ranks == [None] else f"on DP ranks {ranks}"
    print(f"Warming {len(warmups)} prefixes at {target} {route}", flush=True)
    for rank in ranks:
        for index, tokens in enumerate(warmups, 1):
            label = f"Prefix warmup {index}/{len(warmups)} at {target} ({len(tokens)} input tokens)"
            if rank is not None:
                label += f", DP rank {rank}"
            body = dict(model=model, prompt=tokens, max_tokens=1, min_tokens=1, ignore_eos=True,
                        temperature=0, add_special_tokens=False, stream=False)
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
            if actual != len(tokens):
                raise ValueError(f"{label} returned usage.prompt_tokens={actual}")
            print(f"{label} completed in {monotonic() - start:.1f}s", flush=True)


def run_warmups(base_url, model, warmups, plan):
    # Keep requests serial within each Prefill service, with parallelism only across services.
    def warm_service(item):
        target, ranks = item
        warm_prefixes(target, model, warmups, ranks, prefill=target != base_url)

    with ThreadPoolExecutor(max_workers=min(8, len(plan))) as executor:
        list(executor.map(warm_service, plan))


def mix_sources(rows, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(row)
    sources = sorted(groups)
    rng.shuffle(sources)
    for group in groups.values():
        rng.shuffle(group)
    active = deque(groups[source] for source in sources)
    while active:
        group = active.popleft()
        yield group.pop()
        if group:
            active.append(group)


def build_dataset(folder, params, tokenizer_file, pool):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    with pool.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    rng = random.Random(params["seed"])
    input_len = params["input_len"]
    block_size = params["block_size"]
    count = params["data_num"]
    prefix_num = params["prefix_num"]
    min_tail = min(128, max(1, input_len // 4))
    ratio = Fraction(params["repeat_rate"])
    prefix_len = min(int(input_len * ratio), input_len - min_tail) // block_size * block_size
    if ratio and not prefix_len:
        raise ValueError(f"Input leaves no full shared KV block of {block_size} tokens with this repeat rate")
    if prefix_num > 1 and not prefix_len:
        raise ValueError("Multiple prefixes require at least one shared KV block")

    def encode(value):
        return tokenizer.encode(value, add_special_tokens=False).ids

    pad_token = encode("\n")[-1]
    instruction = encode("Solve the following math problems. Show your step-by-step reasoning.\n\n")
    # Keep the real final question intact and give each distinct question one request.
    final_rows = []
    final_ids = set()
    tail_len = input_len - prefix_len
    for row in mix_sources(rows, rng):
        tokens = tuple(encode(f'\n\nQ: {row["question"]}\nA:'))
        if len(tokens) <= min(tail_len, 128) and tokens not in final_ids:
            final_rows.append((row, tokens))
            final_ids.add(tokens)
            if len(final_rows) == count:
                break
    if len(final_rows) != count:
        raise ValueError(f"Only {len(final_rows)} distinct questions fit the {tail_len}-token suffix; requested {count}")
    reserved = {row["question"] for row, _ in final_rows}
    exemplars = [row for row in rows if row["question"] not in reserved]

    @lru_cache(maxsize=8192)
    def exemplar_tokens(question, answer):
        return encode(f"Q: {question}\nA: {answer}\n\n")

    def context(length, start=()):
        if length <= 0:
            return []
        tokens = list(start[:length])
        skipped = 0
        for row in mix_sources(exemplars, rng):
            remaining = length - len(tokens)
            if remaining <= 8 or skipped == 96:
                break
            candidate = exemplar_tokens(row["question"], row["answer"])
            if 0 < len(candidate) <= remaining:
                tokens.extend(candidate)
                skipped = 0
            else:
                skipped += 1
        tokens.extend([pad_token] * (length - len(tokens)))
        return tokens

    prefixes = [context(prefix_len, instruction) for _ in range(prefix_num)]
    if prefix_len and len({tuple(prefix) for prefix in prefixes}) != prefix_num:
        raise ValueError("Could not construct distinct shared prefixes at this length")
    warmups = [prefix + [pad_token] for prefix in prefixes] if prefix_len else []
    with (folder / "dataset.jsonl").open("w", encoding="utf-8") as dest:
        for index, (row, question) in enumerate(final_rows):
            group = index % prefix_num
            remaining = tail_len - len(question)
            if ratio == 1:
                tail_context = [pad_token] * remaining
            else:
                tail_context = context(remaining, () if prefix_len else instruction)
            prompt = prefixes[group] + tail_context + list(question)
            record = {
                "question": json.dumps(prompt, separators=(",", ":")),
                "answer": "",
                "final_question": row["question"],
                "source": row["source"],
                "prefix_group": group,
            }
            dest.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    (folder / "warmup.json").write_text(json.dumps(warmups, separators=(",", ":")), encoding="utf-8")
    manifest = dict(params, prefix_tokens=prefix_len, distinct_final_questions=count)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def get_dataset(root, args, block_size, tokenizer_file):
    def sha256(file):
        digest = hashlib.sha256()
        with file.open("rb") as source:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    pool = args.pool.expanduser().resolve()
    if not pool.is_file():
        raise ValueError(f"Question pool missing at {pool}. Run download_datasets.py or set POOL_PATH in config.py.")
    params = {
        "version": DATASET_VERSION,
        "pool_sha256": sha256(pool),
        "tokenizer_sha256": sha256(tokenizer_file),
        "input_len": args.input_len,
        "data_num": args.data_num,
        "seed": args.seed,
        "block_size": block_size,
        "prefix_num": args.prefix_num,
        "repeat_rate": str(args.ratio),
    }
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:20]
    root.mkdir(parents=True, exist_ok=True)
    destination = root / key
    if not (destination / "manifest.json").is_file():
        stage = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=root))
        try:
            build_dataset(stage, params, tokenizer_file, pool)
            stage.chmod(0o755)
            try:
                stage.rename(destination)
            except OSError:
                if not (destination / "manifest.json").is_file():
                    raise
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    print(f"Dataset: {destination / 'dataset.jsonl'}", flush=True)
    print(
        f"{manifest['data_num']} distinct questions, {manifest['input_len']} tokens each, "
        f"{manifest['prefix_tokens']} shared tokens per prefix, KV block size {block_size}",
        flush=True,
    )
    return destination


def write_config(path, dataset, base_url, model, tokenizer_dir, args):
    calculator = PERFORMANCE_CALCULATORS[args.performance_test]
    path.write_text(f"""\
from aisbench_math_api import MathTokenAPI
from ais_bench.benchmark.datasets import CustomDataset
from ais_bench.benchmark.openicl.icl_prompt_template import PromptTemplate
from ais_bench.benchmark.openicl.icl_retriever import ZeroRetriever
from ais_bench.benchmark.openicl.icl_inferencer import GenInferencer
from aisbench_metrics import {calculator}
from ais_bench.benchmark.summarizers import DefaultPerfSummarizer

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
    type=MathTokenAPI,
    abbr='vllm-math',
    path={str(tokenizer_dir)!r},
    url={base_url!r},
    model={model!r},
    stream=True,
    request_rate={args.request_rate!r},
    batch_size={args.concurrency},
    max_out_len={args.output_len},
    generation_kwargs=dict(temperature=0, ignore_eos=True, min_tokens={args.output_len},
                           add_special_tokens=False, seed={args.seed}),
)]
summarizer = dict(
    attr='performance',
    type=DefaultPerfSummarizer,
    calculator=dict(type={calculator},
                    stats_list=['Average', 'Min', 'Max', 'Median', 'P75', 'P90', 'P99']),
)
""", encoding="utf-8")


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
        if max_model_len is not None and args.input_len + args.output_len > max_model_len:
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

    output_root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=output_root))
    log_root = args.log_dir.expanduser().resolve() / run.name if args.log_dir else run
    log_root.mkdir(parents=True, exist_ok=True)
    (run / "dataset-path.txt").write_text(str(dataset) + "\n", encoding="utf-8")
    run_config = run / "aisbench_config.py"
    write_config(run_config, dataset / "dataset.jsonl", base_url, model, tokenizer_file.parent, args)
    print(f"Results: {run}", flush=True)
    print(f"Logs: {log_root}", flush=True)
    print(f"Performance report: {args.performance_test}", flush=True)
    if args.prefix_test:
        print(f"Prefix metrics endpoints: {', '.join(endpoints)}", flush=True)
        warmups = json.loads((dataset / "warmup.json").read_text(encoding="utf-8"))
        print(f"Warmup mode: {args.prefix_warmup_mode}, targets: {plan}", flush=True)
        run_warmups(base_url, model, warmups, plan)
    for repeat in range(1, args.repeat + 1):
        result_dir = run / f"round-{repeat}"
        result_dir.mkdir()
        log_dir = log_root / result_dir.name
        log_dir.mkdir(exist_ok=True)
        before = read_prefix_metrics(base_url, endpoints) if args.prefix_test else {}
        command = [*command_prefix, str(run_config), "--mode", "perf", "--work-dir", str(result_dir),
                   "--num-warmups", "0"]
        if args.debug:
            command.append("--debug")
        env["AISBENCH_AUTO_WORKERS"] = str(args.workers if not args.debug else 0)
        env["AISBENCH_AUTO_SUMMARY"] = str(result_dir / "concurrency.json")
        with (log_dir / "aisbench.log").open("w", encoding="utf-8") as log:
            workers = 1 if args.debug else args.workers or "auto"
            settings = f"Target concurrency: {args.concurrency}, workers: {workers}, debug: {args.debug}"
            print(settings, flush=True)
            print(settings, file=log, flush=True)
            with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace") as child:
                lines = child.stdout if args.debug else monitor_output(child.stdout, result_dir)
                relay_aisbench_output(lines, log)
                returncode = child.wait()
            if args.prefix_test:
                save_prefix_metrics(result_dir, before, read_prefix_metrics(base_url, endpoints), log)
            finish_round(result_dir, args, log, returncode)
            if returncode:
                raise RuntimeError(f"AISBench exited with code {returncode}. See {log.name}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(f"Error: {error}")
