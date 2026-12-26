"""Read AISBench task progress and report the achieved client-side concurrency."""

import json
import math
from queue import Empty, Queue
import re
from threading import Thread
from time import monotonic


def concurrency_summary(details, target):
    # AISBench records a success flag for every request, but only successful
    # requests have timestamps in DefaultPerfSummarizer.
    success = details["success"]
    count = sum(bool(value) for value in success)
    starts = details.get("start_time", [])
    ends = details.get("end_time", [])
    if len(starts) != len(ends) or len(starts) not in (count, len(success)):
        raise ValueError("Inconsistent AISBench request timestamps")
    events = []
    for index, (start, end) in enumerate(zip(starts, ends)):
        if len(starts) == len(success) and not success[index]:
            continue
        start, end = float(start), float(end)
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError("Invalid AISBench request interval")
        events.extend(((start, 1), (end, -1)))

    # Match StablePerfMetricCalculator: stable sort by timestamp alone, then
    # count only start events entering the target. End events may set the end.
    active = peak = reaches = 0
    first = last = None
    for timestamp, change in sorted(events, key=lambda event: event[0]):
        active += change
        peak = max(peak, active)
        if active == target:
            if change == 1:
                reaches += 1
                if reaches == 2:
                    first = timestamp
            last = timestamp
    return {
        "target_concurrency": int(target),
        "peak_concurrency": peak,
        "peak_ratio": peak / int(target),
        "target_reaches": reaches,
        "stable_duration_s": last - first if first is not None else None,
        "successful_requests": count,
        "total_requests": len(success),
    }


def _task_counters(folder):
    # Non-debug tasks append status snapshots to JSON and periodically rewrite
    # the file. It may be empty or incomplete during a poll.
    for path in folder.glob("*/status_tmp/tmp_*.json"):
        try:
            states = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(states, list) or not states:
            continue
        state = states[-1]
        counters = state.get("other_kwargs") if isinstance(state, dict) else None
        keys = ("POST", "RECV", "FAIL", "FINISH")
        if isinstance(counters, dict) and all(isinstance(counters.get(k), int) for k in keys):
            return tuple(counters[k] for k in keys), state.get("status") in ("write cache", "finish", "error")
    return None


def monitor_output(stdout, folder):
    """Relay CLI output even while the actual inference task logs to a file."""
    messages = Queue()

    def read_stdout():
        try:
            for line in stdout:
                messages.put(line)
        finally:
            messages.put(None)

    Thread(target=read_stdout, daemon=True).start()
    previous = None
    previous_time = monotonic()
    next_poll = previous_time
    while True:
        try:
            line = messages.get(timeout=max(0, next_poll - monotonic()))
        except Empty:
            line = ""
        if line:
            yield line
        now = monotonic()
        if now >= next_poll or line is None:
            next_poll = now + 0.5
            reading = _task_counters(folder)
            if reading and reading != previous:
                counts, final = reading
                elapsed = max(now - previous_time, 1e-6)
                rates = [(a - b) / elapsed for a, b in zip(counts, previous[0])] if previous else [0] * 4
                names = ("POST", "RECV", "FAIL", "FINISH" if final else "FIN")
                yield "  ".join(f"{key}={count} ({max(0, rate):.1f}/s)"
                                for key, count, rate in zip(names, counts, rates))
                previous, previous_time = reading, now
        if line is None:
            return


WORKER_SPLIT = re.compile(r"per worker concurrency:\s*\[([0-9, ]+)\]")


def save_throughput(folder, npu_num, log):
    reports = list(folder.glob("*/performances/*/math_prompts.json"))
    if (folder / "stable_stage.json").is_file():
        reports.append(folder / "stable_stage.json")
    stages = {}
    metrics = (("Output Token Throughput", "output"), ("Total Token Throughput", "total"))
    for path in reports:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or any(not isinstance(data.get(k, {}), dict) for k, _ in metrics):
                raise ValueError("expected throughput metrics grouped by stage")
        except (OSError, ValueError) as error:
            message = f"Warning: skipping throughput report {path}: {error}"
            print(message, flush=True)
            print(message, file=log, flush=True)
            continue
        for metric, label in metrics:
            for stage, value in data.get(metric, {}).items():
                try:
                    rate = float(str(value).split()[0])
                except (ValueError, IndexError):
                    continue
                if math.isfinite(rate):
                    scores = stages.setdefault(stage, {})
                    scores[label + "_tokens_per_s"] = rate
                    scores[label + "_tokens_per_s_per_npu"] = rate / npu_num
    if stages:
        (folder / "throughput.json").write_text(
            json.dumps(dict(npu_num=npu_num, stages=stages), indent=2) + "\n", encoding="utf-8")
        for stage, scores in stages.items():
            if "output_tokens_per_s_per_npu" in scores:
                line = f"{stage} output per NPU: {scores['output_tokens_per_s_per_npu']:.4f} tokens/s"
                print(line, flush=True)
                print(line, file=log)


def finish_round(folder, args, log, returncode):
    """Keep the original AISBench result and diagnostics even when scoring failed."""
    def emit(message):
        print(message, flush=True)
        print(message, file=log, flush=True)

    path = folder / "concurrency.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        report = dict(target_concurrency=args.concurrency, peak_concurrency=None, peak_ratio=None,
                      target_reaches=None, stable_duration_s=None, successful_requests=None, total_requests=None)
        emit("Concurrency unavailable: AISBench did not provide request timestamps.")
    split = [args.concurrency] if args.debug else None
    for task_log in folder.glob("*/logs/infer/**/*.out"):
        emit(f"AISBench inference log: {task_log}")
        with task_log.open(encoding="utf-8", errors="replace") as source:
            for line in source:
                if match := WORKER_SPLIT.search(line):
                    split = [int(n) for n in match[1].split(",")]
                    emit(line.rstrip())
                elif "Failed to start worker" in line or "does not support --workers" in line:
                    emit(line.rstrip())
    report.update(requested_workers=args.workers, debug=args.debug, aisbench_exit_code=returncode,
                  per_worker_concurrency=split, allocated_workers=len(split) if split else None)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["peak_concurrency"] is not None:
        duration = report["stable_duration_s"]
        stable = "not reached" if duration is None else f"{duration:.3f}s"
        emit(f"Concurrency: peak {report['peak_concurrency']}/{args.concurrency} "
             f"({report['peak_ratio']:.2%}), target reached {report['target_reaches']} times, "
             f"stable interval {stable}, success {report['successful_requests']}/{report['total_requests']}")
        if report["peak_concurrency"] < args.concurrency:
            emit("WARNING: Below target. Check request rate, dataset size, client CPU/network and --workers.")
        elif not duration:
            emit("WARNING: No positive stable interval. Increase --data_num or check load generation.")
    if not split:
        emit("WARNING: Could not verify the worker allocation in AISBench logs.")
    elif args.workers and len(split) != args.workers:
        emit(f"WARNING: Requested {args.workers} workers, AISBench allocated {len(split)}. Check CPU limits.")
