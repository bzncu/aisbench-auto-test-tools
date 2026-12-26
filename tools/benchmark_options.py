"""Options shared with the GSM8K benchmark wrapper."""

import argparse
import math
from pathlib import Path
import sys


def add_options(parser):
    group = parser.add_argument_group("Prompt and dataset")
    group.add_argument("--same_prompt", action="store_true",
                       help="Repeat one complete prompt, including its final question.")
    group.add_argument("--dataset", help="Existing question/answer JSONL or a generated dataset.jsonl.")
    group.add_argument("--length_mean", type=int, help="Mean prompt length for Gaussian sampling.")
    group.add_argument("--length_std", type=float, help="Standard deviation in tokens (requires --length_mean).")
    group.add_argument("--length_min", type=int, help="Lower bound for uniform or clipped Gaussian lengths.")
    group.add_argument("--length_max", type=int, help="Upper bound for uniform or clipped Gaussian lengths.")

    group = parser.add_argument_group("Traffic")
    group.add_argument("--traffic_burstiness", "--burstiness", type=float,
                       help="0 for fixed intervals, 1 for Poisson, (0,1) burstier, >1 smoother.")
    group.add_argument("--ramp_up_strategy", choices=("linear", "exponential"),
                       help="Vary the request rate from start to end across requests.")
    group.add_argument("--ramp_up_start_rps", type=float, help="Initial requests/second.")
    group.add_argument("--ramp_up_end_rps", type=float, help="Final requests/second.")

    group = parser.add_argument_group("API and reporting")
    group.add_argument("--api_type", choices=("completion", "chat"),
                       help="Token ID completions (default) or text chat messages.")
    group.add_argument("--test_type", choices=("stream", "text"), default="stream",
                       help="Streaming or non-streaming responses (default: %(default)s).")
    group.add_argument("--enable_think", action="store_true", help="Enable thinking in the chat template.")
    group.add_argument("--skip_warmup", action=argparse.BooleanOptionalAction, default=True,
                       help="Skip AISBench's built-in warmup, independent of --prefix_test (default: %(default)s).")
    group.add_argument("--stable_stage", action="store_true",
                       help="Calculate both full and stable reports from the same requests.")
    group.add_argument("--npu_num", type=int, default=1, help="Device count for per-device throughput (default: 1).")
    group.add_argument("--test_accuracy", action="store_true",
                       help="Evaluate GSM8K numeric answers instead of benchmarking performance.")


def validate_options(parser, args):
    args.dataset = None if args.dataset in (None, "none") else Path(args.dataset).expanduser()
    if args.api_type is None:
        args.api_type = "chat" if args.enable_think or args.test_type == "text" else "completion"
    if args.enable_think and args.api_type != "chat":
        parser.error("--enable_think requires --api_type chat")
    if args.npu_num < 1:
        parser.error("--npu_num must be positive")
    if args.stable_stage:
        args.performance_test = "default_perf"

    if (args.length_mean is None) != (args.length_std is None):
        parser.error("--length_mean and --length_std must be provided together")
    if (args.length_min is None) != (args.length_max is None):
        parser.error("--length_min and --length_max must be provided together")
    if args.length_mean is not None and (args.length_mean < 1 or not math.isfinite(args.length_std)
                                        or args.length_std < 0):
        parser.error("--length_mean must be positive and --length_std finite and non-negative")
    if args.length_min is not None and not 1 <= args.length_min <= args.length_max:
        parser.error("Require 1 <= --length_min <= --length_max")
    if args.dataset_type == "identical":
        args.same_prompt = True
    variable = args.length_mean is not None or args.length_min is not None
    if variable and (args.dataset or args.same_prompt or args.test_accuracy):
        parser.error("Variable lengths require generated, distinct performance prompts")
    if args.same_prompt:
        if args.prefix_num != 1 or (args.repeat_rate is not None and args.ratio != 1):
            parser.error("--same_prompt requires --prefix_num 1 and --repeat_rate 100%")
        if args.dataset and not args.data_num:
            parser.error("Set --data_num to repeat the first prompt in --dataset")
        args.dataset_type, args.ratio = "prefix_cache", 1
    if args.test_accuracy and (args.dataset_type != "normal" or args.stable_stage):
        parser.error("--test_accuracy does not support prefix or stable-stage tests")
    if not (args.dataset or args.test_accuracy):
        if args.input_len is None or args.data_num is None:
            parser.error("Generated performance prompts require --input_len and --data_num")
    if args.data_num is not None and args.prefix_num > args.data_num:
        parser.error("--prefix_num must not exceed --data_num")

    for field in ("traffic_burstiness", "ramp_up_start_rps", "ramp_up_end_rps"):
        value = getattr(args, field)
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error(f"--{field} must be finite and non-negative")
    if args.ramp_up_strategy:
        if args.ramp_up_start_rps is None or not args.ramp_up_end_rps:
            parser.error("Ramp-up requires --ramp_up_start_rps and positive --ramp_up_end_rps")
        if args.ramp_up_strategy == "exponential" and not args.ramp_up_start_rps:
            parser.error("Exponential ramp-up requires positive --ramp_up_start_rps")
        if args.ramp_up_start_rps > args.ramp_up_end_rps:
            parser.error("--ramp_up_start_rps must not exceed --ramp_up_end_rps")
    elif args.ramp_up_start_rps is not None or args.ramp_up_end_rps is not None:
        parser.error("Ramp-up rates require --ramp_up_strategy")
    if (args.traffic_burstiness is not None or args.ramp_up_strategy) and args.request_rate < 0.001:
        print("Warning: AISBench ignores traffic settings for --request_rate below 0.001 RPS.", file=sys.stderr)


def traffic_config(args):
    if args.request_rate < 0.001:
        return {}
    cfg = {}
    if args.traffic_burstiness is not None:
        cfg["burstiness"] = args.traffic_burstiness
    if args.ramp_up_strategy:
        cfg.update(ramp_up_strategy=args.ramp_up_strategy, ramp_up_start_rps=args.ramp_up_start_rps,
                   ramp_up_end_rps=args.ramp_up_end_rps)
    return cfg
