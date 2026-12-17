"""Record concurrency before AISBench's stable-stage calculation can fail."""

import json
import os
from pathlib import Path

from ais_bench.benchmark.calculators import DefaultPerfMetricCalculator, StablePerfMetricCalculator
from ais_bench.benchmark.registry import PERF_METRIC_CALCULATORS

from tools.benchmark_runtime import concurrency_summary


class _RecordConcurrency:
    def _init_datas(self, perf_details, max_concurrency):
        destination = os.environ.get("AISBENCH_AUTO_SUMMARY")
        if destination:
            try:
                report = concurrency_summary(perf_details, max_concurrency)
                Path(destination).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            except (KeyError, TypeError, ValueError, OSError) as error:
                print(f"Cannot record request concurrency: {error}", flush=True)
        return super()._init_datas(perf_details, max_concurrency)


@PERF_METRIC_CALCULATORS.register_module()
class MathStablePerfMetricCalculator(_RecordConcurrency, StablePerfMetricCalculator):
    pass


@PERF_METRIC_CALCULATORS.register_module()
class MathDefaultPerfMetricCalculator(_RecordConcurrency, DefaultPerfMetricCalculator):
    pass
