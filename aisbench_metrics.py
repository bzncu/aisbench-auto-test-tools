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


@PERF_METRIC_CALCULATORS.register_module()
class MathCombinedPerfMetricCalculator(MathDefaultPerfMetricCalculator):
    """Compute the optional stable report without replaying or replacing the full run."""

    def _init_datas(self, perf_details, max_concurrency):
        super()._init_datas(perf_details, max_concurrency)
        folder = Path(os.environ["AISBENCH_AUTO_SUMMARY"]).parent
        try:
            stable = StablePerfMetricCalculator()
            stable._init_datas(perf_details, max_concurrency)
            stable.calculate()
            stable.save_performance(str(folder / "stable_stage.csv"))
            (folder / "stable_stage.json").write_text(
                json.dumps(stable.get_common_res(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception as error:
            # The optional calculator can fail before producing any results, e.g. no steady interval.
            (folder / "stable_stage_error.txt").write_text(str(error) + "\n", encoding="utf-8")
            print(f"Warning: stable stage unavailable: {error}", flush=True)
