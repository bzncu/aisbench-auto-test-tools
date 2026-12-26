"""AISBench backend that sends pre-tokenized math prompts to vLLM."""

import json
import os
import sys

from ais_bench.benchmark.models import VLLMCustomAPI, VLLMCustomAPIChat
from ais_bench.benchmark.registry import MODELS


def configure_api_workers(workers):
    """Set the task's process-local worker limit before AISBench divides concurrency."""
    if not workers:
        return
    # AISBench 3.1 imports WORKERS_NUM by value. Its runner can execute the
    # task as a Python script (__main__) or import it as a module.
    for name in ("__main__", "ais_bench.benchmark.tasks.openicl_api_infer"):
        module = sys.modules.get(name)
        task = getattr(module, "OpenICLApiInferTask", None)
        if task is None or task.__module__ != name:
            continue
        if not hasattr(module, "WORKERS_NUM") or not hasattr(task, "_get_workers_num"):
            raise RuntimeError("This AISBench API task does not support --workers. Try --workers 0.")
        module.WORKERS_NUM = workers


class _RuntimeSettings:
    def __init__(self, *args, **kwargs):
        configure_api_workers(int(os.environ.get("AISBENCH_AUTO_WORKERS", "0")))
        if key := os.environ.get("AISBENCH_API_KEY"):
            kwargs["api_key"] = key
        super().__init__(*args, **kwargs)


@MODELS.register_module()
class MathChatAPI(_RuntimeSettings, VLLMCustomAPIChat):
    """Send the dataset text as the user message via AISBench's chat client."""


@MODELS.register_module()
class MathTokenAPI(_RuntimeSettings, VLLMCustomAPI):
    async def get_request_body(self, input_data, max_out_len, output, **kwargs):
        body = await super().get_request_body(input_data, max_out_len, output, **kwargs)
        body["prompt"] = json.loads(input_data)
        return body
