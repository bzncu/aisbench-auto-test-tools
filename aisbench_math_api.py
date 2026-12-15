"""AISBench backend that sends pre-tokenized math prompts to vLLM."""

import json
import os

from ais_bench.benchmark.models import VLLMCustomAPI
from ais_bench.benchmark.registry import MODELS


@MODELS.register_module()
class MathTokenAPI(VLLMCustomAPI):
    def __init__(self, *args, **kwargs):
        if key := os.environ.get("AISBENCH_API_KEY"):
            kwargs["api_key"] = key
        super().__init__(*args, **kwargs)

    async def get_request_body(self, input_data, max_out_len, output, **kwargs):
        body = await super().get_request_body(input_data, max_out_len, output, **kwargs)
        body["prompt"] = json.loads(input_data)
        return body
