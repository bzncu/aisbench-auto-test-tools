"""Shared tokenizer selection for benchmarking and dataset preparation."""

import os
from pathlib import Path

import config


def default_tokenizer_path():
    if value := os.environ.get("AISBENCH_TOKENIZER_PATH"):
        return Path(value).expanduser()
    return config.project_path(config.MODEL_PATH) if config.MODEL_PATH else None


def add_tokenizer_argument(parser):
    parser.add_argument("--tokenizer_path", type=Path, default=default_tokenizer_path(),
                        help="Local model directory or tokenizer.json (default: AISBENCH_TOKENIZER_PATH or "
                             "MODEL_PATH, with /v1/models discovery for online benchmarks).")


def require_tokenizer_path(parser, path):
    if not path:
        parser.error("Set MODEL_PATH in config.py, AISBENCH_TOKENIZER_PATH or --tokenizer_path.")
    path = path.expanduser().resolve()
    if not path.is_dir() and not path.is_file():
        parser.error(f"Tokenizer path does not exist: {path}")
    return path


def load_tokenizer(model_path):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    path = Path(model_path)
    if (path / "tokenizer.json").is_file() and not any(
        (path / name).is_file() for name in ("config.json", "tokenizer_config.json")
    ):
        path = path / "tokenizer.json"
    if path.is_file():
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(path))
    else:
        tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True, local_files_only=True)
    tokenizer.model_max_length = int(1e9)
    return tokenizer
