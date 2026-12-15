import argparse
import sys
from pathlib import Path

import pytest

import aisbench_test
import config
from tools.enrich_pool import load_checkpoint, save_checkpoint
from tools.tokenizer_utils import add_tokenizer_argument, default_tokenizer_path, load_tokenizer


def test_tokenizer_path_priority(monkeypatch, tmp_path):
    monkeypatch.delenv("AISBENCH_TOKENIZER_PATH", raising=False)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "MODEL_PATH", "model")
    assert default_tokenizer_path() == tmp_path / "model"
    monkeypatch.setenv("AISBENCH_TOKENIZER_PATH", "another-model")
    parser = argparse.ArgumentParser()
    add_tokenizer_argument(parser)
    assert parser.parse_args([]).tokenizer_path == Path("another-model")
    assert parser.parse_args(["--tokenizer_path", "custom"]).tokenizer_path == Path("custom")


def test_offline_generation_requires_tokenizer(monkeypatch):
    monkeypatch.delenv("AISBENCH_TOKENIZER_PATH", raising=False)
    monkeypatch.setattr(config, "MODEL_PATH", "")
    monkeypatch.setattr(sys, "argv", [
        "aisbench_test.py", "--prepare_only", "--input_len", "512", "--data_num", "2",
    ])
    with pytest.raises(ValueError, match="MODEL_PATH"):
        aisbench_test.main()


def test_tokenizer_file_and_directory(tmp_path):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models

    path = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]")).save(str(path))
    for value in (path, tmp_path):
        assert load_tokenizer(value).encode("hello", add_special_tokens=False) == [1]


def test_enrichment_checkpoint_keeps_tokenizer_path(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    model = tmp_path / "model"
    save_checkpoint(checkpoint, [], [], {"tokenizer_path": model})
    assert load_checkpoint(checkpoint)["args"]["tokenizer_path"] == str(model)
