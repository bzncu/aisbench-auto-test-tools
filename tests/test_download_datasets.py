import json
import sys
from types import SimpleNamespace

import pytest

import download_datasets as download


@pytest.fixture
def output_pool(tmp_path, monkeypatch):
    output = tmp_path / "pool.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "download_datasets.py", "--tokenizer_path", str(tmp_path), "--output_pool", str(output),
    ])
    monkeypatch.setattr(download, "load_tokenizer", lambda path: SimpleNamespace(vocab_size=100))
    monkeypatch.setattr(download, "DATASET_CONFIGS", [{"name": "first"}, {"name": "second"}])
    return output


@pytest.mark.parametrize("has_pool", [False, True])
def test_empty_download_never_writes_output(output_pool, has_pool, monkeypatch, capsys):
    original = b'{"question":"1+1?","answer":"2"}\n'
    if has_pool:
        output_pool.write_bytes(original)
    monkeypatch.setattr(download, "download_dataset", lambda *args, **kwargs: [])
    with pytest.raises(SystemExit) as exc:
        download.main()
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "Total records: 0" in captured.err
    assert "Saved to:" not in captured.out
    if has_pool:
        assert output_pool.read_bytes() == original
    else:
        assert not output_pool.exists()


def test_partial_download_saves_nonempty_pool(output_pool, monkeypatch, capsys):
    row = dict(id="1", source="second", question="1+1?", answer="2", question_tokens=4, answer_tokens=1)

    def fetch(dataset, *args, **kwargs):
        return [row] if dataset["name"] == "second" else []

    monkeypatch.setattr(download, "download_dataset", fetch)
    download.main()
    assert json.loads(output_pool.read_text(encoding="utf-8")) == row
    summary = capsys.readouterr().out
    assert "Total records: 1" in summary and "second: 1 records" in summary
