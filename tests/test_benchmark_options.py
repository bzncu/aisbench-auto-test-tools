import sys

import pytest

import aisbench_test as bench


@pytest.mark.parametrize("options, ratio, warmup", [
    ([], 0, False),
    (["--dataset_type", "prefix_cache"], 0, False),
    (["--dataset_type", "prefix_cache", "--repeat_rate", "75%"], 0.75, False),
    (["--dataset_type", "prefix_cache", "--repeat_rate", "0.75", "--prefix_test"], 0.75, True),
])
def test_prefix_combinations(monkeypatch, options, ratio, warmup):
    monkeypatch.setattr(sys, "argv", [
        "aisbench_test.py", "--base_url", "http://localhost:8000", "--input_len", "1024",
        "--output_len", "32", "--data_num", "4", "--concurrency", "1", *options,
    ])
    args = bench.parse_args()
    assert args.ratio == ratio
    assert args.prefix_test is warmup
    assert args.prefix_num == args.repeat == args.seed == 1
    assert args.request_rate == 0
    assert args.workers == 0 and not args.debug


@pytest.mark.parametrize("options", [
    ["--workers", "-1"],
    ["--workers", "5"],
    ["--workers", "2", "--debug"],
])
def test_invalid_worker_counts(monkeypatch, options):
    monkeypatch.setattr(sys, "argv", [
        "aisbench_test.py", "--base_url", "http://localhost:8000", "--input_len", "1024",
        "--output_len", "32", "--data_num", "8", "--concurrency", "4", *options,
    ])
    with pytest.raises(SystemExit) as exc:
        bench.parse_args()
    assert exc.value.code == 2


def test_warmup_requires_positive_share(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "aisbench_test.py", "--prepare_only", "--input_len", "1024", "--data_num", "4",
        "--dataset_type", "prefix_cache", "--prefix_test",
    ])
    with pytest.raises(SystemExit) as exc:
        bench.parse_args()
    assert exc.value.code == 2
    assert "positive --repeat_rate" in capsys.readouterr().err


def test_help_shows_defaults(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["aisbench_test.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        bench.parse_args()
    assert exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for value in ("normal", "0", "1", "False", bench.config.DEFAULT_PERFORMANCE_TEST):
        assert f"(default: {value})" in help_text
