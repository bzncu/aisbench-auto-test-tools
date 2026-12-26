import ast
import io
import json
import sys

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

import aisbench_test as bench
from tools.benchmark_options import traffic_config
from tools.benchmark_runtime import save_throughput


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    vocab = ["[UNK]", "Q", "A", ":", "+", "?"] + [str(i) for i in range(100)]
    tok = Tokenizer(models.WordLevel({v: i for i, v in enumerate(vocab)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_tokens(["\n"])
    tokenizer = tmp_path / "tokenizer.json"
    tok.save(str(tokenizer))
    pool = tmp_path / "pool.jsonl"
    pool.write_text("".join(json.dumps(dict(question=f"{i} + 1 ?", answer=f"#### {i+1}",
                                            source="gsm8k_test")) + "\n" for i in range(40)))

    def make(*flags):
        monkeypatch.setattr(sys, "argv", [
            "aisbench_test.py", "--prepare_only", "--input_len", "512", "--data_num", "8",
            "--pool", str(pool), "--seed", "42", *flags,
        ])
        args = bench.parse_args()
        out = bench.get_dataset(tmp_path / "datasets", args, 64, tokenizer)
        manifest = json.loads((out / "manifest.json").read_text())
        rows = [json.loads(line) for line in (out / "dataset.jsonl").read_text().splitlines()]
        warm = json.loads((out / "warmup.json").read_text())
        return out, manifest, rows, warm

    return make


def test_same_prompt_is_one_complete_prompt(dataset):
    opts = ("--dataset_type", "prefix_cache", "--repeat_rate", "100%", "--prefix_test")
    original, old, varied, _ = dataset(*opts)
    same, info, rows, warm = dataset(*opts, "--same_prompt")
    assert same != original and old["prefix_tokens"] == 384
    assert len(set(r["final_question"] for r in varied)) == 8
    assert info["prefix_tokens"] == 512 and info["distinct_final_questions"] == 1
    assert len(rows) == 8 and all(row == rows[0] for row in rows)
    assert warm == [json.loads(rows[0]["question"])] and len(warm[0]) == 512
    assert dataset("--dataset_type", "identical", "--request_rate", "20", "--burstiness", "0")[0] == same
    assert dataset("--same_prompt", "--seed", "999")[0] != same


def test_identical_unaligned_and_more_requests_than_pool(dataset):
    _, info, rows, warm = dataset("--same_prompt", "--input_len", "257", "--data_num", "100")
    assert len(warm[0]) == info["prefix_tokens"] == 257
    assert len(rows) == 100 and len(set(r["question"] for r in rows)) == 1


def test_variable_prefixes_reproducible_and_aligned(dataset):
    flags = ("--length_min", "512", "--length_max", "1024", "--dataset_type", "prefix_cache",
             "--prefix_num", "2", "--repeat_rate", "50%")
    dest, info, rows, warm = dataset(*flags)
    ids = [json.loads(row["question"]) for row in rows]
    assert 512 <= info["min_input_tokens"] < info["max_input_tokens"] <= 1024
    assert len(warm) == 2
    for index, prompt in enumerate(ids):
        size = len(prompt) // 128 * 64
        assert 512 <= len(prompt) <= 1024
        assert prompt[:size] == warm[index % 2][:size]
    assert dataset(*flags)[0] == dest
    other, _, rows, _ = dataset(*flags, "--length_mean", "720", "--length_std", "0")
    assert other != dest and all(len(json.loads(row["question"])) == 720 for row in rows)


def test_variable_lengths_only_require_short_questions_for_short_inputs(dataset, tmp_path):
    # The shortest sampled request fits only the first question. The rest can
    # use longer questions, even if those are encountered first during sampling.
    pool = tmp_path / "pool.jsonl"
    questions = ["1 ?"] + [f"{i} " + "+ 1 " * 4 + "?" for i in range(7)]
    pool.write_text("".join(json.dumps(dict(question=q, answer="1", source="math")) + "\n"
                            for q in questions))
    _, _, rows, _ = dataset("--length_min", "12", "--length_max", "48")
    prompts = [json.loads(row["question"]) for row in rows]
    assert [len(prompt) for prompt in prompts] == [19, 13, 29, 27, 26, 20, 18, 46]
    assert rows[1]["final_question"] == questions[0]
    assert {row["final_question"] for row in rows} == set(questions)


def test_existing_jsonl_and_first_prompt_replay(dataset, tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text('{"question":"1 + 2 ?"}\n{"prompt":[5,6,7]}\n')
    _, _, rows, _ = dataset("--dataset", str(raw), "--data_num", "2")
    assert json.loads(rows[1]["question"]) == [5, 6, 7]
    _, _, rows, warm = dataset("--dataset", str(raw), "--same_prompt", "--api_type", "chat")
    assert [r["question"] for r in rows] == ["1 + 2 ?"] * 8
    assert warm == ["1 + 2 ?"]
    with pytest.raises(ValueError, match="usable rows"):
        dataset("--dataset", str(raw))
    with pytest.raises(ValueError, match="GSM8K"):
        dataset("--dataset", str(raw), "--test_accuracy")


def test_reimport_native_id_prompts(dataset):
    opts = ("--dataset_type", "prefix_cache", "--repeat_rate", "50%", "--prefix_test")
    folder, _, original, _ = dataset(*opts)
    _, _, rows, warm = dataset(*opts, "--dataset", str(folder / "dataset.jsonl"))
    assert [r["question"] for r in rows] == [r["question"] for r in original]
    assert warm == [json.loads(rows[0]["question"])[:256]]


def test_accuracy_uses_original_labelled_questions(dataset):
    _, _, rows, _ = dataset("--test_accuracy", "--api_type", "chat")
    assert rows[0]["question"] == "0 + 1 ?" and rows[0]["answer"] == "1"


def parse(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", [
        "aisbench_test.py", "--base_url", "http://localhost:8000", "--input_len", "256", "--data_num", "8",
        "--concurrency", "2", "--output_len", "16", *flags,
    ])
    return bench.parse_args()


@pytest.mark.parametrize("flags", [
    ["--same_prompt", "--prefix_num", "2"],
    ["--same_prompt", "--repeat_rate", "75%"],
    ["--dataset_type", "identical", "--length_min", "128", "--length_max", "256"],
    ["--length_mean", "256"], ["--length_min", "256"], ["--length_std", "nan", "--length_mean", "4"],
    ["--length_min", "32", "--length_max", "20"],
    ["--burstiness", "-1"], ["--traffic_burstiness", "inf"], ["--ramp_up_strategy", "linear"],
    ["--ramp_up_start_rps", "2"], ["--npu_num", "0"],
    ["--enable_think", "--api_type", "completion"], ["--same_prompt", "--test_accuracy"],
])
def test_bad_options(monkeypatch, flags):
    with pytest.raises(SystemExit) as error:
        parse(monkeypatch, *flags)
    assert error.value.code == 2


def test_zero_rate_does_not_silently_apply_burstiness(monkeypatch, capsys):
    assert traffic_config(parse(monkeypatch, "--burstiness", "0.5")) == {}
    assert "ignores traffic settings" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--burstiness", "--traffic_burstiness"])
def test_traffic_and_chat_config(monkeypatch, tmp_path, option):
    args = parse(monkeypatch, "--request_rate", "80", option, "0", "--ramp_up_strategy", "exponential",
                 "--ramp_up_start_rps", "10", "--ramp_up_end_rps", "80", "--enable_think",
                 "--test_type", "text", "--stable_stage", "--skip_warmup")
    path = tmp_path / "test.py"
    bench.write_config(path, tmp_path / "input", "http://test", "m", tmp_path, args)
    cfg = path.read_text()
    ast.parse(cfg)
    assert "MathCombinedPerfMetricCalculator" in cfg
    assert "type=MathChatAPI" in cfg and "stream=False" in cfg
    assert "'enable_thinking': True" in cfg and "add_special_tokens" not in cfg
    assert "traffic_cfg=" + repr(dict(burstiness=0.0, ramp_up_strategy="exponential",
                                      ramp_up_start_rps=10.0, ramp_up_end_rps=80.0)) in cfg


def test_chat_warmup(monkeypatch):
    def receive(url, path, body, **kwargs):
        assert path == "/v1/chat/completions"
        assert body["messages"] == [{"role": "user", "content": "hello"}]
        assert body["chat_template_kwargs"] == {"enable_thinking": True}
        return '{"usage":{"prompt_tokens":179}}'

    monkeypatch.setattr(bench, "request", receive)
    bench.warm_prefixes("http://test", "model", ["hello"], [0], enable_think=True)


def test_per_npu_reports(tmp_path):
    folder = tmp_path / "timestamp" / "performances" / "model"
    folder.mkdir(parents=True)
    (folder / "math_prompts.json").write_text('{"Output Token Throughput":{"total":"100 token/s"}}')
    (tmp_path / "stable_stage.json").write_text('{"Total Token Throughput":{"stable":"200 token/s"}}')
    save_throughput(tmp_path, 4, io.StringIO())
    data = json.loads((tmp_path / "throughput.json").read_text())
    assert data["stages"]["total"]["output_tokens_per_s_per_npu"] == 25
    assert data["stages"]["stable"]["total_tokens_per_s_per_npu"] == 50


@pytest.mark.parametrize("incomplete", ['{"Output Token Throughput":', '[]', '{"Total Token Throughput":null}'])
def test_bad_optional_report_preserves_valid_throughput(tmp_path, incomplete):
    folder = tmp_path / "timestamp" / "performances" / "model"
    folder.mkdir(parents=True)
    (folder / "math_prompts.json").write_text('{"Output Token Throughput":{"total":"100 token/s"}}')
    (tmp_path / "stable_stage.json").write_text(incomplete)
    log = io.StringIO()
    save_throughput(tmp_path, 4, log)
    data = json.loads((tmp_path / "throughput.json").read_text())
    assert data["stages"]["total"]["output_tokens_per_s_per_npu"] == 25
    assert "stable_stage.json" in log.getvalue()


def test_platform_option_names(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["aisbench_test.py", "--help"])
    with pytest.raises(SystemExit):
        bench.parse_args()
    usage = capsys.readouterr().out
    options = """input_len output_len data_num concurrency request_rate test_type api_type dataset repeat
                 enable_think test_accuracy npu_num dataset_type prefix_num repeat_rate prefix_test seed dp
                 skip_warmup stable_stage length_mean length_std length_min length_max traffic_burstiness
                 ramp_up_strategy ramp_up_start_rps ramp_up_end_rps"""
    assert all(f"--{name}" in usage for name in options.split())
