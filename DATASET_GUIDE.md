# 数学题库与独立文本数据集

**要运行 AISBench 压测，请直接看 [README](./README.md)。** 压测脚本读取数学题库，自动构造精确长度的 Token ID 序列。本指南介绍题库来源和独立的文本生成流程，适合需要查看、导出或加工 Prompt 的用户。

## 数据来源

[download_datasets.py](./download_datasets.py) 按下表的配置读取公开题集。来源名称可用于 `--skip`，GSM8K 的训练集与测试集分别统计。OpenCompass 会跳过没有配置镜像的题集。

| 来源名称 | Hugging Face 主来源 | OpenCompass |
| --- | --- | --- |
| `gsm8k`、`gsm8k_test` | `openai/gsm8k`，main | 支持 |
| `math_500` | `HuggingFaceH4/MATH-500` | 支持 |
| `aime2024` | `AI-MO/aimo-validation-aime` | 支持 |
| `aime2025` | `yentinglin/aime_2025` | 支持 |
| `mgsm` | `juletxara/mgsm`，en | 跳过 |
| `dapo_math_17k` | `open-r1/DAPO-Math-17k` | 跳过 |

## 准备题库

在项目根目录操作。在 [config.py](./config.py) 设置 `MODEL_PATH`，指向本地模型目录或 `tokenizer.json` 文件。也可用环境变量 `AISBENCH_TOKENIZER_PATH` 或命令行 `--tokenizer_path` 覆盖。已有题库时只需安装 `transformers` 和 `tokenizers`，并将 `POOL_PATH` 指向题库。

首次使用时执行以下命令。要选用 OpenCompass，可在下载命令末尾添加 `--source opencompass`。

```bash
python3 -m pip install tokenizers transformers datasets tqdm
python3 download_datasets.py
```

检查 `Total records`、`Saved to` 和各来源数量。总数为零时脚本以退出码 1 结束，不写入目标文件。部分来源失败时仍会写入其余题目。比较不同来源时，用 `--output_pool` 分别保存文件，避免后一次成功下载覆盖前一次结果。

题库每行保存一组问答，包括 `question`、`answer`、`source`、`question_tokens` 和 `answer_tokens`。如果切换模型并要根据记录中的答案长度筛题，建议使用新模型的分词器重新计算题库统计。

## 生成文本样本

### 独立样本

每条 Prompt 包含指令、多组带答案的示例和一道留空答案的最终问题。工具按完整的问答对拼接，尽量接近目标长度。每个长度单独生成 `--samples` 条，默认允许 ±5% 偏差。

```bash
python3 tools/build_testdata.py \
  --targets 4k,16k,32k,64k,200k --samples 100 \
  --tolerance 0.05 --output_dir ./output
```

### 共享文本前缀

```bash
python3 tools/build_testdata.py \
  --targets 32000 --samples 100 --prefix_rate 0.6 \
  --output_dir ./output
```

`--prefix_rate 0.6` 给公共指令和示例分配约 60% 的目标长度。同批样本共用这段文本，之后再拼接各自的示例和尾题。问答长度不同，实际共享比例可能有偏差。日志中的 `Verified common prefix` 按**字符**计数。此工具只写文本文件，不连接推理服务，也不统计缓存命中率。

### 核对输出

以上两条命令对应下列文件。用终端中的 `Generated` 核对实际条数，用 `Within tolerance` 核对有多少条落在允许的长度范围内。

```text
output/
├── testdata_4k.jsonl
├── testdata_16k.jsonl
├── testdata_32k.jsonl
├── testdata_64k.jsonl
├── testdata_200k.jsonl
└── testdata_31k_p0_6.jsonl
```

`k` 表示 1,024 tokens。目标值达到 1,024 时，文件名使用目标值除以 1,024 后向下取整的结果。小于 1,024 时直接用原值。设置正的 `--prefix_rate` 后，文件名还会附带比例。

| 目标参数 | 目标 tokens | 文件名示例 |
| --- | --- | --- |
| `--targets 16000` | 16,000 | `testdata_15k.jsonl` |
| `--targets 32000 --prefix_rate 0.6` | 32,000 | `testdata_31k_p0_6.jsonl` |
| `--targets 32k --prefix_rate 0.6` | 32,768 | `testdata_32k_p0_6.jsonl` |

不同目标值可能产生相同文件名，例如 `32000` 与 `31k`。要保留两份结果，请分别指定 `--output_dir`。

## 输出数据结构

每行一条 JSON 记录。下面是字段示例，省略了实际的长文本。

```json
{
  "question": "<完整的 Prompt 文本>",
  "answer": "",
  "question_token_len": 31996,
  "final_question": "<最终问题>",
  "source": "fewshot_141_exemplars",
  "num_exemplars": 141,
  "target_tokens": 32000
}
```

| 字段 | 含义 |
| --- | --- |
| `question`、`answer` | 完整输入文本和留给模型生成的空答案 |
| `target_tokens`、`question_token_len` | 目标长度和用指定分词器测得的实际长度 |
| `final_question` | 模型需要回答的尾题 |
| `source`、`num_exemplars` | 生成方式标记和示例总数 |
| `prefix_rate`、`batch_id` | 共享模式下的目标比例和批次 ID |
| `common_exemplars`、`unique_exemplars` | 共享模式下前缀和后缀各自包含的示例数 |

### 尾题何时会重复

工具先按题目去重。每个目标长度下，候选题足够时会对尾题去重。候选题少于请求的样本数时，抽完一轮后可循环复用。例如筛选后只剩 20 题、要求生成 100 条文本时，尾题会重复。相比之下，`aisbench_test.py` 要求每轮尾题各不相同，符合长度限制的题目不足时会报错。

## 可选的长答案增强

`tools/enrich_pool.py` 会将选出的题目发送给兼容 OpenAI Chat Completions 的服务，生成详细解答。需要长答案时才运行。先设置 `ENRICH_API_BASE` 和 `ENRICH_MODEL`，并将示例中的密钥文件路径替换为自己的路径。

```bash
python3 tools/enrich_pool.py \
  --output math_pool_enriched.jsonl \
  --api_key_file ~/llm_keys/chat --num_samples 200
```

中断后可在相同命令末尾追加 `--resume math_pool_enriched.jsonl.checkpoint.json`。成功完成后脚本会清除检查点。

```bash
python3 tools/build_testdata.py \
  --extra_pool math_pool_enriched.jsonl \
  --targets 32k --samples 100 \
  --min_answer_tokens 2048 --answer_style detailed
```

合并题库时，同题优先使用增强记录。`--min_answer_tokens 2048` **只筛选最终问题**，要求该题的参考答案至少有 2,048 tokens。拼接示例仍从完整题库选取，`--answer_style detailed` 优先选择较长的示例答案。这些设置无法保证模型实际生成的长度。

## 参数参考

### `tools/enrich_pool.py`

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--pool` | `POOL_PATH` | 输入数据池 |
| `--output` | `math_pool_enriched.jsonl` | 输出（仅增强记录） |
| `--num_samples` | `200` | 目标生成数量 |
| `--api_key_file` | 调用 API 时必填 | 存放 API 密钥的文件路径 |
| `--api_base` | `ENRICH_API_BASE` | 兼容 OpenAI 的 API 地址，包含 `/v1` |
| `--model` | `ENRICH_MODEL` | 对话模型名 |
| `--temperature_low` | `0.7` | 最低温度（每个请求随机波动） |
| `--temperature_high` | `0.9` | 最高温度 |
| `--max_output_tokens` | `8192` | 单次最大输出 token 数 |
| `--tokenizer_path` | `MODEL_PATH` | 本地模型目录或 `tokenizer.json` 文件 |
| `--seed` | `42` | 随机种子 |
| `--resume` | (空) | 从 checkpoint JSON 续传 |
| `--checkpoint_interval` | `3` | 每 N 条保存检查点 |

### `download_datasets.py`

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--output_pool` | `POOL_PATH` | 输出 JSONL 文件路径 |
| `--source` | `huggingface` | 可选 `huggingface` 或 `opencompass`（国内服务器推荐） |
| `--tokenizer_path` | `MODEL_PATH` | 本地模型目录或 `tokenizer.json` 文件 |
| `--skip` | (空) | 跳过指定数据集，逗号分隔，如 `gsm8k_test,aime2025` |
| `--seed` | `42` | 随机种子，保证可复现 |

### `tools/build_testdata.py`

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--pool` | `POOL_PATH` | 数据池路径 |
| `--extra_pool` | (空) | 附加增强池 JSONL（来自 `tools/enrich_pool.py`），与主池合并后使用 |
| `--targets` | `4k,16k,32k,64k,200k` | 目标 token 长度，逗号分隔。支持 `k` 后缀 (×1024，如 `32k`=32768) 或纯数字 |
| `--samples` | `100` | 每个长度生成条数 |
| `--prefix_rate` | `0.0` | 目标共享比例，范围 0 到 1。0 表示独立样本 |
| `--tolerance` | `0.05` | 允许偏差 (±5%) |
| `--min_qa_pairs` | `2` | 最少 few-shot 示例数 |
| `--answer_style` | `mixed` | 示例答案风格，`mixed`（混合）、`detailed`（优先长答案带推理）、`concise`（优先短答案） |
| `--min_answer_tokens` | `0` | 仅按参考答案长度筛选最终问题，示例仍从完整题库选取 |
| `--tokenizer_path` | `MODEL_PATH` | 本地模型目录或 `tokenizer.json` 文件 |
| `--output_dir` | `./output/` | 输出目录 |
| `--seed` | `42` | 随机种子 |

## 其他工具

```bash
python3 -m pip install langid matplotlib scipy numpy

# 查看数据分布
python3 tools/data_dist.py --input_filename output/testdata_32k.jsonl

# 随机打乱
python3 tools/shuffle.py --input_filename output/testdata_32k.jsonl \
                  --output_filename output/testdata_32k_shuffle.jsonl
```

旧版通用文本工具 `tools/create_dataset.py` 和 `tools/data_augment.py` 仍可独立使用。数据增强还需要安装 `jionlp`。

## 更新日志

### 2026-05-21

- **长答案增强池**：新增 `tools/enrich_pool.py`，通过配置的推理服务为难题生成详细长答案，支持断点续传。`tools/build_testdata.py` 新增 `--extra_pool` 参数，配合 `--min_answer_tokens` 实现自然长输出引导

### 2026-05-15

- **OpenCompass 下载源**：新增 `--source opencompass`，从阿里云 OSS 镜像下载数据集，解决国内服务器无法访问 HuggingFace 的问题。支持 GSM8K、MATH-500、AIME 2024/2025。`mgsm` 和 `dapo_math_17k` 暂无镜像会自动跳过
- **种子复现**：`download_datasets.py` 新增 `--seed` 参数；`FewShotBuilder` 使用实例级独立 RNG，同一参数保证输出完全一致

### 2026-05-14

- **测试套件**：新增 `tests/test_eagle.py`，覆盖去重、few-shot 构建、prefix cache、shuffle、数据池加载、token 计数、复现性
- **Prefix Cache 测试**：新增 `--prefix_rate` 参数（0~1），支持生成带共同前缀的测试数据，用于构造具有相同上下文的文本样本

### 2026-05-13

- **v2.0 重写**：从 AISBench 开源数学数据集下载 7 个数据源（GSM8K、MATH-500、AIME 2024/2025、MGSM、DAPO-Math-17k），通过 few-shot Q&A 拼接构造指定目标长度的文本样本，支持 3.5k / 16k / 32k / 64k / 200k tokens

## License

MIT
