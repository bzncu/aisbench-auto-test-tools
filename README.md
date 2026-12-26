# AISBench Auto Test Tools

从 GSM8K、MATH-500、AIME、DAPO 等公开题库抽取真实数学题，生成指定输入长度的请求，用 AISBench 测量吞吐、延迟和前缀缓存命中率。默认每条请求以不同的数学题结尾。需要反复发送完全相同的输入时，加 `--same_prompt`。

**做 AISBench 压测只需阅读本文。** 准备好题库后，直接运行 [aisbench_test.py](./aisbench_test.py)。脚本会自动生成或复用数据，无需先运行 `tools/build_testdata.py`。

| 目标 | 使用入口 | 输入长度 | 共享比例 | 输出 |
| --- | --- | --- | --- | --- |
| 压测或离线检查压测数据 | `aisbench_test.py` | 默认精确到 token | `--repeat_rate` | Token ID 序列或 Chat 文本，在线运行另有报告 |
| 单独生成可读的 Prompt 文本 | [数据生成指南](./DATASET_GUIDE.md) 中的 `tools/build_testdata.py` | 允许偏差 | `--prefix_rate` | 文本 JSONL，不发压测请求 |

## 快速开始

### 1. 准备环境和题库

以下命令在项目根目录执行，示例使用 Bash 和 Python 3.12。先在 [config.py](./config.py) 中把 `MODEL_PATH` 设为压测机能读取的目标模型目录或 `tokenizer.json` 文件。下载题库和离线生成数据都需要分词器，也可用 `--tokenizer_path` 临时指定。

- **已有题库** 执行 `python3 -m pip install tokenizers`，确认 `POOL_PATH` 指向题库后跳到第 2 步。
- **首次下载** 执行下面两条命令。默认从 Hugging Face 下载，目标文件由 `POOL_PATH` 指定，初始值为 `math_pool.jsonl`。

```bash
python3 -m pip install tokenizers transformers datasets tqdm
python3 download_datasets.py
```

确认 `Total records` 大于 0、`Saved to` 路径正确，并核对各来源的记录数。部分来源失败时仍会保存成功的题目。总数为 0 时脚本以退出码 1 结束，不创建或覆盖题库。

也可用 `python3 download_datasets.py --source opencompass`。该来源会跳过 MGSM 和 DAPO-Math-17k，因此两种来源的题库规模可能不同。要保留原题库，可另加 `--output_pool math_pool_oc.jsonl` 并相应修改 `POOL_PATH`。

### 2. 离线检查数据

```bash
python3 aisbench_test.py --prepare_only \
  --block_size 128 \
  --input_len 4096 --data_num 16 --seed 1024 \
  --dataset_type prefix_cache --repeat_rate '100%' --prefix_num 8
```

这一步只生成或复用本地数据。预期得到 8 个前缀，每组 2 道不同的尾题，每条输入 4,096 tokens，其中 3,968 tokens 为组内共享前缀。终端会打印数据集路径。

### 3. 配置推理服务

在已安装 [AISBench](https://github.com/AISBench/benchmark) 的环境运行。确认 `ais_bench` 在 `PATH` 中，或设置 `WORK_PATH`。默认使用 `/v1/completions` 和 Token ID 列表形式的 `prompt`。文本对话可选 `--api_type chat`，通过 `/v1/chat/completions` 发送用户消息。请确认服务能返回用量统计。

[config.py](./config.py) 内有完整的直连和 PD 分离示例。将示例值替换为实际地址和路径，修改文件上方的同名变量。

| 部署方式 | 推理入口 | `POD_INFO` |
| --- | --- | --- |
| 直连 | 填 `HOST_IP`、`HOST_PORT`，或填完整的 `URL`，后者优先 | 保持 `[]`，从同一入口读取指标 |
| PD 分离 | `URL` 填网关地址，正式请求始终走网关 | `POD_INFO` 填各 Prefill 服务地址，不加 `/metrics`。默认通过网关预热，需要逐个 P 预热时选 `direct` |

在线时缺少模型名或分词器路径，脚本会查询 `/v1/models`。若网关不支持该接口，请同时填写 `MODEL_NAME` 和 `MODEL_PATH`。需要鉴权时可设置环境变量 `AISBENCH_API_KEY`，独立的 Prefill 指标地址不会收到该密钥。

### 4. 先跑 4 道题检查连通性

```bash
python3 aisbench_test.py \
  --input_len 1024 --output_len 32 \
  --data_num 4 --concurrency 1 \
  --performance_test default_perf
```

确认 4 个请求都成功，检查 `concurrency.json` 中的 `successful_requests` 和 `total_requests` 均为 4。终端打印的 `Logs` 和 `Results` 目录下应分别有 `aisbench.log` 和 `math_prompts.csv`。这一步统计整轮性能，不测试前缀命中率。

## 典型压测场景

### 普通压测

每条请求输入 2,048 tokens、输出 512 tokens，共 160 题，最大并发 40，每秒发送 10 个请求。

```bash
python3 aisbench_test.py --dataset_type normal \
  --input_len 2048 --output_len 512 --data_num 160 \
  --concurrency 40 --request_rate 10 --seed 1024
```

### 单前缀，128K 输入、1K 输出

所有请求共享一个前缀。先预热，再用同一批 80 道题连续压测 4 轮，每轮最大并发 20。服务的上下文上限至少需要 132,096 tokens。

```bash
python3 aisbench_test.py \
  --input_len 131072 --output_len 1024 \
  --data_num 80 --seed 1024 --concurrency 20 --request_rate 0 \
  --dataset_type prefix_cache --repeat_rate '100%' \
  --prefix_num 1 --prefix_test --repeat 4
```

### 每条请求使用同一个完整输入

在上面的单前缀命令中加 `--same_prompt`，或使用下方简写。只生成一道完整题，预热和正式请求都使用这份输入。

```bash
python3 aisbench_test.py \
  --input_len 131072 --output_len 1024 --data_num 80 \
  --concurrency 20 --seed 1024 --same_prompt --prefix_test
```

| 输入模式 | 128K 输入，KV 块大小为 128 | 80 条请求中的不同输入数 |
| --- | --- | --- |
| `--dataset_type prefix_cache --repeat_rate 100%` | 共享 130,944 个 Token，保留不同尾题 | 80 |
| `--same_prompt` 或 `--dataset_type identical` | 共享完整的 131,072 个 Token | 1 |

**相同输入无法保证服务端命中率为 100%。** 引擎可能重算末尾 Token 或最后一块，路由和缓存淘汰也会影响结果。实际命中率见每轮 `prefix-metrics.json` 的 `hit_rate`。比较 EPLB 时建议保留不同尾题。

### 8 个前缀，448 道题，并发 112

```bash
python3 aisbench_test.py \
  --input_len 131072 --output_len 1024 \
  --data_num 448 --seed 1024 --concurrency 112 --request_rate 0 \
  --dataset_type prefix_cache --repeat_rate '100%' \
  --prefix_num 8 --prefix_test
```

`--data_num` 是每轮总题数。脚本按题号轮流分组，448 道题分到 8 组，每组 56 题。每条请求的尾题各不相同。并发上限作用于整轮请求。

| 题号 | 共享前缀 | 尾题 |
| --- | --- | --- |
| 1 | A | 题 1 |
| 2 | B | 题 2 |
| 8 | H | 题 8 |
| 9 | A | 题 9 |
| 10 | B | 题 10 |

### 长输入、高并发和多个 Prefill 服务

如果每个 P 都能独立处理 `/v1/completions`，在 [config.py](./config.py) 填好 `POD_INFO` 后，可用下列命令让每个 P 都预热同一条前缀。正式压测通过网关发送 1,184 道题，目标总并发为 296。

```bash
python3 aisbench_test.py \
  --input_len 131072 --output_len 1024 --data_num 1184 \
  --seed 1024 --concurrency 296 --request_rate 0 --workers 8 \
  --dataset_type prefix_cache --repeat_rate '100%' --prefix_num 1 \
  --prefix_test --prefix_warmup_mode direct
```

若 AISBench 分配了 8 个发压进程，每个进程承担 37 并发。请在每轮 `concurrency.json` 中确认 `per_worker_concurrency` 和实测的 `peak_concurrency`。若 P 只能通过网关调用，省略 `--prefix_warmup_mode direct` 并保持配置为 `gateway`。

### 部分前缀，比较不同并发

两次测试复用同一批 32K 输入，目标共享比例为 75%，分别统计并发 20 和 40 的整轮性能。

> **脚本不会清空服务端 KV Cache。** 第二次测试可能命中上一次留下的前缀和独立后缀。下面的循环展示如何复用题目。做严格对比时，请分开执行两组测试，在每组开始前恢复相同的服务端缓存状态，并采用相同的预热方式。

```bash
for concurrency in 20 40; do
  python3 aisbench_test.py \
    --input_len 32768 --output_len 1024 --data_num 160 --seed 1024 \
    --concurrency "$concurrency" --request_rate 0 \
    --dataset_type prefix_cache --repeat_rate '75%' \
    --prefix_num 4 --prefix_test --performance_test default_perf
done
```

### 请求突发度和速率爬升

```bash
python3 aisbench_test.py \
  --input_len 4096 --output_len 128 --data_num 200 --concurrency 32 \
  --request_rate 20 --traffic_burstiness 0.5 --performance_test default_perf
```

`--traffic_burstiness` 也可写成 `--burstiness`。同一目标速率下，`0` 为固定间隔，`1` 为泊松到达，介于 0 和 1 时请求更集中，大于 1 时更平滑。当前适配的 AISBench 在 `--request_rate 0` 或低于 0.001 RPS 时不启用流控，此时若指定了突发度或爬升，工具会提示并忽略它们。

下面的示例按请求序号从 5 RPS 线性增加到 30 RPS，输入长度按正态分布采样并限制在 2,048 到 8,192 个 Token。长度参数只保留 `--length_min` 和 `--length_max` 则使用整数均匀分布。

```bash
python3 aisbench_test.py \
  --input_len 4096 --length_mean 4096 --length_std 512 \
  --length_min 2048 --length_max 8192 \
  --output_len 128 --data_num 200 --concurrency 32 \
  --request_rate 30 --burstiness 1 --ramp_up_strategy linear \
  --ramp_up_start_rps 5 --ramp_up_end_rps 30 --stable_stage --npu_num 8
```

### 复用已有 JSONL

```bash
python3 aisbench_test.py --dataset ./example_merged_dataset.jsonl \
  --api_type chat --test_type stream --output_len 128 --concurrency 2 \
  --performance_test default_perf
```

每行提供 `question` 或 `prompt`，值可为文本或 Token ID 数组，也支持本项目生成的 `dataset.jsonl`。按原顺序读取，不按 `--input_len` 调整长度。省略 `--data_num` 使用全部行，指定时取前 N 条，加 `--same_prompt` 则重复首条 N 次。复用带前缀的数据时，按题号轮流分组，预热范围取每组实际公共前缀和目标比例的较小值，再按块对齐。不会覆盖原文件。

### GSM8K 正确率

```bash
python3 aisbench_test.py --test_accuracy --api_type chat \
  --data_num 16 --output_len 512 --concurrency 2
```

从题库的 `gsm8k_test` 读取原始问题和答案，也可用 `--dataset` 指定有标准答案的 JSONL。`answer` 应为整数或以 `#### 42` 这类格式结尾。使用 AISBench 的 GSM8K 数值评分器，此时输出长度是上限，查看每轮时间戳目录下的 `summary/`。无答案的性能数据不能用于正确率评估。

### 从原 GSM8K 工具迁移

支持原工具的 28 个参数名。迁移时请留意以下默认行为。

- 要使用原来的 Chat 接口，传 `--api_type chat`。默认 Completion 使用 Token ID，Chat 由服务端套用模板，最终 Token 数以服务返回值为准。
- 原工具单前缀 `100%` 的完整输入复用效果对应 `--same_prompt`。本工具默认保留独立尾题。单一输入模式不支持变长或多前缀。
- 默认跳过 AISBench 内置预热，`--prefix_test` 仍会单独预热前缀。原命令中的 `--skip_warmup` 可保留。
- 需要整轮报告可传 `--performance_test default_perf`，同时需要稳态报告加 `--stable_stage`。默认仅计算稳态，默认不开 `--debug`。生成压测数据请显式填写输入长度、请求数，在线时还需输出长度和并发。

## 前缀缓存测试原理

### 生成共享前缀、预热和统计命中率

`--dataset_type` 选择生成模式，`--repeat_rate` 指定目标共享比例。前缀模式在每轮前后都采集缓存指标，`--prefix_test` 额外开启首轮前的前缀预热。需要冷缓存测试时省略预热参数，并自行确认初始缓存状态。

| 参数组合 | 主动生成共享前缀 | 首轮前预热 | 每轮统计命中率 |
| --- | --- | --- | --- |
| `--dataset_type normal` | 否 | 否 | 否 |
| `--dataset_type prefix_cache` | 否，默认比例为 0 | 否 | 是，需指标可用 |
| `--dataset_type prefix_cache --repeat_rate 75%` | 是 | 否 | 是，需指标可用 |
| `--dataset_type prefix_cache --repeat_rate 75% --prefix_test` | 是 | 是 | 是，需指标可用 |
| `--same_prompt --prefix_test` | 完整输入相同 | 是 | 是，需指标可用 |

`--prepare_only` 始终只处理本地数据。在线时即使没有主动构造共享前缀，公共指令或历史请求也可能产生缓存命中。

### 共享比例与实测命中率

默认生成不同尾题时，脚本先为尾题预留空间，再把目标共享长度**向下对齐到完整的 KV 块**。下表按每块 128 tokens 计算。`--same_prompt` 直接使用完整输入，不截掉未满一块的部分。

| 输入长度 | `--repeat_rate` | 组内共享 tokens | 占输入比例 |
| --- | --- | --- | --- |
| 4,096 | `60%` | 2,432 | 59.38% |
| 32,768 | `75%` | 24,576 | 75.00% |
| 131,072 | `100%` | 130,944 | 99.90% |

`100%` 表示尽量扩大共享部分。上例最后 128 tokens 留给每条请求独有的尾题及填充。可在数据集的 `manifest.json` 中查看 `prefix_tokens`。

实测命中率等于各指标端点的命中 token 增量之和除以查询 token 增量之和。每轮单独计算，预热请求在第一轮计数前完成。网关路由、缓存淘汰和其他客户端的流量都可能影响结果。

### DP 和 PD 预热

| 场景 | 预热方式 | 1 个前缀、4 个 P、每个 P 有 2 个 rank 时 |
| --- | --- | --- |
| `gateway`，配置了独立的 `POD_INFO` | 默认每个前缀向网关发送一次，由网关路由 | 1 次，无法保证覆盖所有 P |
| `direct`，配置了 `POD_INFO` | 每个 P 的每个已识别 rank 都预热全部前缀 | 8 次，8 个前缀时共 64 次 |

- **直连单服务** 将 `POD_INFO` 留空，脚本从推理入口的 `/metrics` 识别 rank，在各 rank 上预热。
- **逐个 P 预热** 设置 `PREFIX_WARMUP_MODE = "direct"` 或传入 `--prefix_warmup_mode direct`。默认复用 `POD_INFO`。若推理端口与指标端口不同，按相同顺序填写等长的 `PREFILL_WARMUP_URLS`。独立 P 需要鉴权时设置 `AISBENCH_PREFILL_API_KEY`，网关的密钥不会转发给它们。
- **DP 数量** 逐个 P 从指标识别 rank，识别不到时提示并预热 rank 0。可用 `--dp N` 强制每个目标预热 rank 0 到 N−1，需要目标支持 `X-data-parallel-rank`。网关模式下 `--dp` 仅指定网关请求的 rank，无法指定物理 P。
- **完成条件** 最多 8 个 P 并行，同一 P 内串行。Completion 预热校验 `usage.prompt_tokens` 与发送长度一致，Chat 预热检查该值为正。任一失败就停止，不会改走网关。实际缓存效果要查看各 P 的命中率。

### 多轮和跨次复用

`--repeat 4` 只在第 1 轮前预热一次，后续轮次沿用服务端已有缓存。重新执行带 `--prefix_test` 的命令会再次预热，仍会保留服务端已有缓存，直到服务自行淘汰或重置。

本地数据按输入长度及分布、题数、种子、共享比例、前缀数、KV 块大小、输入模式、接口类型、分词器和题库或外部文件内容区分。只改并发、输出长度、流量或报表模式，在同一数据集目录下会复用同一批题。删除本地数据也不会清空服务端缓存。

## 参数说明

运行 `python3 aisbench_test.py --help` 可查看选项。下表列出项目初始配置。服务和路径参数按命令行、环境变量、`config.py` 的顺序取值。命令行和环境变量中的相对路径以当前工作目录为基准，配置文件中的相对路径以项目目录为基准。

### 请求和统计

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--input_len` | 整数 | 生成压测数据时必填 | 定长输入 token 数，128K 写成 `131072`。变长时以采样值为准 |
| `--output_len` | 整数 | 在线必填 | 性能模式固定最小和最大输出长度并启用 `ignore_eos`，正确率模式只设上限 |
| `--data_num` | 整数 | 生成压测数据时必填 | 每轮请求数，外部文件和正确率模式默认全部使用 |
| `--api_type` | 字符串 | `completion` | Token ID 请求或 `chat` 文本对话 |
| `--test_type` | 字符串 | `stream` | 流式或 `text` 非流式，单独传 `text` 时自动使用 Chat |
| `--enable_think` | 开关 | 关闭 | 启用 Chat 模板的 `enable_thinking`，需模型支持 |
| `--test_accuracy` | 开关 | 关闭 | GSM8K 数值正确率评估 |
| `--concurrency` | 整数 | 在线必填 | 同时进行的最大请求数 |
| `--workers` | 整数 | `0` | API 发压进程数。0 沿用 AISBench 的分配策略，正整数不能超过并发数 |
| `--debug` | 开关 | 关闭 | 使用 AISBench 单进程调试模式，与 `--workers` 大于 1 互斥 |
| `--seed` | 整数 | `1` | 采样和请求使用的随机种子 |
| `--request_rate` | 数值 | `0` | 0 关闭速率控制，正数指定目标 RPS，仍受并发及客户端能力限制 |
| `--traffic_burstiness` / `--burstiness` | 数值 | AISBench 默认 `1` | 非负，0 为固定间隔 |
| `--ramp_up_strategy` | 字符串 | 未启用 | `linear` 线性或 `exponential` 指数爬升，需同时设置起止速率 |
| `--ramp_up_start_rps` / `--ramp_up_end_rps` | 数值 | 空 | 起始和结束 RPS，结束值为正且不低于起始值，指数爬升起点也需为正 |
| `--stable_stage` | 开关 | 关闭 | 同一批请求生成整轮及稳态两份报告，优先于 `--performance_test` |
| `--npu_num` | 整数 | `1` | 用总吞吐除以卡数计算平均单卡吞吐，不控制使用的卡数 |
| `--repeat` | 整数 | `1` | 同一批题的测试轮数，每轮单独保存结果 |
| `--performance_test` | 字符串 | `stable_stage` | 取自 `DEFAULT_PERFORMANCE_TEST`。可选稳态统计 `stable_stage` 或整轮统计 `default_perf` |
| `--prepare_only` | 开关 | 关闭 | 只生成或复用数据，不连接服务 |

### 数据集和预热

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--dataset_type` | 字符串 | `normal` | 普通模式、共享前缀 `prefix_cache` 或完整复用 `identical` |
| `--same_prompt` | 开关 | 关闭 | 所有请求使用同一输入，等价于 `--dataset_type identical`，单前缀、100% 共享 |
| `--dataset` | 路径 | 空 | 读取现有 JSONL，`none` 表示按题库生成 |
| `--length_mean` / `--length_std` | 整数 / 数值 | 空 | 正态分布的均值与标准差，成对传入 |
| `--length_min` / `--length_max` | 整数 | 空 | 均匀分布范围或正态分布截断范围，成对传入 |
| `--skip_warmup` / `--no-skip_warmup` | 开关 | 跳过 | 控制 AISBench 内置预热，与前缀预热独立 |
| `--repeat_rate` | 字符串 | `0` | 目标共享比例，支持 `0.75` 或 `75%`，范围 0 到 100% |
| `--prefix_num` | 整数 | `1` | 前缀组数，不超过总题数。多组要求至少一个完整共享 KV 块 |
| `--prefix_test` / `--no-prefix_test` | 开关 | 关闭 | 控制前缀预热，需正共享比例或 `--same_prompt` |
| `--prefix_warmup_mode` | 字符串 | `gateway` | 覆盖 `PREFIX_WARMUP_MODE`，可选 `gateway` 或 `direct`，仅配合 `--prefix_test` 生效 |
| `--dp` | 整数 | 自动 | 手动指定每个预热目标的 DP rank 数 |
| `--block_size` | 整数 | 自动，回退到 `128` | 从 `/metrics` 读取 KV 块大小，离线或取不到时使用回退值 |

### 服务和路径

| 参数 | 配置项 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--base_url` | `URL` | 空 | 在线必填推理地址，也可配置 `HOST_IP` 和 `HOST_PORT` |
| `--model` | `MODEL_NAME` | 空 | 服务模型名，留空时查询 `/v1/models` |
| `--tokenizer_path` | `MODEL_PATH` | 空 | 本地模型目录或 `tokenizer.json`。在线可用服务返回且本机可读的目录 |
| `--aisbench_path` | `WORK_PATH` | 空 | AISBench 源码根目录、可执行文件或其所在目录。留空时在 `PATH` 中查找 |
| `--pool` | `POOL_PATH` | `math_pool.jsonl` | 数学题库 |
| `--dataset_dir` | `DATASET_PATH` | 空 | 留空时使用 `OUTPUT_DIR/datasets` |
| `--output_dir` | `OUTPUT_DIR` | `aisbench_runs` | 报告、运行配置和指标目录 |
| `--log_dir` | `LOG_DIR` | 空 | 留空时与每轮结果保存在一起 |

可用的环境变量为 `AISBENCH_BASE_URL`、`AISBENCH_MODEL`、`AISBENCH_TOKENIZER_PATH`、`AISBENCH_PATH`、`AISBENCH_POOL_PATH`、`AISBENCH_DATASET_DIR`、`AISBENCH_OUTPUT_DIR` 和 `AISBENCH_LOG_DIR`。

## 查看测试结果

终端会打印数据集、报告和日志路径。每次执行创建一个独立运行目录，`--repeat 4` 会依次创建 `round-1` 到 `round-4`。

| 文件 | 内容 |
| --- | --- |
| `<数据集目录>/<缓存键>/dataset.jsonl` | 正式请求，包含 token ID 或文本及前缀组号 |
| `<数据集目录>/<缓存键>/warmup.json`、`manifest.json` | 预热输入和数据集参数 |
| `<结果目录>/<运行目录>/aisbench_config.py`、`dataset-path.txt` | 本次 AISBench 配置和复用的数据集位置 |
| `<日志目录>/<运行目录>/round-1/aisbench.log` | 本轮进度、报错和性能摘要 |
| `<结果目录>/<运行目录>/round-1/<时间戳>/performances/vllm-math/math_prompts.csv` | 吞吐、延迟和分位数等指标 |
| `<结果目录>/<运行目录>/round-1/concurrency.json` | 并发目标、实际峰值、达到目标的次数、稳态时长、成功请求数及各进程的并发分配 |
| `<结果目录>/<运行目录>/round-1/prefix-metrics.json` | 前缀模式生成。顶层为按查询量加权的总命中率，`by_endpoint` 保存每个 P 的计数、命中率或错误 |
| `<结果目录>/<运行目录>/round-1/metrics-before.prom`、`metrics-after.prom` | 前缀模式保存的轮前和轮后指标快照 |
| `<结果目录>/<运行目录>/round-1/throughput.json` | 整轮或稳态输出吞吐、总吞吐及平均单卡吞吐 |
| `<结果目录>/<运行目录>/round-1/stable_stage.csv`、`stable_stage.json` | `--stable_stage` 附加报告。若无法计算稳态，保留整轮报告并记录 `stable_stage_error.txt` |

非调试模式从 AISBench 的 `status_tmp` 读取进度，终端原位刷新 `POST / RECV / FAIL / FINISH`，日志定期记录快照。很短的任务可能在首次采样前结束。AISBench 的原生推理日志保存在每轮时间戳目录的 `logs/infer/` 下，路径也会写入 `aisbench.log`。

## 常见问题

**请求都成功了，为什么仍然出现 `Can not find a stable stage`？**

`stable_stage` 以请求开始事件第二次达到目标并发为稳态起点，最后一次处于目标并发的事件为终点。只达到一次也无法确定起点。脚本在 AISBench 计算稳态之前读取相同的请求时间戳，因此即使稳态计算失败，仍可检查 `concurrency.json`。

1. 先看 `peak_concurrency`、`target_reaches` 和 `stable_duration_s`。例如目标 296、峰值 198 时，先检查题数、请求速率、客户端 CPU 和网络。进度中的 `POST - FIN` 只能粗估在途请求。
2. 长输入场景可以逐步增加 `--workers`。在本项目适配的 AISBench 3.1 版本中，默认每 500 并发分配一个发压进程，296 并发默认只分到一个。显式指定时仅调整本次任务进程内的设置，不写入 AISBench 安装目录。不同版本和 CPU 限制可能影响分配，请核对 `allocated_workers` 和 `per_worker_concurrency`。
3. 只需整轮统计时，选择 `--performance_test default_perf`。若当前 AISBench 版本无法提供时间戳或进程分配信息，相关结果会标为 `null` 并提示原因。

**离线检查成功，在线却找不到 AISBench 或分词器？**

在运行压测的同一个容器里检查 `ais_bench --help` 和 `MODEL_PATH`。若使用源码，`WORK_PATH` 应指向包含 `ais_bench/benchmark/cli/main.py` 的目录。若服务和压测机挂载路径不同，`MODEL_PATH` 要填压测机上的本地路径。

**能推理，但没有命中率或 `/metrics` 返回 404？**

先确认使用了 `--dataset_type prefix_cache` 或 `--same_prompt`，并检查服务已启用前缀缓存。若网关不提供指标，请在 `POD_INFO` 填写 Prefill 地址。检查两份快照中的 `vllm:prefix_cache_queries_total` 和 `vllm:prefix_cache_hits_total`。任一端点计数缺失、标签变化或计数回退时，汇总值为 `null`，其余 P 的结果仍可在 `by_endpoint` 中查看。查询增量为 0 时，`hit_rate` 为 `null`。

**为什么报 `Only ... distinct questions fit`？**

压测需要足够多的不同尾题。含格式标记的尾题必须放进剩余空间，且最长 128 tokens。检查题库下载情况，减少 `--data_num` 或扩大题库。若剩余空间小于 128 tokens，也可降低共享比例。

**预热超时或没有生成性能报告？**

单次预热超时为 600 秒。预热失败时正式压测尚未开始，先根据终端提示核对网关、Prefill 节点及模型上下文长度。进入正式压测后，请检查对应轮次的 `aisbench.log`。

## 项目来源

压测流程参考 `aisbench_auto_tools_prefix`，题库与文本生成工具来自 [spec-testdata-generator](https://github.com/AceCoder0/spec-testdata-generator)。
