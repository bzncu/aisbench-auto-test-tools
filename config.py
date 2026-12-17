"""相对路径以本项目目录为基准。压测命令和参数见 README.md。"""

from pathlib import Path


# AISBench 源码根目录，留空时从 PATH 查找 ais_bench
WORK_PATH = ""

# 数学题库和生成的数据集。DATASET_PATH 留空时使用 OUTPUT_DIR/datasets
POOL_PATH = "math_pool.jsonl"
DATASET_PATH = ""

# 在线压测可从 /v1/models 获取模型信息。离线生成请填写本地模型目录或 tokenizer.json 路径
MODEL_NAME = ""
MODEL_PATH = ""

# 推理入口。填 URL 或 HOST_IP 和 HOST_PORT，URL 优先
HOST_IP = ""
HOST_PORT = ""
URL = ""
API_KEY = ""  # 也可通过环境变量 AISBENCH_API_KEY 设置

# PD 分离时填写 Prefill 指标地址，脚本会自动追加 /metrics
POD_INFO = []

# gateway 经推理入口预热。direct 向 POD_INFO 中的每个 Prefill 服务分别预热。
PREFIX_WARMUP_MODE = "gateway"
# 仅 direct 模式下，若推理地址与指标地址不同，按 POD_INFO 的顺序逐一填写。
# PREFILL_WARMUP_URLS = ["prefill-a.example.com:9000", "prefill-b.example.com:9000"]
PREFILL_WARMUP_URLS = []

# stable_stage 统计稳态区间，default_perf 统计整轮。日志留空时与报告放在一起
DEFAULT_PERFORMANCE_TEST = "stable_stage"
OUTPUT_DIR = "aisbench_runs"
LOG_DIR = ""

# 配置示例，按环境修改上方同名变量。示例中的主机名与目录均需替换。
# 直连时可设置 HOST_IP = "inference.example.com" 和 HOST_PORT = "8000"，
# 保持 URL = ""、POD_INFO = []，通过同一服务发送请求和读取指标。
#
# PD 分离示例。正式请求始终走网关，支持独立推理的 P 节点可用 direct 预热。
# URL = "http://gateway.example.com:19080"
# HOST_IP = ""
# HOST_PORT = ""
# POD_INFO = ["http://prefill-a.example.com:8000", "http://prefill-b.example.com:8000"]
# PREFIX_WARMUP_MODE = "direct"  # 复用上述地址，每个 P 须支持 /v1/completions
# MODEL_NAME = "my-model"  # 网关 /v1/models 返回的 id
# MODEL_PATH = "/data/models/my-model"  # 压测机可读，目录内有 tokenizer.json
# WORK_PATH = "/vllm-workspace/vllm-ascend/benchmark"
# POOL_PATH = "math_pool.jsonl"
# DATASET_PATH = ""  # 自动使用 OUTPUT_DIR/datasets
# OUTPUT_DIR = "aisbench_runs"
# LOG_DIR = ""  # 每轮的日志和报告保存在一起
# DEFAULT_PERFORMANCE_TEST = "stable_stage"
# 网关密钥用 AISBENCH_API_KEY。独立 P 的预热密钥用 AISBENCH_PREFILL_API_KEY。

# 可选，仅 tools/enrich_pool.py 生成长答案时使用
ENRICH_API_BASE = ""
ENRICH_MODEL = ""

ROOT = Path(__file__).resolve().parent


def project_path(value):
    return ROOT / Path(value).expanduser()
