# Issue #2: 支持按照用户指定的模型来计算 token

## 问题
用户需要指定不同模型的 tokenizer 来计算 token 数，确保生成数据的 token 长度与目标模型一致。

## 方案
在 `config.py` 设置 `MODEL_PATH`。离线工具共用这个配置，单次运行可用 `--tokenizer_path` 指定本地模型目录或分词器文件。

## 文档补充
```bash
# 使用 MODEL_PATH
python tools/build_testdata.py --targets 32000 --samples 100

# 临时指定本地分词器
python tools/build_testdata.py --tokenizer_path /data/models/my-model/tokenizer.json --targets 32000 --samples 100
```
