# Baselines and data preparation

Use `configs/baseline_v1.json`, `baseline_v2.json`, or `baseline_v3.json` for the corresponding baseline model.

From this directory, prepare the shared first 4B-token stage with:

```bash
python scripts/prepare_tokenizer.py --from-hf TinyLlama/TinyLlama-1.1B-Chat-v1.0 --output tokenizer/
python scripts/prepare_data.py --dataset HuggingFaceFW/fineweb-edu --subset sample-10BT --tokenizer tokenizer/ --output data/pretrain/fineweb --max-tokens 3560000000
python scripts/prepare_data.py --dataset HuggingFaceTB/cosmopedia-v2 --subset cosmopedia-v2 --tokenizer tokenizer/ --output data/pretrain/cosmopedia --max-tokens 440000000
python scripts/mix_data.py data/pretrain/fineweb data/pretrain/cosmopedia --output data/pretrain/shared_stage1 --weights 36 4
```

Token targets establish the 89:11 mixture; mixer weights schedule shards. For the second 4B-token stage, keep the targets and use `--skip-tokens 3560000000` / `440000000` respectively, with separate stage-2 directories. Keep dataset/tokenizer revisions and source ordering fixed.

`scripts/train.py` accepts `--config` for the architecture and `--cache-dir` for prepared shards. See [experimental settings](../../docs/experimental_settings.md).
